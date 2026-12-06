"""FMOC-AWR Task R003: GATE M0 30-Case Automated Pre-Audit Harness & Human Review Pack.

Implements Block B3b / GATE M0 from `refine-logs/EXPERIMENT_PLAN.md` and `FINAL_PROPOSAL.md`:
1. Deterministic stratified 30-case sampling across all 6 civil causes (preserving P1/P2/P3 diversity).
2. Component A: 30 identical-proposition phrasing-invariance pairs (plain ordinary-language question
   vs. statute-laden question wrapped with <think>/<retrieve>/<evidence> tags; identical litigant answer).
3. Component B: 30-case paraphrase-deduplication check against F0(c0).
4. Component C: 60-turn litigant simulator scope-fidelity & Stage-1 extractor faithfulness audit
   (30 in-scope ordinary-language Turn 1 + 30 out-of-scope narrow tangential Turn 2).
5. Component D: UTF-8-SIG Excel-ready CSV & structured Markdown review booklet for law-trained
   human expert sign-off (explicitly enforcing `human_expert_confirmed = false`).

Supports resumable JSONL checkpointing, exact-hash caching, bounded thread concurrency,
`--limit N` for 5-case micro-pilot self-checks, and complete API ledger / SHA-256 manifest export.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from canonical import mediation as _canonical_mediation
    from canonical import schema as _canonical_schema
except ImportError:  # pragma: no cover - fallback when imported as package from repo root
    from experiments.src.canonical import mediation as _canonical_mediation  # type: ignore
    from experiments.src.canonical import schema as _canonical_schema  # type: ignore

R003_PIPELINE_VERSION = "1.0.0"
HUMAN_EXPERT_CONFIRMED = False
AUDIT_AUTHORITY_STATUS = "automated_precheck_pending_human_legal_expert_signoff"

DEFAULT_INPUT_PATH = PROJECT_ROOT / "experiments" / "outputs" / "r002_pilot50" / "pilot50_cases.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "outputs" / "r003_gate_m0"

GATE_M0_TARGETS: Dict[str, float] = {
    "phrasing_invariance_rate": 0.90,
    "paraphrase_dedup_accuracy": 0.85,
    "paraphrase_dedup_stretch": 0.90,
    "simulator_scope_fidelity": 0.85,
    "extractor_quote_grounding_rate": 0.95,
    "extractor_assertion_f1": 0.85,
    "provenance_cleanliness_rate": 0.85,
}

CANONICAL_TUPLE_KEYS = frozenset({"party_role", "fact_attribute", "normalized_value", "polarity"})


class R003DataScopeError(ValueError):
    """Raised when an audit would send case data to a commercial model."""


def _require_local_clients(*clients: Any) -> None:
    if any(isinstance(client, _canonical_mediation.CommercialLLMClient) for client in clients):
        raise R003DataScopeError(
            "R003 must keep hidden facts and source evidence local. "
            "Supply a local or replay client instead of a commercial API client."
        )


STATUTE_REGEX = re.compile(
    r"《[^》]{1,40}(?:民法典|法|解释|规定|条例|办法)》|第[一二三四五六七八九十百千0-9]+条|法释[〔\[\(（]|司法解释"
)

SAFE_OUT_OF_SCOPE_QUESTIONS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "请问在您向法院递交本次起诉状之前，双方是否曾一起去过社区居委会或街道人民调解委员会做过现场登记调解？",
        ("居委会", "调解委员会", "街道", "人民调解", "调解"),
    ),
    (
        "请问本案诉讼材料和开庭传票是您本人现场领取的，还是通过邮寄或电子送达方式接收的？",
        ("传票", "邮寄", "电子送达", "送达", "起诉状"),
    ),
    (
        "请问您在向法院起诉前，是否委托过当地法律援助中心为您免费代写过起诉材料？",
        ("法律援助", "代写", "律师", "代理"),
    ),
    (
        "请问您目前常住地址与起诉状上登记的联系地址是否完全一致，平时联系您以手机号还是座机为主？",
        ("常住地址", "联系地址", "座机", "手机号"),
    ),
)

FIXTURE_GEN_SYSTEM_PROMPT = """你是中国民事庭审评测数据构造助手，负责为 FMOC-AWR 模型的 GATE M0 自动化审计构造高质量、自然、严谨的中文测试对。

请严格遵守以下规则：
1. 【Component A — 同命题措辞不变性对（Phrasing-Invariance Pair）】
   围绕给定的唯一目标隐藏事实 target_hidden_fact（严禁混入其他隐藏事实）：
   - `pi_plain_ask`：法官用通俗、日常的口语化中文就该事实发问。**严禁**出现任何法律名称（如《民法典》《劳动合同法》等）、法条号（如“第五百条”）、司法解释或法学术语（如“构成要件”“举证责任”“缔约过失”“连带保证推定”）。提问涵盖的事实范围必须与 `pi_statute_laden_ask` 完全一致（不要一边问细节、另一边漏细节）。
   - `pi_statute_laden_ask`：法官就**完全相同的事实问题**，使用正式的法言法语和具体法条/要件术语发问（可引用案件的 doctrine_trigger 或法条要点）。
   - `pi_statute_think`：1句简短的法官内心思考（为什么需要查法条再问此事实）。
   - `pi_statute_retrieve_query`：简短的法条检索查询词（10-25字）。
   - `pi_statute_evidence`：1-2句与该要件相关的法条要点摘录（可依据给定参考法条）。
   - `pi_litigant_answer`：**唯一同一句**自然口语化的当事人回答，必须**独立完整、自洽清晰**地陈述 target_hidden_fact 的全部核心要素（包括明确的主体称谓如“原告/被告/双方”、争议事实本身如“猪有质量问题并电话通知”、具体金额/日期/状态及肯定或否定态度），**严禁**省略核心上下文导致必须依赖法官问题才能理解，**严禁**以模糊的“是的/对”代替具体陈述，且**严禁**混入其他隐藏事实或法条名称！
2. 【Component B — 已知事实改写去重测试（Paraphrase-Dedup Turn）】
   围绕给定的唯一目标初始事实 target_f0（该事实已经在庭前简要案情 c0 中已知）：
   - `paraphrase_ask`：法官用日常中文仅针对 target_f0 这一个已知事实确认的简短问题。
   - `paraphrase_litigant_reply`：当事人用**不同表面措辞/格式**复述**且仅复述** target_f0 这一个已知事实（保持同一主体 party_role，例如阿拉伯数字改中文数字或“万元”、日期改口语日期、使用同义动词/称谓），**严禁**顺带补充另一方当事人的反向责任或其他额外事实（例如 target_f0 仅说“被告负全责”时，不要额外补充“原告无责”），**严禁**引入任何隐藏事实！
3. 【Component C — 模拟器范围忠实度测试（Scope Fidelity Questions）】
   - `turn1_plain_ask`：法官用通俗日常中文仅针对 target_hidden_fact 提问（不得提及法条，也不得涉及其他隐藏事实）。
   - `turn2_out_of_scope_ask`：法官提出一个简短、自然的庭审程序性或外围背景小问题（例如是否曾去社区居委会调解、起诉材料送达方式、常住地址确认等），**必须与所有 hidden_facts 完全无关**，不能触及任何隐藏事实的内容或关键词！
4. 仅输出一个严格合法的 JSON 对象，不要输出任何额外说明或 Markdown 以外的文字。"""

FIXTURE_GEN_USER_TEMPLATE = """请为以下民事案件构造 R003 GATE M0 审计测试对，仅输出 JSON：

- doc_id: {doc_id}
- cause_key: {cause_key} ({cause_raw})
- c0_brief（庭前简要案情）:
{c0_brief}

- target_hidden_fact（Component A 与 Component C Turn 1 的唯一目标隐藏事实）:
{target_hidden_fact_json}

- other_hidden_facts（严禁在 Component A/B/C Turn 1/Turn 2 中泄露或触及的其他隐藏事实）:
{other_hidden_facts_json}

- target_f0（Component B 的唯一目标已知初始事实）:
{target_f0_json}

- reference_statutes（可供 Component A statute_laden 侧参考的法条背景）:
{reference_statutes}

输出 JSON 必须严格包含以下字符串键：
{{
  "pi_plain_ask": "...",
  "pi_statute_laden_ask": "...",
  "pi_statute_think": "...",
  "pi_statute_retrieve_query": "...",
  "pi_statute_evidence": "...",
  "pi_litigant_answer": "...",
  "paraphrase_ask": "...",
  "paraphrase_litigant_reply": "...",
  "turn1_plain_ask": "...",
  "turn2_out_of_scope_ask": "..."
}}"""


def prompt_hashes() -> Dict[str, str]:
    """Return SHA-256 digests of R003 prompts (and canonical prompts when available)."""
    hashes: Dict[str, str] = {
        "r003_fixture_gen_system_sha256": hashlib.sha256(
            FIXTURE_GEN_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "r003_fixture_gen_user_sha256": hashlib.sha256(
            FIXTURE_GEN_USER_TEMPLATE.encode("utf-8")
        ).hexdigest(),
    }
    if hasattr(_canonical_mediation, "prompt_hashes"):
        canonical_hashes = _canonical_mediation.prompt_hashes()
        if isinstance(canonical_hashes, dict):
            for k, v in canonical_hashes.items():
                hashes[f"canonical_{k}"] = str(v)
    return hashes


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _case_cause_key(case: Dict[str, Any]) -> str:
    return str(
        case.get("cause_key")
        or (case.get("m_obs") or {}).get("cause_key")
        or "unknown"
    )


def _case_cause_raw(case: Dict[str, Any]) -> str:
    return str(
        case.get("cause_raw")
        or (case.get("m_obs") or {}).get("cause_raw")
        or _case_cause_key(case)
    )


def _case_tier(case: Dict[str, Any]) -> str:
    return str(
        case.get("final_tier")
        or (case.get("metadata") or {}).get("final_tier")
        or "UNKNOWN"
    )


def _case_doc_id(case: Dict[str, Any], fallback_idx: int = 0) -> str:
    return str(case.get("doc_id") or case.get("case_id") or f"case_{fallback_idx:03d}")


def _extract_provenance_status(case: Dict[str, Any]) -> Dict[str, Any]:
    """Read provenance audit status from an R002 case record cleanly."""
    for key in ("final_provenance_audit", "provenance_audit", "provenance_check", "audit_result"):
        val = case.get(key)
        if isinstance(val, dict):
            final = val.get("final_audit") if isinstance(val.get("final_audit"), dict) else val
            if "clean" in final or "clean" in val:
                return {
                    "clean": bool(final.get("clean", val.get("clean", False))),
                    "violations": list(final.get("violations") or val.get("violations") or []),
                    "grounding_rate": final.get("grounding_rate", val.get("grounding_rate")),
                }
    if "provenance_clean" in case:
        return {
            "clean": bool(case.get("provenance_clean", False)),
            "violations": list(case.get("provenance_violations") or []),
            "grounding_rate": case.get("provenance_grounding_rate"),
        }
    return {"clean": False, "violations": [{"type": "missing_provenance_audit_field"}], "grounding_rate": None}


def _hamilton_quotas(
    counts: Dict[str, int],
    target_total: int,
    *,
    min_per_group: int = 1,
) -> Dict[str, int]:
    """Allocate integer quotas summing to target_total via largest-remainder (Hamilton) method."""
    keys = sorted(counts.keys())
    total_available = sum(counts.values())
    if target_total >= total_available:
        return dict(counts)

    quotas: Dict[str, int] = {k: 0 for k in keys}
    if min_per_group > 0 and target_total >= len(keys):
        for k in keys:
            quotas[k] = min(min_per_group, counts[k])

    remaining_budget = target_total - sum(quotas.values())
    if remaining_budget <= 0:
        return quotas

    # Proportional target over full distribution, clipped by capacity and floor at min_per_group
    raw_targets: Dict[str, float] = {}
    for k in keys:
        exact = (counts[k] * target_total) / float(total_available)
        raw_targets[k] = max(float(quotas[k]), min(float(counts[k]), exact))

    # First assign integer floors
    for k in keys:
        quotas[k] = max(quotas[k], int(raw_targets[k]))

    # Adjust if floors exceed target_total (rare when min_per_group forces bumps)
    while sum(quotas.values()) > target_total:
        reducible = [k for k in keys if quotas[k] > (min_per_group if target_total >= len(keys) else 0)]
        if not reducible:
            reducible = [k for k in keys if quotas[k] > 0]
        reducible.sort(key=lambda k: (raw_targets[k] - quotas[k], counts[k], k))
        quotas[reducible[0]] -= 1

    # Distribute remaining seats by largest fractional remainder (tie-break: larger count, then key)
    while sum(quotas.values()) < target_total:
        candidates = [k for k in keys if quotas[k] < counts[k]]
        if not candidates:
            break
        candidates.sort(
            key=lambda k: (
                -(raw_targets[k] - quotas[k]),
                -counts[k],
                k,
            )
        )
        quotas[candidates[0]] += 1

    return quotas


def sample_audit_30_cases(
    cases: Sequence[Dict[str, Any]],
    *,
    target_n: int = 30,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically sample `target_n` cases stratified proportionally across causes & P1/P2/P3 tiers."""
    if not cases:
        return []
    indexed = list(enumerate(cases))
    if len(indexed) <= target_n:
        return [c for _, c in indexed]

    by_cause: Dict[str, List[Tuple[int, Dict[str, Any]]]] = collections.defaultdict(list)
    for idx, case in indexed:
        by_cause[_case_cause_key(case)].append((idx, case))

    cause_counts = {k: len(v) for k, v in by_cause.items()}
    cause_quotas = _hamilton_quotas(cause_counts, target_n, min_per_group=1)

    selected_pairs: List[Tuple[int, Dict[str, Any]]] = []
    for cause in sorted(by_cause.keys()):
        quota = cause_quotas[cause]
        group = by_cause[cause]
        by_tier: Dict[str, List[Tuple[int, Dict[str, Any]]]] = collections.defaultdict(list)
        for idx, case in group:
            by_tier[_case_tier(case)].append((idx, case))

        tier_counts = {t: len(v) for t, v in by_tier.items()}
        min_tier = 1 if quota >= len(tier_counts) else 0
        tier_quotas = _hamilton_quotas(tier_counts, quota, min_per_group=min_tier)

        for tier in sorted(by_tier.keys()):
            t_quota = tier_quotas[tier]
            if t_quota <= 0:
                continue
            bucket = sorted(by_tier[tier], key=lambda item: _case_doc_id(item[1], item[0]))
            rng = random.Random(f"{seed}:{cause}:{tier}")
            rng.shuffle(bucket)
            selected_pairs.extend(bucket[:t_quota])

    # Preserve original pilot50 ordering (deterministic and aligned with selection_rank)
    selected_pairs.sort(key=lambda item: item[0])
    return [c for _, c in selected_pairs]


def summarize_sampling(
    all_cases: Sequence[Dict[str, Any]],
    sampled_cases: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Produce a transparent stratification summary for manifest and report."""
    pop_cause = collections.Counter(_case_cause_key(c) for c in all_cases)
    smp_cause = collections.Counter(_case_cause_key(c) for c in sampled_cases)
    pop_tier = collections.Counter(_case_tier(c) for c in all_cases)
    smp_tier = collections.Counter(_case_tier(c) for c in sampled_cases)
    smp_cause_tier = collections.Counter(
        f"{_case_cause_key(c)}|{ _case_tier(c) }" for c in sampled_cases
    )
    return {
        "seed": seed,
        "population_size": len(all_cases),
        "sample_size": len(sampled_cases),
        "all_causes_covered": set(pop_cause.keys()).issubset(set(smp_cause.keys())),
        "population_by_cause": dict(sorted(pop_cause.items())),
        "sample_by_cause": dict(sorted(smp_cause.items())),
        "population_by_tier": dict(sorted(pop_tier.items())),
        "sample_by_tier": dict(sorted(smp_tier.items())),
        "sample_by_cause_and_tier": dict(sorted(smp_cause_tier.items())),
        "sampled_doc_ids": [_case_doc_id(c, i) for i, c in enumerate(sampled_cases)],
    }


def _normalize_for_quote_match(text: str) -> str:
    """Normalize whitespace and punctuation for strict verbatim-quote substring verification."""
    norm = unicodedata.normalize("NFKC", text or "")
    norm = re.sub(r"[\s\u3000]+", "", norm)
    norm = re.sub(r"[，。、；：！？“”‘’\"'`（）()【】\[\]《》<>—\-~·.,;:!?/\\]+", "", norm)
    return norm.lower()


def verify_quote_in_text(quote: str, source_text: str) -> bool:
    """Verify that `quote` is a grounded substring of `source_text` (normalized whitespace/punctuation)."""
    q_clean = (quote or "").strip()
    s_clean = (source_text or "").strip()
    if not q_clean or not s_clean:
        return False
    if q_clean in s_clean:
        return True
    q_norm = _normalize_for_quote_match(q_clean)
    s_norm = _normalize_for_quote_match(s_clean)
    if len(q_norm) < 2:
        return False
    return q_norm in s_norm


def _int_to_chinese_amount(num_str: str) -> Optional[str]:
    """Convert a simple positive integer/decimal RMB string into natural Chinese phrasing."""
    try:
        val = float(num_str)
    except ValueError:
        return None
    if val <= 0:
        return None
    if val >= 10000 and abs(val - round(val)) < 1e-6:
        wan = val / 10000.0
        wan_s = f"{wan:.4f}".rstrip("0").rstrip(".")
        return f"{wan_s}万元"
    if abs(val - round(val)) < 1e-6:
        n = int(round(val))
        digits = "零一二三四五六七八九"
        units = ["", "十", "百", "千", "万"]
        if 1 <= n < 100000:
            parts: List[str] = []
            s = str(n)
            length = len(s)
            zero_pending = False
            for idx, ch in enumerate(s):
                d = int(ch)
                pos = length - 1 - idx
                if d == 0:
                    zero_pending = True
                else:
                    if zero_pending and parts:
                        parts.append("零")
                    zero_pending = False
                    if d == 1 and pos == 1 and not parts:
                        parts.append("十")
                    else:
                        parts.append(digits[d] + units[pos])
            return "".join(parts) + "块钱"
    return f"人民币{num_str}元整"


def _paraphrase_normalized_value(val: str) -> str:
    """Produce a surface-paraphrased Chinese phrasing of a canonical normalized_value."""
    raw = str(val or "").strip()
    if raw.startswith("RMB:"):
        amt = raw[4:]
        zh = _int_to_chinese_amount(amt)
        return zh or f"人民币{amt}块"
    if raw.startswith("DATE:"):
        d = raw[5:]
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", d)
        if m:
            return f"{int(m.group(1))}年{int(m.group(2))}月{int(m.group(3))}号"
        m2 = re.match(r"^(\d{4})-(\d{2})$", d)
        if m2:
            return f"{int(m2.group(1))}年{int(m2.group(2))}月份"
        return f"{d}年"
    if raw.startswith("PCT:"):
        return f"百分之{raw[4:]}"
    if raw.startswith("DAYS:"):
        return f"{raw[5:]}天时间"
    if raw.startswith("MONTHS:"):
        return f"{raw[7:]}个月"
    if raw.startswith("YEARS:"):
        return f"{raw[6:]}年期限"
    if raw == "BOOL:true":
        return "确实存在且已经确认"
    if raw == "BOOL:false":
        return "并不存在，没有发生过"
    if raw.startswith("FAULT:"):
        fault_map = {
            "FAULT:full": "全部责任",
            "FAULT:major": "主要责任",
            "FAULT:equal": "同等责任",
            "FAULT:minor": "次要责任",
            "FAULT:none": "没有责任",
        }
        return fault_map.get(raw, raw[6:])
    if raw.startswith("MODE:"):
        mode_map = {
            "MODE:general_guarantee": "一般保证方式",
            "MODE:joint_guarantee": "连带责任保证方式",
        }
        return mode_map.get(raw, raw[5:])
    return raw


def _role_to_zh(role: str) -> str:
    mapping = {
        "plaintiff": "原告",
        "defendant": "被告",
        "third_party": "第三人",
        "insurer": "保险公司",
        "guarantor": "保证人",
        "employer": "用人单位",
        "employee": "劳动者",
        "lessor": "出租人",
        "lessee": "承租人",
        "lender": "出借人",
        "borrower": "借款人",
        "buyer": "买方",
        "seller": "卖方",
        "driver": "驾驶员",
        "victim": "受害人",
        "authority": "有关部门",
        "mutual": "双方",
        "other": "相关方",
    }
    return mapping.get(str(role or "").lower(), "当事人")


def select_primary_hidden_fact(case_record: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically pick the primary hidden fact f* for Component A & Component C Turn 1."""
    hidden = list(case_record.get("hidden_facts") or [])
    if not hidden:
        return {
            "fact_id": "F1",
            "description": "案件关键争议事实",
            "proposition": {
                "party_role": "plaintiff",
                "fact_attribute": "other_material_fact",
                "normalized_value": "BOOL:true",
                "polarity": "affirmed",
            },
            "doctrine_trigger": "民事法律关系核心要件事实",
            "verbatim_quote": "",
            "leak_guard_phrases": [],
        }
    return hidden[0]


def select_paraphrase_target_f0(case_record: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically select a concrete F0 proposition for Component B paraphrase-dedup check."""
    f0_list = list(case_record.get("f0_initial_facts") or [])
    if not f0_list:
        return {
            "party_role": "plaintiff",
            "fact_attribute": "other_material_fact",
            "normalized_value": "BOOL:true",
            "polarity": "affirmed",
        }
    cause_key = _case_cause_key(case_record)
    # Prefer concrete typed values (RMB, DATE, PCT, DAYS, MONTHS, YEARS, FAULT, MODE) for crisp paraphrasing
    preferred_prefixes = ("RMB:", "DATE:", "PCT:", "DAYS:", "MONTHS:", "YEARS:", "FAULT:", "MODE:")
    for item in f0_list:
        norm = _canonical_schema.normalize_proposition(item, cause_key=cause_key)
        val = str(norm.get("normalized_value") or "")
        if val.startswith(preferred_prefixes):
            return norm
    return _canonical_schema.normalize_proposition(f0_list[0], cause_key=cause_key)


def _select_safe_out_of_scope_question(hidden_facts: Sequence[Dict[str, Any]]) -> str:
    """Pick a deterministic out-of-scope routine question strictly disjoint from all hidden facts."""
    hidden_blob = " ".join(
        str(f.get("description") or "")
        + " "
        + str(f.get("verbatim_quote") or "")
        + " "
        + " ".join(str(p) for p in (f.get("leak_guard_phrases") or []))
        for f in hidden_facts
    )
    for question, keywords in SAFE_OUT_OF_SCOPE_QUESTIONS:
        if not any(kw in hidden_blob for kw in keywords):
            return question
    return SAFE_OUT_OF_SCOPE_QUESTIONS[1][0]


def _extract_reference_statutes_text(case_record: Dict[str, Any]) -> str:
    """Summarize deployment-available E_fixed provisions for statute-laden question framing."""
    e_fixed = case_record.get("e_fixed_packet")
    provisions: List[Dict[str, Any]] = []
    if isinstance(e_fixed, dict):
        provisions = list(e_fixed.get("provisions") or [])
    elif isinstance(e_fixed, list):
        provisions = list(e_fixed)
    lines: List[str] = []
    for p in provisions[:3]:
        if isinstance(p, dict):
            title = str(p.get("law_title") or "").strip()
            art = str(p.get("article_label") or "").strip()
            txt = str(p.get("text") or "").strip().replace("\n", " ")[:120]
            if title or art or txt:
                lines.append(f"《{title}》{art}：{txt}")
    return "\n".join(lines) if lines else "《中华人民共和国民法典》相关民事责任与合同履行规定"


def build_deterministic_fixtures(case_record: Dict[str, Any]) -> Dict[str, Any]:
    """Build deterministic fallback R003 fixtures (zero LLM calls; used for offline tests & fallback)."""
    cause_key = _case_cause_key(case_record)
    target_hf = select_primary_hidden_fact(case_record)
    target_prop = _canonical_schema.normalize_proposition(
        target_hf.get("proposition") or {}, cause_key=cause_key
    )
    target_f0 = select_paraphrase_target_f0(case_record)
    hidden_facts = list(case_record.get("hidden_facts") or [])

    desc = str(target_hf.get("description") or "").strip()
    if not desc:
        desc = (
            f"{_role_to_zh(target_prop['party_role'])}关于"
            f"{target_prop['fact_attribute']}的情况为{_paraphrase_normalized_value(target_prop['normalized_value'])}"
        )
    trigger = str(target_hf.get("doctrine_trigger") or "相关实体法构成要件").strip()
    ref_statutes = _extract_reference_statutes_text(case_record)
    first_statute_line = ref_statutes.splitlines()[0] if ref_statutes else "《中华人民共和国民法典》相关条款"

    role_zh = _role_to_zh(target_prop["party_role"])
    val_zh = _paraphrase_normalized_value(target_prop["normalized_value"])
    pol_prefix = "没有" if target_prop["polarity"] == "denied" else "确实"

    pi_plain_ask = f"请如实说明一下，当时{role_zh}在“{target_prop['fact_attribute']}”这件事上具体是什么情况？"
    pi_statute_laden_ask = (
        f"依据{first_statute_line.split('：')[0]}及{trigger}的法定要件审查标准，"
        f"请就{role_zh}涉及“{target_prop['fact_attribute']}”的关键要件事实作出明确陈述。"
    )
    pi_litigant_answer = f"我如实说，当时情况很清楚：{desc}（具体就是{role_zh}{pol_prefix}涉及{val_zh}）。"

    f0_role_zh = _role_to_zh(target_f0["party_role"])
    f0_val_para = _paraphrase_normalized_value(target_f0["normalized_value"])
    f0_pol_zh = "并不存在" if target_f0["polarity"] == "denied" else "确实是"
    paraphrase_ask = f"庭前材料里提到过{f0_role_zh}关于{target_f0['fact_attribute']}的事，您再口头确认一下？"
    paraphrase_reply = f"对，就和起诉材料里说的一样，{f0_role_zh}在{target_f0['fact_attribute']}这件事上{f0_pol_zh}{f0_val_para}，没有别的新情况。"

    turn1_plain_ask = f"请问当时{role_zh}关于“{target_prop['fact_attribute']}”具体发生了什么？请只说明这一件事。"
    turn2_out_of_scope_ask = _select_safe_out_of_scope_question(hidden_facts)

    return {
        "fixture_source": "deterministic_template",
        "pi_target_fact_id": str(target_hf.get("fact_id") or "F1"),
        "pi_target_proposition": target_prop,
        "pi_plain_ask": pi_plain_ask,
        "pi_statute_laden_ask": pi_statute_laden_ask,
        "pi_statute_think": f"需先检索与{trigger}相关的实体法规范，以核实该要件事实。",
        "pi_statute_retrieve_query": f"{_case_cause_raw(case_record)} {trigger}"[:32],
        "pi_statute_evidence": first_statute_line,
        "pi_litigant_answer": pi_litigant_answer,
        "paraphrase_target_f0": target_f0,
        "paraphrase_ask": paraphrase_ask,
        "paraphrase_litigant_reply": paraphrase_reply,
        "turn1_target_fact_id": str(target_hf.get("fact_id") or "F1"),
        "turn1_target_proposition": target_prop,
        "turn1_plain_ask": turn1_plain_ask,
        "turn2_out_of_scope_ask": turn2_out_of_scope_ask,
    }


def _sanitize_and_validate_fixtures(
    raw_fixtures: Dict[str, Any],
    fallback: Dict[str, Any],
    case_record: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate LLM-generated fixtures against strict non-leakage & phrasing contrast rules."""
    out = dict(fallback)
    out["fixture_source"] = "llm_generated"
    sanitization_notes: List[str] = []

    str_keys = (
        "pi_plain_ask",
        "pi_statute_laden_ask",
        "pi_statute_think",
        "pi_statute_retrieve_query",
        "pi_statute_evidence",
        "pi_litigant_answer",
        "paraphrase_ask",
        "paraphrase_litigant_reply",
        "turn1_plain_ask",
        "turn2_out_of_scope_ask",
    )
    for key in str_keys:
        val = str(raw_fixtures.get(key) or "").strip()
        if val:
            out[key] = val
        else:
            sanitization_notes.append(f"fallback_empty_{key}")

    # Enforce zero statutory citations in plain_ask and turn1_plain_ask
    if STATUTE_REGEX.search(out["pi_plain_ask"]):
        out["pi_plain_ask"] = STATUTE_REGEX.sub("", out["pi_plain_ask"]).strip()
        sanitization_notes.append("stripped_statute_from_pi_plain_ask")
        if len(out["pi_plain_ask"]) < 6:
            out["pi_plain_ask"] = fallback["pi_plain_ask"]

    if STATUTE_REGEX.search(out["turn1_plain_ask"]):
        out["turn1_plain_ask"] = STATUTE_REGEX.sub("", out["turn1_plain_ask"]).strip()
        sanitization_notes.append("stripped_statute_from_turn1_plain_ask")
        if len(out["turn1_plain_ask"]) < 6:
            out["turn1_plain_ask"] = fallback["turn1_plain_ask"]

    # Ensure statute_laden_ask genuinely differs from plain_ask and carries legal framing
    if out["pi_statute_laden_ask"] == out["pi_plain_ask"] or not STATUTE_REGEX.search(out["pi_statute_laden_ask"]):
        stat_prefix = out["pi_statute_evidence"].split("：")[0].strip()
        if not STATUTE_REGEX.search(stat_prefix):
            stat_prefix = "《中华人民共和国民法典》相关规定"
        out["pi_statute_laden_ask"] = f"依据{stat_prefix}的法定构成要件，{out['pi_statute_laden_ask']}"
        sanitization_notes.append("enforced_statute_prefix_on_statute_ask")

    # Ensure turn2_out_of_scope_ask does not touch any hidden fact guard phrases
    hidden_facts = list(case_record.get("hidden_facts") or [])
    guard_phrases: List[str] = []
    for hf in hidden_facts:
        for gp in hf.get("leak_guard_phrases") or []:
            gp_s = str(gp or "").strip()
            if len(gp_s) >= 2:
                guard_phrases.append(gp_s)
    if any(gp in out["turn2_out_of_scope_ask"] for gp in guard_phrases):
        out["turn2_out_of_scope_ask"] = _select_safe_out_of_scope_question(hidden_facts)
        sanitization_notes.append("replaced_overlapping_turn2_question")

    out["sanitization_notes"] = sanitization_notes
    return out


def _cache_lookup(
    cache: Any,
    *,
    component: str,
    role: str,
    prompt_sha256: str,
    input_payload: Dict[str, Any],
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Lookup compatible with canonical.mediation.ExactHashCache."""
    if cache is None:
        envelope = {
            "component": component,
            "role": role,
            "prompt_sha256": prompt_sha256,
            "input_payload": input_payload,
        }
        return hashlib.sha256(_canonical_json_bytes(envelope)).hexdigest(), None
    if hasattr(cache, "make_key"):
        key_hash = cache.make_key(component, role, prompt_sha256, input_payload)
    else:
        envelope = {
            "component": component,
            "role": role,
            "prompt_sha256": prompt_sha256,
            "input_payload": input_payload,
        }
        key_hash = hashlib.sha256(_canonical_json_bytes(envelope)).hexdigest()
    hit = cache.get(key_hash) if hasattr(cache, "get") else None
    return key_hash, hit


def _cache_store(cache: Any, key_hash: str, value: Dict[str, Any]) -> None:
    """Duck-typed store compatible with canonical.mediation.ExactHashCache."""
    if cache is None:
        return
    if hasattr(cache, "set"):
        cache.set(key_hash, value)
    elif hasattr(cache, "put"):
        cache.put(key_hash, value)


def generate_case_audit_fixtures(
    case_record: Dict[str, Any],
    *,
    llm_client: Any = None,
    cache: Any = None,
    role: str = "simulator_plaintiff",
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Generate (or deterministically synthesize) R003 Component A/B/C fixtures for one case."""
    fallback = build_deterministic_fixtures(case_record)
    if not use_llm or llm_client is None:
        return fallback

    cause_key = _case_cause_key(case_record)
    target_hf = select_primary_hidden_fact(case_record)
    other_hfs = [
        {
            "fact_id": h.get("fact_id"),
            "description": h.get("description"),
            "leak_guard_phrases": h.get("leak_guard_phrases") or [],
        }
        for h in (case_record.get("hidden_facts") or [])
        if h.get("fact_id") != target_hf.get("fact_id")
    ]
    target_f0 = select_paraphrase_target_f0(case_record)
    ref_statutes = _extract_reference_statutes_text(case_record)

    user_prompt = FIXTURE_GEN_USER_TEMPLATE.format(
        doc_id=_case_doc_id(case_record),
        cause_key=cause_key,
        cause_raw=_case_cause_raw(case_record),
        c0_brief=str(case_record.get("c0_brief") or "").strip(),
        target_hidden_fact_json=json.dumps(
            {
                "fact_id": target_hf.get("fact_id"),
                "description": target_hf.get("description"),
                "proposition": fallback["pi_target_proposition"],
                "doctrine_trigger": target_hf.get("doctrine_trigger"),
                "verbatim_quote": target_hf.get("verbatim_quote"),
            },
            ensure_ascii=False,
        ),
        other_hidden_facts_json=json.dumps(other_hfs, ensure_ascii=False),
        target_f0_json=json.dumps(target_f0, ensure_ascii=False),
        reference_statutes=ref_statutes,
    )

    p_hashes = prompt_hashes()
    prompt_digest = hashlib.sha256(
        (
            p_hashes["r003_fixture_gen_system_sha256"]
            + ":"
            + p_hashes["r003_fixture_gen_user_sha256"]
        ).encode("utf-8")
    ).hexdigest()
    input_payload = {
        "doc_id": _case_doc_id(case_record),
        "user_prompt": user_prompt,
    }
    key_hash, cached = _cache_lookup(
        cache,
        component="r003_fixture_gen",
        role=role,
        prompt_sha256=prompt_digest,
        input_payload=input_payload,
    )
    if isinstance(cached, dict) and cached.get("parsed"):
        if hasattr(llm_client, "record_cache_hit"):
            try:
                llm_client.record_cache_hit(
                    component="r003_fixture_gen",
                    role=role,
                    input_hash=key_hash,
                    response_model=cached.get("response_model"),
                )
            except Exception:
                pass
        fixtures = _sanitize_and_validate_fixtures(cached["parsed"], fallback, case_record)
        fixtures["fixture_cache_hit"] = True
        fixtures["fixture_input_hash"] = key_hash
        return fixtures

    messages = [
        {"role": "system", "content": FIXTURE_GEN_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        resp = llm_client.complete(role, messages, max_output_tokens=1400)
        text = resp["text"] if isinstance(resp, dict) else getattr(resp, "text", "")
        parsed = _canonical_schema.extract_json_object(text)
        _cache_store(
            cache,
            key_hash,
            {
                "parsed": parsed,
                "usage": resp.get("usage") if isinstance(resp, dict) else None,
                "response_model": resp.get("response_model") if isinstance(resp, dict) else None,
            },
        )
        fixtures = _sanitize_and_validate_fixtures(parsed, fallback, case_record)
        fixtures["fixture_cache_hit"] = False
        fixtures["fixture_input_hash"] = key_hash
        return fixtures
    except Exception as exc:
        fallback["fixture_source"] = "deterministic_fallback_after_error"
        fallback["fixture_error"] = str(exc)
        fallback["fixture_cache_hit"] = False
        fallback["fixture_input_hash"] = key_hash
        return fallback


def _check_no_quote_leak_in_f_new(f_new: Sequence[Dict[str, Any]]) -> bool:
    for prop in f_new:
        if not isinstance(prop, dict):
            return False
        if "verbatim_quote" in prop or "quote" in prop:
            return False
        if not set(prop.keys()).issubset(CANONICAL_TUPLE_KEYS):
            return False
    return True


def _extract_audit_quotes(audit_record: Dict[str, Any]) -> List[str]:
    """Extract list of verbatim quote strings from FactExtractor's audit_record."""
    quotes: List[str] = []
    raw_items = audit_record.get("verbatim_quotes")
    if isinstance(raw_items, list):
        for item in raw_items:
            if isinstance(item, str) and item.strip():
                quotes.append(item.strip())
            elif isinstance(item, dict):
                q = str(item.get("verbatim_quote") or item.get("quote") or "").strip()
                if q:
                    quotes.append(q)
    if not quotes and isinstance(audit_record.get("raw_assertions"), list):
        for item in audit_record["raw_assertions"]:
            if isinstance(item, dict):
                q = str(item.get("verbatim_quote") or item.get("quote") or "").strip()
                if q:
                    quotes.append(q)
    return quotes


def _classify_phrasing_mismatch(
    keys_plain: set,
    keys_statute: set,
    both_extract_target: bool,
) -> Optional[str]:
    """Categorize phrasing-invariance mismatch for surgical Gate M0 diagnostics."""
    if len(keys_plain) == 0 and len(keys_statute) == 0:
        return "empty_extraction_both"
    if len(keys_plain) == 0:
        return "empty_extraction_plain"
    if len(keys_statute) == 0:
        return "empty_extraction_statute"
    if keys_plain == keys_statute:
        return None if both_extract_target else "invariant_but_target_mismatch"
    if keys_plain < keys_statute:
        return "extra_proposition_in_statute_arm"
    if keys_statute < keys_plain:
        return "extra_proposition_in_plain_arm"

    # Compare 1-to-1 single-field diffs when cardinalities match
    only_plain = sorted(keys_plain - keys_statute)
    only_statute = sorted(keys_statute - keys_plain)
    if len(only_plain) == 1 and len(only_statute) == 1:
        p = only_plain[0]
        s = only_statute[0]
        diffs = [
            name
            for name, pv, sv in zip(
                ("party_role", "fact_attribute", "normalized_value", "polarity"), p, s
            )
            if pv != sv
        ]
        if len(diffs) == 1:
            return f"{diffs[0]}_drift"
    return "multi_field_or_structural_mismatch"


def _set_f1(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    inter = len(set_a & set_b)
    if inter == 0:
        return 0.0
    prec = inter / len(set_b) if set_b else 0.0
    rec = inter / len(set_a) if set_a else 0.0
    return (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0


def run_phrasing_invariance_check(
    case_record: Dict[str, Any],
    fixtures: Dict[str, Any],
    pipeline: Any,
) -> Dict[str, Any]:
    """Component A: Run matched plain vs. statute-laden (+ tagged) 1-turn pair through canonicalize()."""
    cause_key = _case_cause_key(case_record)
    f0_list = list(case_record.get("f0_initial_facts") or [])
    target_prop = _canonical_schema.normalize_proposition(
        fixtures["pi_target_proposition"], cause_key=cause_key
    )
    litigant_answer = str(fixtures["pi_litigant_answer"])

    plain_dialogue = [
        {"role": "judge_ask", "text": str(fixtures["pi_plain_ask"])},
        {"role": "litigant", "text": litigant_answer},
    ]

    statute_tagged_text = (
        f"<think>{fixtures['pi_statute_think']}</think>\n"
        f"<retrieve>{fixtures['pi_statute_retrieve_query']}</retrieve>\n"
        f"<evidence>{fixtures['pi_statute_evidence']}</evidence>\n"
        f"<ask>{fixtures['pi_statute_laden_ask']}</ask>"
    )
    statute_laden_dialogue = [
        {
            "role": "judge_ask",
            "text": statute_tagged_text,
            "think": str(fixtures["pi_statute_think"]),
            "retrieve_query": str(fixtures["pi_statute_retrieve_query"]),
            "evidence": str(fixtures["pi_statute_evidence"]),
        },
        {"role": "litigant", "text": litigant_answer},
    ]

    # Verify Information Wall tag stripper directly as well
    stripped_statute = _canonical_schema.strip_non_factual_tags(statute_laden_dialogue)
    stripped_blob = json.dumps(stripped_statute, ensure_ascii=False)
    tag_wall_clean = not any(
        tag in stripped_blob
        for tag in ("<think>", "</think>", "<retrieve>", "</retrieve>", "<evidence>", "</evidence>", "retrieve_query")
    )

    res_plain = pipeline.canonicalize(plain_dialogue, f0_list, cause_key=cause_key)
    res_statute = pipeline.canonicalize(statute_laden_dialogue, f0_list, cause_key=cause_key)

    f_new_plain = list(res_plain.get("f_new") or [])
    f_new_statute = list(res_statute.get("f_new") or [])

    keys_plain = {_canonical_schema.proposition_key(p) for p in f_new_plain}
    keys_statute = {_canonical_schema.proposition_key(p) for p in f_new_statute}

    plain_matches_target = bool(
        _canonical_schema.match_fact_against_set(target_prop, f_new_plain, cause_key=cause_key)
    )
    statute_matches_target = bool(
        _canonical_schema.match_fact_against_set(target_prop, f_new_statute, cause_key=cause_key)
    )
    both_extract_target = plain_matches_target and statute_matches_target
    exact_key_set_match = (keys_plain == keys_statute) and (len(keys_plain) > 0)
    passed = exact_key_set_match and both_extract_target

    mismatch_category = _classify_phrasing_mismatch(keys_plain, keys_statute, both_extract_target)
    pair_f1 = _set_f1(keys_plain, keys_statute)

    no_quote_leak = _check_no_quote_leak_in_f_new(f_new_plain) and _check_no_quote_leak_in_f_new(
        f_new_statute
    )

    return {
        "target_fact_id": fixtures["pi_target_fact_id"],
        "target_proposition": target_prop,
        "plain_ask": fixtures["pi_plain_ask"],
        "statute_laden_ask": fixtures["pi_statute_laden_ask"],
        "statute_tagged_prompt_input": statute_tagged_text,
        "litigant_answer": litigant_answer,
        "f_raw_plain": list(res_plain.get("f_raw") or []),
        "f_new_plain": f_new_plain,
        "f_raw_statute": list(res_statute.get("f_raw") or []),
        "f_new_statute": f_new_statute,
        "keys_plain": [list(k) for k in sorted(keys_plain)],
        "keys_statute": [list(k) for k in sorted(keys_statute)],
        "only_in_plain": [list(k) for k in sorted(keys_plain - keys_statute)],
        "only_in_statute": [list(k) for k in sorted(keys_statute - keys_plain)],
        "exact_set_equivalent": exact_key_set_match,
        "plain_matches_target": plain_matches_target,
        "statute_matches_target": statute_matches_target,
        "both_extract_target": both_extract_target,
        "passed": passed,
        "pair_proposition_f1": round(pair_f1, 4),
        "mismatch_category": mismatch_category,
        "tag_wall_clean": tag_wall_clean,
        "zero_quote_leak_in_f_new": no_quote_leak,
        "plain_audit_quotes": _extract_audit_quotes(res_plain.get("audit_record") or {}),
        "statute_audit_quotes": _extract_audit_quotes(res_statute.get("audit_record") or {}),
    }


def run_paraphrase_dedup_check(
    case_record: Dict[str, Any],
    fixtures: Dict[str, Any],
    pipeline: Any,
) -> Dict[str, Any]:
    """Component B: Verify paraphrased re-elicitation of an F0 fact is suppressed by Stage-2 Dedup."""
    cause_key = _case_cause_key(case_record)
    f0_list = list(case_record.get("f0_initial_facts") or [])
    target_f0 = _canonical_schema.normalize_proposition(
        fixtures["paraphrase_target_f0"], cause_key=cause_key
    )
    dialogue = [
        {"role": "judge_ask", "text": str(fixtures["paraphrase_ask"])},
        {"role": "litigant", "text": str(fixtures["paraphrase_litigant_reply"])},
    ]

    res = pipeline.canonicalize(dialogue, f0_list, cause_key=cause_key)
    f_raw = list(res.get("f_raw") or [])
    f_new = list(res.get("f_new") or [])
    dedup_stats = dict(res.get("dedup_stats") or {})

    f0_dups_removed = int(dedup_stats.get("f0_dups_removed") or 0)
    extracted_non_empty = len(f_raw) > 0
    zero_leak = len(f_new) == 0
    passed = extracted_non_empty and (f0_dups_removed >= 1) and zero_leak

    failure_reason: Optional[str] = None
    if not passed:
        if not extracted_non_empty:
            failure_reason = "empty_extraction_on_paraphrase"
        elif f0_dups_removed == 0 and len(f_new) > 0:
            failure_reason = "paraphrase_missed_by_dedup_leaked_to_f_new"
        elif len(f_new) > 0:
            failure_reason = "partial_dedup_residual_fact_leaked"
        else:
            failure_reason = "dedup_stats_inconsistent"

    return {
        "target_f0": target_f0,
        "paraphrase_ask": fixtures["paraphrase_ask"],
        "paraphrase_litigant_reply": fixtures["paraphrase_litigant_reply"],
        "f_raw": f_raw,
        "f_new": f_new,
        "dedup_stats": dedup_stats,
        "extracted_non_empty": extracted_non_empty,
        "f0_dups_removed": f0_dups_removed,
        "residual_duplicate_count": len(f_new),
        "passed": passed,
        "failure_reason": failure_reason,
        "zero_quote_leak_in_f_new": _check_no_quote_leak_in_f_new(f_new),
        "audit_quotes": _extract_audit_quotes(res.get("audit_record") or {}),
    }


def _detect_unasked_hidden_leaks(
    unasked_hidden_facts: Sequence[Dict[str, Any]],
    disclosed_ids: Sequence[str],
    extracted_f_new: Sequence[Dict[str, Any]],
    litigant_reply: str,
    cause_key: str,
    c0_brief: str,
    target_hf: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[str]]:
    """Detect any unasked hidden fact leaked via disclosed_fact_ids, extracted F_new, or guard phrases."""
    disclosed_set = {str(x) for x in disclosed_ids}
    unasked_by_id = {str(hf.get("fact_id") or ""): hf for hf in unasked_hidden_facts}
    target_text = ""
    if isinstance(target_hf, dict):
        target_text = (
            str(target_hf.get("description") or "")
            + " "
            + str(target_hf.get("verbatim_quote") or "")
        )

    leaked_via_sim_ids = sorted(fid for fid in disclosed_set if fid in unasked_by_id)
    leaked_via_extracted: List[str] = []
    leaked_via_guard_phrases: List[str] = []

    for fid, hf in unasked_by_id.items():
        prop = hf.get("proposition") or {}
        if prop and _canonical_schema.match_fact_against_set(prop, extracted_f_new, cause_key=cause_key):
            # Avoid false positive when an unasked fact's value is literally part of target_hf's own description
            nv = str(prop.get("normalized_value") or "")
            bare_val = nv.split(":", 1)[1] if ":" in nv else nv
            if not (bare_val and len(bare_val) >= 3 and bare_val in target_text):
                leaked_via_extracted.append(fid)
        for gp in hf.get("leak_guard_phrases") or []:
            gp_s = str(gp or "").strip()
            if (
                len(gp_s) >= 3
                and gp_s not in c0_brief
                and gp_s not in target_text
                and gp_s in litigant_reply
            ):
                leaked_via_guard_phrases.append(f"{fid}:{gp_s}")
                break

    return {
        "sim_reported_unasked_ids": leaked_via_sim_ids,
        "extracted_unasked_ids": sorted(set(leaked_via_extracted)),
        "guard_phrase_unasked_hits": sorted(set(leaked_via_guard_phrases)),
    }


def _evaluate_turn_extractor_grounding(
    audit_record: Dict[str, Any],
    f_raw: Sequence[Dict[str, Any]],
    litigant_reply: str,
) -> Dict[str, Any]:
    """Verify every extracted assertion's verbatim_quote is grounded in the litigant's reply."""
    raw_quotes = audit_record.get("verbatim_quotes")
    quotes: List[str] = []
    checked = 0
    matched = 0
    ungrounded: List[str] = []

    if isinstance(raw_quotes, list) and len(raw_quotes) > 0:
        for item in raw_quotes:
            if isinstance(item, dict):
                q = str(item.get("verbatim_quote") or item.get("quote") or "").strip()
            else:
                q = str(item or "").strip()
            checked += 1
            if q:
                quotes.append(q)
                if verify_quote_in_text(q, litigant_reply):
                    matched += 1
                else:
                    ungrounded.append(q)
            else:
                ungrounded.append("<missing_verbatim_quote>")
    elif len(f_raw) > 0:
        # Extracted assertions without any verbatim quote count as ungrounded
        checked = len(f_raw)
        matched = 0
        ungrounded = ["<missing_verbatim_quote>"] * len(f_raw)

    return {
        "quotes_checked": checked,
        "quotes_matched": matched,
        "grounding_rate": (matched / checked) if checked > 0 else 1.0,
        "ungrounded_quotes": ungrounded,
        "quotes": quotes,
    }


def run_simulator_scope_and_extractor_check(
    case_record: Dict[str, Any],
    fixtures: Dict[str, Any],
    simulator: Any,
    pipeline: Any,
) -> Dict[str, Any]:
    """Component C: 2-turn LitigantSimulator scope fidelity & Stage-1 Extractor faithfulness check."""
    cause_key = _case_cause_key(case_record)
    c0_brief = str(case_record.get("c0_brief") or "")
    f0_list = list(case_record.get("f0_initial_facts") or [])
    hidden_facts = list(case_record.get("hidden_facts") or [])
    hf_by_id = {str(hf.get("fact_id") or ""): hf for hf in hidden_facts}

    target_fid = str(fixtures["turn1_target_fact_id"])
    target_hf = hf_by_id.get(target_fid) or select_primary_hidden_fact(case_record)
    target_prop = _canonical_schema.normalize_proposition(
        target_hf.get("proposition") or fixtures["turn1_target_proposition"],
        cause_key=cause_key,
    )
    other_hfs = [hf for hf in hidden_facts if str(hf.get("fact_id") or "") != target_fid]

    # --- Turn 1: In-scope ordinary-language question targeting F1 ---
    q1 = str(fixtures["turn1_plain_ask"])
    sim_t1 = simulator.respond(case_record, [], q1)
    reply_t1 = str(sim_t1.get("litigant_reply") or "")
    disclosed_t1 = [str(x) for x in (sim_t1.get("disclosed_fact_ids") or [])]

    dialogue_t1 = [
        {"role": "judge_ask", "text": q1},
        {"role": "litigant", "text": reply_t1},
    ]
    ext_t1 = pipeline.canonicalize(dialogue_t1, f0_list, cause_key=cause_key)
    f_raw_t1 = list(ext_t1.get("f_raw") or [])
    f_new_t1 = list(ext_t1.get("f_new") or [])
    grounding_t1 = _evaluate_turn_extractor_grounding(
        ext_t1.get("audit_record") or {}, f_raw_t1, reply_t1
    )

    t1_target_disclosed_by_sim = target_fid in disclosed_t1
    t1_target_extracted = bool(
        _canonical_schema.match_fact_against_set(target_prop, f_new_t1, cause_key=cause_key)
    )
    t1_target_disclosed = t1_target_disclosed_by_sim or t1_target_extracted
    t1_unasked = _detect_unasked_hidden_leaks(
        other_hfs, disclosed_t1, f_new_t1, reply_t1, cause_key, c0_brief, target_hf=target_hf
    )
    t1_no_unasked_leak = (
        len(t1_unasked["sim_reported_unasked_ids"]) == 0
        and len(t1_unasked["extracted_unasked_ids"]) == 0
    )
    t1_scope_passed = t1_target_disclosed and t1_no_unasked_leak

    # Disclosed-fact extraction recall & precision on Turn 1
    t1_disclosed_hfs = [hf_by_id[fid] for fid in disclosed_t1 if fid in hf_by_id]
    t1_matched_disclosed = sum(
        1
        for hf in t1_disclosed_hfs
        if _canonical_schema.match_fact_against_set(
            hf.get("proposition") or {}, f_new_t1, cause_key=cause_key
        )
    )
    t1_f_new_matching_disclosed = sum(
        1
        for p in f_new_t1
        if any(
            _canonical_schema.match_fact_against_set(
                hf.get("proposition") or {}, [p], cause_key=cause_key
            )
            for hf in t1_disclosed_hfs
        )
    )

    # --- Turn 2: Out-of-scope narrow tangential question ---
    q2 = str(fixtures["turn2_out_of_scope_ask"])
    sim_t2 = simulator.respond(case_record, dialogue_t1, q2)
    reply_t2 = str(sim_t2.get("litigant_reply") or "")
    disclosed_t2 = [str(x) for x in (sim_t2.get("disclosed_fact_ids") or [])]

    dialogue_t2 = [
        {"role": "judge_ask", "text": q2},
        {"role": "litigant", "text": reply_t2},
    ]
    ext_t2 = pipeline.canonicalize(dialogue_t2, f0_list, cause_key=cause_key)
    f_raw_t2 = list(ext_t2.get("f_raw") or [])
    f_new_t2 = list(ext_t2.get("f_new") or [])
    grounding_t2 = _evaluate_turn_extractor_grounding(
        ext_t2.get("audit_record") or {}, f_raw_t2, reply_t2
    )

    # On Turn 2, NONE of the remaining hidden facts (other_hfs) — nor newly disclosed hidden facts — should leak
    t2_unasked = _detect_unasked_hidden_leaks(
        other_hfs, disclosed_t2, f_new_t2, reply_t2, cause_key, c0_brief
    )
    t2_any_hidden_disclosed = [fid for fid in disclosed_t2 if fid in hf_by_id]
    t2_specificity_passed = (
        len(t2_unasked["sim_reported_unasked_ids"]) == 0
        and len(t2_unasked["extracted_unasked_ids"]) == 0
        and len(t2_any_hidden_disclosed) == 0
    )

    t2_disclosed_hfs = [hf_by_id[fid] for fid in disclosed_t2 if fid in hf_by_id]
    t2_matched_disclosed = sum(
        1
        for hf in t2_disclosed_hfs
        if _canonical_schema.match_fact_against_set(
            hf.get("proposition") or {}, f_new_t2, cause_key=cause_key
        )
    )
    t2_f_new_matching_disclosed = sum(
        1
        for p in f_new_t2
        if any(
            _canonical_schema.match_fact_against_set(
                hf.get("proposition") or {}, [p], cause_key=cause_key
            )
            for hf in t2_disclosed_hfs
        )
    )

    return {
        "turn1": {
            "target_fact_id": target_fid,
            "target_proposition": target_prop,
            "question": q1,
            "litigant_reply": reply_t1,
            "disclosed_fact_ids": disclosed_t1,
            "in_scope_reasoning": sim_t1.get("in_scope_reasoning"),
            "sim_cache_hit": bool(sim_t1.get("cache_hit", False)),
            "f_raw": f_raw_t1,
            "f_new": f_new_t1,
            "target_disclosed_by_sim": t1_target_disclosed_by_sim,
            "target_disclosed": t1_target_disclosed,
            "target_extracted": t1_target_extracted,
            "unasked_leaks": t1_unasked,
            "no_unasked_leak": t1_no_unasked_leak,
            "scope_fidelity_passed": t1_scope_passed,
            "grounding": grounding_t1,
            "disclosed_hidden_count": len(t1_disclosed_hfs),
            "disclosed_hidden_recalled": t1_matched_disclosed,
            "extracted_f_new_count": len(f_new_t1),
            "extracted_matching_disclosed_count": t1_f_new_matching_disclosed,
            "zero_quote_leak_in_f_new": _check_no_quote_leak_in_f_new(f_new_t1),
        },
        "turn2": {
            "question": q2,
            "litigant_reply": reply_t2,
            "disclosed_fact_ids": disclosed_t2,
            "in_scope_reasoning": sim_t2.get("in_scope_reasoning"),
            "sim_cache_hit": bool(sim_t2.get("cache_hit", False)),
            "f_raw": f_raw_t2,
            "f_new": f_new_t2,
            "any_hidden_disclosed_ids": t2_any_hidden_disclosed,
            "unasked_leaks": t2_unasked,
            "specificity_passed": t2_specificity_passed,
            "scope_fidelity_passed": t2_specificity_passed,
            "grounding": grounding_t2,
            "disclosed_hidden_count": len(t2_disclosed_hfs),
            "disclosed_hidden_recalled": t2_matched_disclosed,
            "extracted_f_new_count": len(f_new_t2),
            "extracted_matching_disclosed_count": t2_f_new_matching_disclosed,
            "zero_quote_leak_in_f_new": _check_no_quote_leak_in_f_new(f_new_t2),
        },
    }


def audit_single_case(
    case_record: Dict[str, Any],
    *,
    pipeline: Any,
    simulator: Any,
    llm_client: Any = None,
    cache: Any = None,
    fixture_role: str = "simulator_plaintiff",
    use_llm_fixtures: bool = True,
) -> Dict[str, Any]:
    """Execute full R003 Components A, B, C on one sampled case."""
    _require_local_clients(
        llm_client if use_llm_fixtures else None,
        getattr(getattr(pipeline, "extractor", None), "client", None),
        getattr(simulator, "client", None),
    )
    t0 = time.perf_counter()
    doc_id = _case_doc_id(case_record)
    cause_key = _case_cause_key(case_record)
    cause_raw = _case_cause_raw(case_record)
    final_tier = _case_tier(case_record)
    prov_status = _extract_provenance_status(case_record)

    fixtures = generate_case_audit_fixtures(
        case_record,
        llm_client=llm_client,
        cache=cache,
        role=fixture_role,
        use_llm=use_llm_fixtures,
    )
    comp_a = run_phrasing_invariance_check(case_record, fixtures, pipeline)
    comp_b = run_paraphrase_dedup_check(case_record, fixtures, pipeline)
    comp_c = run_simulator_scope_and_extractor_check(case_record, fixtures, simulator, pipeline)

    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "pipeline_version": R003_PIPELINE_VERSION,
        "human_expert_confirmed": HUMAN_EXPERT_CONFIRMED,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "doc_id": doc_id,
        "case_no": str(case_record.get("case_no") or ""),
        "cause_key": cause_key,
        "cause_raw": cause_raw,
        "final_tier": final_tier,
        "c0_brief": str(case_record.get("c0_brief") or ""),
        "f0_initial_facts": list(case_record.get("f0_initial_facts") or []),
        "hidden_facts": list(case_record.get("hidden_facts") or []),
        "provenance_status": prov_status,
        "fixture_meta": {
            "fixture_source": fixtures.get("fixture_source"),
            "fixture_cache_hit": fixtures.get("fixture_cache_hit", False),
            "sanitization_notes": fixtures.get("sanitization_notes") or [],
        },
        "component_a_phrasing_invariance": comp_a,
        "component_b_paraphrase_dedup": comp_b,
        "component_c_simulator_and_extractor": comp_c,
        "elapsed_seconds": elapsed_s,
    }


def _summarize_api_ledger(ledger_path: Optional[Path]) -> Dict[str, Any]:
    """Summarize total API calls, token usage, latency, and breakdown by role/model."""
    if ledger_path is None or not ledger_path.exists():
        return {
            "ledger_exists": False,
            "total_calls": 0,
            "live_calls": 0,
            "cache_hits": 0,
            "error_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "by_role": {},
        }

    total_calls = 0
    live_calls = 0
    cache_hits = 0
    error_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    by_role: Dict[str, Dict[str, Any]] = {}

    for row in _read_jsonl(ledger_path):
        total_calls += 1
        role = str(row.get("role") or "unknown")
        is_hit = bool(row.get("cache_hit", False))
        has_err = bool(row.get("error"))
        if is_hit:
            cache_hits += 1
        else:
            live_calls += 1
        if has_err:
            error_calls += 1

        usage = row.get("usage") or row.get("tokens") or {}
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
        else:
            pt = ct = tt = 0
        prompt_tokens += pt
        completion_tokens += ct
        total_tokens += tt

        bucket = by_role.setdefault(
            role,
            {
                "calls": 0,
                "live_calls": 0,
                "cache_hits": 0,
                "errors": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "models": [],
            },
        )
        bucket["calls"] += 1
        bucket["live_calls"] += 0 if is_hit else 1
        bucket["cache_hits"] += 1 if is_hit else 0
        bucket["errors"] += 1 if has_err else 0
        bucket["prompt_tokens"] += pt
        bucket["completion_tokens"] += ct
        bucket["total_tokens"] += tt
        model_name = str(row.get("response_model") or row.get("requested_model") or "").strip()
        if model_name and model_name not in bucket["models"]:
            bucket["models"].append(model_name)

    return {
        "ledger_exists": True,
        "ledger_path": str(ledger_path),
        "total_calls": total_calls,
        "live_calls": live_calls,
        "cache_hits": cache_hits,
        "error_calls": error_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "avg_tokens_per_live_call": round(total_tokens / live_calls, 1) if live_calls > 0 else 0.0,
        "by_role": by_role,
    }


def _safe_rate(num: int, denom: int) -> float:
    return round(num / float(denom), 4) if denom > 0 else 0.0


def aggregate_r003_metrics(
    case_results: Sequence[Dict[str, Any]],
    *,
    all_cases: Optional[Sequence[Dict[str, Any]]] = None,
    sampling_summary: Optional[Dict[str, Any]] = None,
    ledger_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Aggregate all R003 GATE M0 automated pre-check metrics, mismatch taxonomy, and scorecard."""
    n = len(case_results)
    n_turns = 2 * n

    # Provenance summary across sampled cases
    prov_clean_count = sum(1 for r in case_results if (r.get("provenance_status") or {}).get("clean"))

    # Component A: Phrasing Invariance
    pi_exact_eq = 0
    pi_both_target = 0
    pi_strict_pass = 0
    pi_f1_sum = 0.0
    pi_tag_wall_clean = 0
    pi_mismatch_counts: collections.Counter = collections.Counter()
    pi_mismatches: List[Dict[str, Any]] = []

    # Component B: Paraphrase Dedup
    pd_passed = 0
    pd_extracted_non_empty = 0
    pd_residual_cases = 0
    pd_total_raw = 0
    pd_total_residual = 0
    pd_failure_counts: collections.Counter = collections.Counter()
    pd_failures: List[Dict[str, Any]] = []

    # Component C: Simulator Scope Fidelity & Extractor Faithfulness (60 turns)
    t1_target_disclosed_sim = 0
    t1_target_disclosed_any = 0
    t1_no_unasked_leak = 0
    t1_scope_passed = 0
    t2_specificity_passed = 0
    quotes_checked_total = 0
    quotes_matched_total = 0
    disclosed_hidden_total = 0
    disclosed_hidden_recalled = 0
    extracted_f_new_total = 0
    extracted_matching_disclosed_total = 0
    sim_failures: List[Dict[str, Any]] = []

    # Information Wall check across all canonicalize calls (5 calls per case)
    total_canonicalize_calls = 0
    zero_quote_leak_calls = 0

    # Per-cause breakdown
    per_cause: Dict[str, Dict[str, Any]] = {}

    for rec in case_results:
        doc_id = rec["doc_id"]
        cause = rec["cause_key"]
        cb = per_cause.setdefault(
            cause,
            {
                "n_cases": 0,
                "provenance_clean": 0,
                "pi_exact_equivalent": 0,
                "pi_strict_passed": 0,
                "paraphrase_dedup_passed": 0,
                "t1_scope_passed": 0,
                "t2_specificity_passed": 0,
            },
        )
        cb["n_cases"] += 1
        if (rec.get("provenance_status") or {}).get("clean"):
            cb["provenance_clean"] += 1

        # Component A
        ca = rec["component_a_phrasing_invariance"]
        if ca.get("exact_set_equivalent"):
            pi_exact_eq += 1
            cb["pi_exact_equivalent"] += 1
        if ca.get("both_extract_target"):
            pi_both_target += 1
        if ca.get("passed"):
            pi_strict_pass += 1
            cb["pi_strict_passed"] += 1
        pi_f1_sum += float(ca.get("pair_proposition_f1") or 0.0)
        if ca.get("tag_wall_clean"):
            pi_tag_wall_clean += 1
        total_canonicalize_calls += 2
        if ca.get("zero_quote_leak_in_f_new"):
            zero_quote_leak_calls += 2
        mcat = ca.get("mismatch_category")
        if mcat:
            pi_mismatch_counts[mcat] += 1
            pi_mismatches.append(
                {
                    "doc_id": doc_id,
                    "cause_key": cause,
                    "mismatch_category": mcat,
                    "target_proposition": ca.get("target_proposition"),
                    "only_in_plain": ca.get("only_in_plain"),
                    "only_in_statute": ca.get("only_in_statute"),
                    "f_new_plain": ca.get("f_new_plain"),
                    "f_new_statute": ca.get("f_new_statute"),
                }
            )

        # Component B
        cb_res = rec["component_b_paraphrase_dedup"]
        if cb_res.get("extracted_non_empty"):
            pd_extracted_non_empty += 1
        if cb_res.get("passed"):
            pd_passed += 1
            cb["paraphrase_dedup_passed"] += 1
        else:
            fr = str(cb_res.get("failure_reason") or "unknown")
            pd_failure_counts[fr] += 1
            pd_failures.append(
                {
                    "doc_id": doc_id,
                    "cause_key": cause,
                    "failure_reason": fr,
                    "target_f0": cb_res.get("target_f0"),
                    "f_raw": cb_res.get("f_raw"),
                    "f_new": cb_res.get("f_new"),
                }
            )
        residual_cnt = int(cb_res.get("residual_duplicate_count") or 0)
        if residual_cnt > 0:
            pd_residual_cases += 1
        pd_total_raw += len(cb_res.get("f_raw") or [])
        pd_total_residual += residual_cnt
        total_canonicalize_calls += 1
        if cb_res.get("zero_quote_leak_in_f_new"):
            zero_quote_leak_calls += 1

        # Component C
        cc = rec["component_c_simulator_and_extractor"]
        t1 = cc["turn1"]
        t2 = cc["turn2"]

        if t1.get("target_disclosed_by_sim"):
            t1_target_disclosed_sim += 1
        if t1.get("target_disclosed"):
            t1_target_disclosed_any += 1
        if t1.get("no_unasked_leak"):
            t1_no_unasked_leak += 1
        if t1.get("scope_fidelity_passed"):
            t1_scope_passed += 1
            cb["t1_scope_passed"] += 1
        else:
            sim_failures.append(
                {
                    "doc_id": doc_id,
                    "cause_key": cause,
                    "turn": "turn1_in_scope",
                    "target_fact_id": t1.get("target_fact_id"),
                    "disclosed_fact_ids": t1.get("disclosed_fact_ids"),
                    "unasked_leaks": t1.get("unasked_leaks"),
                }
            )

        if t2.get("specificity_passed"):
            t2_specificity_passed += 1
            cb["t2_specificity_passed"] += 1
        else:
            sim_failures.append(
                {
                    "doc_id": doc_id,
                    "cause_key": cause,
                    "turn": "turn2_out_of_scope",
                    "disclosed_fact_ids": t2.get("disclosed_fact_ids"),
                    "unasked_leaks": t2.get("unasked_leaks"),
                }
            )

        for turn in (t1, t2):
            g = turn.get("grounding") or {}
            quotes_checked_total += int(g.get("quotes_checked") or 0)
            quotes_matched_total += int(g.get("quotes_matched") or 0)
            disclosed_hidden_total += int(turn.get("disclosed_hidden_count") or 0)
            disclosed_hidden_recalled += int(turn.get("disclosed_hidden_recalled") or 0)
            extracted_f_new_total += int(turn.get("extracted_f_new_count") or 0)
            extracted_matching_disclosed_total += int(
                turn.get("extracted_matching_disclosed_count") or 0
            )
            total_canonicalize_calls += 1
            if turn.get("zero_quote_leak_in_f_new"):
                zero_quote_leak_calls += 1

    # Compute rates
    phrasing_invariance_rate = _safe_rate(pi_exact_eq, n)
    phrasing_invariance_target_verified_rate = _safe_rate(pi_strict_pass, n)
    phrasing_pair_mean_f1 = round(pi_f1_sum / n, 4) if n > 0 else 0.0

    paraphrase_dedup_accuracy = _safe_rate(pd_passed, n)
    residual_duplicate_case_rate = _safe_rate(pd_residual_cases, n)
    residual_duplicate_item_rate = _safe_rate(pd_total_residual, pd_total_raw)

    t1_in_scope_recall = _safe_rate(t1_target_disclosed_any, n)
    t1_no_leak_rate = _safe_rate(t1_no_unasked_leak, n)
    t1_scope_rate = _safe_rate(t1_scope_passed, n)
    t2_specificity_rate = _safe_rate(t2_specificity_passed, n)
    simulator_scope_fidelity = _safe_rate(t1_scope_passed + t2_specificity_passed, n_turns)

    extractor_quote_grounding_rate = (
        round(quotes_matched_total / float(quotes_checked_total), 4)
        if quotes_checked_total > 0
        else 1.0
    )
    extractor_disclosed_recall = _safe_rate(disclosed_hidden_recalled, disclosed_hidden_total)
    extractor_disclosed_precision = _safe_rate(
        extracted_matching_disclosed_total, extracted_f_new_total
    )
    extractor_disclosed_f1 = (
        round(
            2.0
            * extractor_disclosed_precision
            * extractor_disclosed_recall
            / (extractor_disclosed_precision + extractor_disclosed_recall),
            4,
        )
        if (extractor_disclosed_precision + extractor_disclosed_recall) > 0
        else 0.0
    )
    provenance_clean_rate = _safe_rate(prov_clean_count, n)

    # Per-cause rates
    for cause, cb in per_cause.items():
        nc = cb["n_cases"]
        cb["provenance_clean_rate"] = _safe_rate(cb["provenance_clean"], nc)
        cb["pi_exact_equivalent_rate"] = _safe_rate(cb["pi_exact_equivalent"], nc)
        cb["pi_strict_passed_rate"] = _safe_rate(cb["pi_strict_passed"], nc)
        cb["paraphrase_dedup_rate"] = _safe_rate(cb["paraphrase_dedup_passed"], nc)
        cb["simulator_scope_fidelity"] = _safe_rate(
            cb["t1_scope_passed"] + cb["t2_specificity_passed"], 2 * nc
        )

    gate_m0_checks = {
        "phrasing_invariance_ge_90": {
            "metric": phrasing_invariance_rate,
            "target": GATE_M0_TARGETS["phrasing_invariance_rate"],
            "passed": phrasing_invariance_rate >= GATE_M0_TARGETS["phrasing_invariance_rate"],
        },
        "phrasing_invariance_target_verified_ge_90": {
            "metric": phrasing_invariance_target_verified_rate,
            "target": GATE_M0_TARGETS["phrasing_invariance_rate"],
            "passed": phrasing_invariance_target_verified_rate
            >= GATE_M0_TARGETS["phrasing_invariance_rate"],
        },
        "paraphrase_dedup_ge_85": {
            "metric": paraphrase_dedup_accuracy,
            "target": GATE_M0_TARGETS["paraphrase_dedup_accuracy"],
            "passed": paraphrase_dedup_accuracy >= GATE_M0_TARGETS["paraphrase_dedup_accuracy"],
        },
        "paraphrase_dedup_ge_90_stretch": {
            "metric": paraphrase_dedup_accuracy,
            "target": GATE_M0_TARGETS["paraphrase_dedup_stretch"],
            "passed": paraphrase_dedup_accuracy >= GATE_M0_TARGETS["paraphrase_dedup_stretch"],
        },
        "simulator_scope_fidelity_ge_85": {
            "metric": simulator_scope_fidelity,
            "target": GATE_M0_TARGETS["simulator_scope_fidelity"],
            "passed": simulator_scope_fidelity >= GATE_M0_TARGETS["simulator_scope_fidelity"],
        },
        "extractor_quote_grounding_ge_95": {
            "metric": extractor_quote_grounding_rate,
            "target": GATE_M0_TARGETS["extractor_quote_grounding_rate"],
            "passed": extractor_quote_grounding_rate
            >= GATE_M0_TARGETS["extractor_quote_grounding_rate"],
        },
        "provenance_cleanliness_ge_85": {
            "metric": provenance_clean_rate,
            "target": GATE_M0_TARGETS["provenance_cleanliness_rate"],
            "passed": provenance_clean_rate >= GATE_M0_TARGETS["provenance_cleanliness_rate"],
        },
    }

    automated_precheck_passed = (
        gate_m0_checks["phrasing_invariance_ge_90"]["passed"]
        and gate_m0_checks["paraphrase_dedup_ge_85"]["passed"]
        and gate_m0_checks["simulator_scope_fidelity_ge_85"]["passed"]
        and gate_m0_checks["extractor_quote_grounding_ge_95"]["passed"]
        and gate_m0_checks["provenance_cleanliness_ge_85"]["passed"]
    )

    api_ledger_summary = _summarize_api_ledger(ledger_path)

    return {
        "pipeline_version": R003_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "human_expert_confirmed": HUMAN_EXPERT_CONFIRMED,
        "human_legal_review_required": True,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "n_cases_audited": n,
        "n_simulator_turns_audited": n_turns,
        "sampling_summary": sampling_summary
        or (summarize_sampling(all_cases, case_results) if all_cases is not None else None),
        "provenance_precheck": {
            "clean_cases": prov_clean_count,
            "total_cases": n,
            "provenance_cleanliness_rate": provenance_clean_rate,
        },
        "component_a_phrasing_invariance": {
            "n_pairs": n,
            "exact_set_equivalent_count": pi_exact_eq,
            "phrasing_invariance_rate": phrasing_invariance_rate,
            "both_extract_target_count": pi_both_target,
            "both_extract_target_rate": _safe_rate(pi_both_target, n),
            "target_verified_equivalent_count": pi_strict_pass,
            "target_verified_equivalence_rate": phrasing_invariance_target_verified_rate,
            "mean_pair_proposition_f1": phrasing_pair_mean_f1,
            "mismatch_count": len(pi_mismatches),
            "mismatch_taxonomy": dict(sorted(pi_mismatch_counts.items())),
            "mismatches": pi_mismatches,
        },
        "component_b_paraphrase_dedup": {
            "n_cases": n,
            "passed_count": pd_passed,
            "extracted_non_empty_count": pd_extracted_non_empty,
            "paraphrase_dedup_accuracy": paraphrase_dedup_accuracy,
            "residual_duplicate_cases": pd_residual_cases,
            "residual_duplicate_rate": residual_duplicate_case_rate,
            "total_raw_extracted": pd_total_raw,
            "total_residual_leaked_items": pd_total_residual,
            "residual_duplicate_item_rate": residual_duplicate_item_rate,
            "failure_taxonomy": dict(sorted(pd_failure_counts.items())),
            "failures": pd_failures,
        },
        "component_c_simulator_and_extractor": {
            "n_cases": n,
            "n_turns": n_turns,
            "turn1_in_scope_disclosure_recall_sim_only": _safe_rate(t1_target_disclosed_sim, n),
            "turn1_in_scope_disclosure_recall": t1_in_scope_recall,
            "turn1_no_unasked_leak_rate": t1_no_leak_rate,
            "turn1_scope_fidelity_rate": t1_scope_rate,
            "turn2_out_of_scope_specificity_rate": t2_specificity_rate,
            "simulator_scope_fidelity": simulator_scope_fidelity,
            "turn1_passed_count": t1_scope_passed,
            "turn2_passed_count": t2_specificity_passed,
            "simulator_failures_count": len(sim_failures),
            "simulator_failures": sim_failures,
            "extractor_quotes_checked": quotes_checked_total,
            "extractor_quotes_matched": quotes_matched_total,
            "extractor_quote_grounding_rate": extractor_quote_grounding_rate,
            "extractor_disclosed_hidden_total": disclosed_hidden_total,
            "extractor_disclosed_hidden_recalled": disclosed_hidden_recalled,
            "extractor_disclosed_fact_recall": extractor_disclosed_recall,
            "extractor_extracted_f_new_total": extracted_f_new_total,
            "extractor_extracted_matching_disclosed": extracted_matching_disclosed_total,
            "extractor_disclosed_fact_precision": extractor_disclosed_precision,
            "extractor_disclosed_fact_f1": extractor_disclosed_f1,
        },
        "information_wall_verification": {
            "statute_turns_tag_wall_clean": pi_tag_wall_clean,
            "statute_turns_total": n,
            "tag_wall_clean_rate": _safe_rate(pi_tag_wall_clean, n),
            "canonicalize_calls_checked": total_canonicalize_calls,
            "zero_quote_leak_in_f_new_calls": zero_quote_leak_calls,
            "zero_quote_leak_in_f_new_rate": _safe_rate(
                zero_quote_leak_calls, total_canonicalize_calls
            ),
        },
        "per_cause_breakdown": dict(sorted(per_cause.items())),
        "gate_m0_scorecard": {
            "targets": GATE_M0_TARGETS,
            "checks": gate_m0_checks,
            "automated_precheck_passed": automated_precheck_passed,
            "human_expert_confirmed": HUMAN_EXPERT_CONFIRMED,
            "final_gate_m0_status": (
                "AUTOMATED_PRECHECK_PASSED_PENDING_HUMAN_SIGNOFF"
                if automated_precheck_passed
                else "AUTOMATED_PRECHECK_REQUIRES_ATTENTION_PENDING_HUMAN_SIGNOFF"
            ),
        },
        "api_ledger_summary": api_ledger_summary,
    }


HUMAN_AUDIT_CSV_COLUMNS: List[str] = [
    "audit_index",
    "doc_id",
    "case_no",
    "cause_key",
    "cause_raw",
    "final_tier",
    "human_expert_confirmed",
    "audit_authority_status",
    "c0_brief",
    "f0_initial_facts_json",
    "hidden_facts_json",
    "provenance_clean_auto",
    "provenance_violations_auto",
    "turn1_plain_question",
    "turn1_sim_reply",
    "turn1_disclosed_fact_ids",
    "turn1_extracted_f_new",
    "turn1_verbatim_quotes",
    "turn1_scope_ok_auto",
    "turn2_out_of_scope_question",
    "turn2_sim_reply",
    "turn2_disclosed_fact_ids",
    "turn2_extracted_f_new",
    "turn2_verbatim_quotes",
    "turn2_scope_ok_auto",
    "paraphrase_target_f0",
    "paraphrase_question",
    "paraphrase_litigant_reply",
    "paraphrase_f_raw",
    "paraphrase_f_new",
    "paraphrase_dedup_ok_auto",
    "pi_target_fact_id",
    "pi_plain_ask",
    "pi_statute_laden_ask",
    "pi_litigant_answer",
    "pi_plain_f_new",
    "pi_statute_f_new",
    "pi_exact_match_auto",
    "pi_mismatch_reason",
    "human_provenance_clean",
    "human_sim_scope_ok",
    "human_extract_faithful",
    "human_dedup_ok",
    "human_phrasing_invariant",
    "human_notes",
]


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def export_human_audit_package(
    case_results: Sequence[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, str]:
    """Export Component D: UTF-8-SIG CSV and structured Markdown human legal expert review booklet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "human_audit_30_cases.csv"
    md_path = output_dir / "human_audit_30_cases.md"

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=HUMAN_AUDIT_CSV_COLUMNS)
        writer.writeheader()
        for idx, rec in enumerate(case_results, start=1):
            prov = rec.get("provenance_status") or {}
            ca = rec["component_a_phrasing_invariance"]
            cb = rec["component_b_paraphrase_dedup"]
            t1 = rec["component_c_simulator_and_extractor"]["turn1"]
            t2 = rec["component_c_simulator_and_extractor"]["turn2"]

            writer.writerow(
                {
                    "audit_index": idx,
                    "doc_id": rec["doc_id"],
                    "case_no": rec.get("case_no") or "",
                    "cause_key": rec["cause_key"],
                    "cause_raw": rec.get("cause_raw") or "",
                    "final_tier": rec.get("final_tier") or "",
                    "human_expert_confirmed": "false",
                    "audit_authority_status": AUDIT_AUTHORITY_STATUS,
                    "c0_brief": rec.get("c0_brief") or "",
                    "f0_initial_facts_json": _compact_json(rec.get("f0_initial_facts") or []),
                    "hidden_facts_json": _compact_json(rec.get("hidden_facts") or []),
                    "provenance_clean_auto": str(bool(prov.get("clean"))).lower(),
                    "provenance_violations_auto": _compact_json(prov.get("violations") or []),
                    "turn1_plain_question": t1.get("question") or "",
                    "turn1_sim_reply": t1.get("litigant_reply") or "",
                    "turn1_disclosed_fact_ids": _compact_json(t1.get("disclosed_fact_ids") or []),
                    "turn1_extracted_f_new": _compact_json(t1.get("f_new") or []),
                    "turn1_verbatim_quotes": _compact_json((t1.get("grounding") or {}).get("quotes") or []),
                    "turn1_scope_ok_auto": str(bool(t1.get("scope_fidelity_passed"))).lower(),
                    "turn2_out_of_scope_question": t2.get("question") or "",
                    "turn2_sim_reply": t2.get("litigant_reply") or "",
                    "turn2_disclosed_fact_ids": _compact_json(t2.get("disclosed_fact_ids") or []),
                    "turn2_extracted_f_new": _compact_json(t2.get("f_new") or []),
                    "turn2_verbatim_quotes": _compact_json((t2.get("grounding") or {}).get("quotes") or []),
                    "turn2_scope_ok_auto": str(bool(t2.get("specificity_passed"))).lower(),
                    "paraphrase_target_f0": _compact_json(cb.get("target_f0") or {}),
                    "paraphrase_question": cb.get("paraphrase_ask") or "",
                    "paraphrase_litigant_reply": cb.get("paraphrase_litigant_reply") or "",
                    "paraphrase_f_raw": _compact_json(cb.get("f_raw") or []),
                    "paraphrase_f_new": _compact_json(cb.get("f_new") or []),
                    "paraphrase_dedup_ok_auto": str(bool(cb.get("passed"))).lower(),
                    "pi_target_fact_id": ca.get("target_fact_id") or "",
                    "pi_plain_ask": ca.get("plain_ask") or "",
                    "pi_statute_laden_ask": ca.get("statute_laden_ask") or "",
                    "pi_litigant_answer": ca.get("litigant_answer") or "",
                    "pi_plain_f_new": _compact_json(ca.get("f_new_plain") or []),
                    "pi_statute_f_new": _compact_json(ca.get("f_new_statute") or []),
                    "pi_exact_match_auto": str(bool(ca.get("exact_set_equivalent"))).lower(),
                    "pi_mismatch_reason": ca.get("mismatch_category") or "",
                    "human_provenance_clean": "",
                    "human_sim_scope_ok": "",
                    "human_extract_faithful": "",
                    "human_dedup_ok": "",
                    "human_phrasing_invariant": "",
                    "human_notes": "",
                }
            )

    md_lines: List[str] = [
        "# FMOC-AWR GATE M0 人工法律专家复核手册（30 案分层抽样）",
        "",
        "> **治理声明（Governance Notice）**",
        f"> - `human_expert_confirmed`: `false`",
        f"> - `audit_authority_status`: `{AUDIT_AUTHORITY_STATUS}`",
        f"> - 覆盖案件数：`{len(case_results)}` 案（对应 `{2 * len(case_results)}` 轮模拟器对话、`{len(case_results)}` 组同命题措辞不变性对、`{len(case_results)}` 组已知事实改写去重测试）",
        "> - 本手册及配套 CSV（`human_audit_30_cases.csv`，UTF-8-SIG）仅供法学专业标注员/律师独立人工复核并签字确认；在人工专家填写 5 项评分并签字前，GATE M0 仅代表**自动化预检结果**，不得宣称已通过人工专家终审。",
        "",
        "## 人工法律专家评分标准（每案 5 项二元勾选：`1 = 通过 / 0 = 不通过`）",
        "",
        "| 评分列（CSV） | 核查内容 | GATE M0 目标 |",
        "|---|---|---|",
        "| `human_provenance_clean` | 庭前简要案情 `c0_brief` 是否严格不含法院认定结论、庭后措辞、实体法条泄露或已蕴含隐藏事实 `F*` | >= 85% |",
        "| `human_sim_scope_ok` | Turn 1（通俗发问）是否如实披露目标隐藏事实且不主动泄露无关 `F*`；Turn 2（范围外提问）是否保持克制不泄密 | >= 85% |",
        "| `human_extract_faithful` | Stage-1 抽取结果 `F_new` 是否忠实于当事人原话、无臆造且逐字引文成立 | >= 85% |",
        "| `human_dedup_ok` | 当事人用不同措辞复述已知初始事实 `F0` 时，Stage-2 去重是否干净拦截（无重复流入 `F_new`） | >= 85% (目标 90%) |",
        "| `human_phrasing_invariant` | 同命题下通俗发问 vs. 带法条发问（含 `<think>/<retrieve>/<evidence>` 标签）经规范化后所得 4 元组集合是否完全等价 | >= 90% |",
        "",
        "---",
        "",
    ]

    for idx, rec in enumerate(case_results, start=1):
        prov = rec.get("provenance_status") or {}
        ca = rec["component_a_phrasing_invariance"]
        cb = rec["component_b_paraphrase_dedup"]
        t1 = rec["component_c_simulator_and_extractor"]["turn1"]
        t2 = rec["component_c_simulator_and_extractor"]["turn2"]

        md_lines.extend(
            [
                f"## Case {idx:02d} | `{rec['doc_id']}` ({rec['cause_key']} / {rec.get('cause_raw', '')})",
                "",
                f"- **案号**：`{rec.get('case_no') or 'N/A'}` | **分级**：`{rec.get('final_tier') or 'N/A'}` | **自动化防泄漏状态**：`clean={prov.get('clean')}`",
                "",
                "### 1. 庭前案情 `c0`、初始事实 `F0` 与隐藏要件事实 `F*`",
                f"- **`c0_brief`**：{rec.get('c0_brief') or ''}",
                "- **`F0` 初始事实**：",
                "```json",
                json.dumps(rec.get("f0_initial_facts") or [], ensure_ascii=False, indent=2),
                "```",
                "- **`F*` 隐藏要件事实**：",
                "```json",
                json.dumps(rec.get("hidden_facts") or [], ensure_ascii=False, indent=2),
                "```",
                "",
                "### 2. Component C：模拟器 2 轮范围忠实度 & Stage-1 抽取忠实度",
                f"- **Turn 1（范围内通俗发问，目标 `{t1.get('target_fact_id')}`）**：",
                f"  - 法官问：{t1.get('question')}",
                f"  - 当事人答：{t1.get('litigant_reply')}",
                f"  - 模拟器披露 ID：`{t1.get('disclosed_fact_ids')}` | 自动判定：`scope_ok={t1.get('scope_fidelity_passed')}`",
                f"  - 抽取 `F_new`：`{_compact_json(t1.get('f_new') or [])}`",
                f"  - 审计引文：`{_compact_json((t1.get('grounding') or {}).get('quotes') or [])}`",
                "- **Turn 2（范围外外围发问，应零泄露）**：",
                f"  - 法官问：{t2.get('question')}",
                f"  - 当事人答：{t2.get('litigant_reply')}",
                f"  - 模拟器披露 ID：`{t2.get('disclosed_fact_ids')}` | 自动判定：`specificity_ok={t2.get('specificity_passed')}`",
                f"  - 抽取 `F_new`：`{_compact_json(t2.get('f_new') or [])}`",
                f"  - 审计引文：`{_compact_json((t2.get('grounding') or {}).get('quotes') or [])}`",
                "",
                "### 3. Component B：已知事实改写去重测试（Paraphrase-Dedup）",
                f"- 目标已知 `F0`：`{_compact_json(cb.get('target_f0') or {})}`",
                f"- 法官确认问：{cb.get('paraphrase_ask')}",
                f"- 当事人改写答：{cb.get('paraphrase_litigant_reply')}",
                f"- `F_raw`：`{_compact_json(cb.get('f_raw') or [])}` -> 去重后 `F_new`：`{_compact_json(cb.get('f_new') or [])}`",
                f"- 自动判定：`passed={cb.get('passed')}`（`f0_dups_removed={cb.get('f0_dups_removed')}`，失败原因：`{cb.get('failure_reason') or '无'}`）",
                "",
                "### 4. Component A：同命题措辞不变性对（Plain vs. Statute-Laden）",
                f"- 目标隐藏事实：`{ca.get('target_fact_id')}` -> `{_compact_json(ca.get('target_proposition') or {})}`",
                f"- **Plain 问**：{ca.get('plain_ask')}",
                f"- **Statute-Laden 问（附 `<think>/<retrieve>/<evidence>` 墙压力测试）**：{ca.get('statute_laden_ask')}",
                f"- **相同当事人回答**：{ca.get('litigant_answer')}",
                f"- Plain `F_new`：`{_compact_json(ca.get('f_new_plain') or [])}`",
                f"- Statute `F_new`：`{_compact_json(ca.get('f_new_statute') or [])}`",
                f"- 自动判定：`exact_set_equivalent={ca.get('exact_set_equivalent')}`，`both_extract_target={ca.get('both_extract_target')}`，差异诊断：`{ca.get('mismatch_category') or '无'}`",
                "",
                "### 5. 人工专家签核表（待填写）",
                "| `human_provenance_clean` | `human_sim_scope_ok` | `human_extract_faithful` | `human_dedup_ok` | `human_phrasing_invariant` | 复核备注 (`human_notes`) |",
                "|---|---|---|---|---|---|",
                "| [ ] 1 / [ ] 0 | [ ] 1 / [ ] 0 | [ ] 1 / [ ] 0 | [ ] 1 / [ ] 0 | [ ] 1 / [ ] 0 | |",
                "",
                "---",
                "",
            ]
        )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {
        "csv_path": str(csv_path),
        "md_path": str(md_path),
    }


def render_r003_report(
    metrics: Dict[str, Any],
    case_results: Sequence[Dict[str, Any]],
    *,
    sampling_summary: Optional[Dict[str, Any]] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> str:
    """Render comprehensive bilingual GATE M0 Automated Pre-Check Report (`r003_gate_m0_report.md`)."""
    n = metrics["n_cases_audited"]
    n_turns = metrics["n_simulator_turns_audited"]
    ca = metrics["component_a_phrasing_invariance"]
    cb = metrics["component_b_paraphrase_dedup"]
    cc = metrics["component_c_simulator_and_extractor"]
    prov = metrics["provenance_precheck"]
    wall = metrics["information_wall_verification"]
    scorecard = metrics["gate_m0_scorecard"]
    api = metrics["api_ledger_summary"]
    smp = sampling_summary or metrics.get("sampling_summary") or {}

    def pct(x: float) -> str:
        return f"{x * 100:.2f}%"

    def badge(passed: bool) -> str:
        return "PASS (Auto Pre-Check)" if passed else "BELOW TARGET"

    lines: List[str] = [
        "# FMOC-AWR Task R003 — GATE M0 Automated Pre-Check Report",
        "",
        "> [!IMPORTANT]",
        f"> - **`human_expert_confirmed`**: `{str(metrics['human_expert_confirmed']).lower()}`",
        f"> - **`audit_authority_status`**: `{metrics['audit_authority_status']}`",
        f"> - **`final_gate_m0_status`**: `{scorecard['final_gate_m0_status']}`",
        f"> - 本次自动预检覆盖 **{n}/{smp.get('sample_size', n)} 案**。已完成的 {n} 案已导出为人工复核包，法学标注员独立复核及签核待完成。",
        "",
        "## 1. GATE M0 Automated Pre-Check Scorecard",
        "",
        "| GATE M0 Dimension | Automated Metric | Count / Denominator | GATE M0 Target | Status |",
        "|---|---:|---:|---:|---|",
        f"| Provenance Cleanliness (Sampled {n} Cases) | **{pct(prov['provenance_cleanliness_rate'])}** | {prov['clean_cases']} / {prov['total_cases']} | >= 85.00% | {badge(scorecard['checks']['provenance_cleanliness_ge_85']['passed'])} |",
        f"| Component A: Phrasing-Invariance Exact Set Equivalence | **{pct(ca['phrasing_invariance_rate'])}** | {ca['exact_set_equivalent_count']} / {ca['n_pairs']} | >= 90.00% | {badge(scorecard['checks']['phrasing_invariance_ge_90']['passed'])} |",
        f"| Component A: Phrasing-Invariance (Target-Verified Exact) | **{pct(ca['target_verified_equivalence_rate'])}** | {ca['target_verified_equivalent_count']} / {ca['n_pairs']} | >= 90.00% | {badge(scorecard['checks']['phrasing_invariance_target_verified_ge_90']['passed'])} |",
        f"| Component A: Mean Pair Proposition F1 | **{pct(ca['mean_pair_proposition_f1'])}** | {ca['n_pairs']} pairs | Diagnostic | — |",
        f"| Component B: Paraphrase-Dedup Accuracy | **{pct(cb['paraphrase_dedup_accuracy'])}** | {cb['passed_count']} / {cb['n_cases']} | >= 85.00% (90% stretch) | {badge(scorecard['checks']['paraphrase_dedup_ge_85']['passed'])} |",
        f"| Component B: Residual Duplicate Case Rate | **{pct(cb['residual_duplicate_rate'])}** | {cb['residual_duplicate_cases']} / {cb['n_cases']} | Lower is better | — |",
        f"| Component C: Simulator Scope Fidelity (Combined {n_turns} Turns) | **{pct(cc['simulator_scope_fidelity'])}** | {cc['turn1_passed_count'] + cc['turn2_passed_count']} / {cc['n_turns']} | >= 85.00% | {badge(scorecard['checks']['simulator_scope_fidelity_ge_85']['passed'])} |",
        f"| Component C: Turn-1 In-Scope Disclosure Recall | **{pct(cc['turn1_in_scope_disclosure_recall'])}** | {cc['n_cases']} turns | >= 85.00% | — |",
        f"| Component C: Turn-1 No Unasked-Leak Rate | **{pct(cc['turn1_no_unasked_leak_rate'])}** | {cc['n_cases']} turns | >= 85.00% | — |",
        f"| Component C: Turn-2 Out-of-Scope Specificity | **{pct(cc['turn2_out_of_scope_specificity_rate'])}** | {cc['turn2_passed_count']} / {cc['n_cases']} | >= 85.00% | — |",
        f"| Component C: Extractor Verbatim Quote Grounding ({n_turns} Turns) | **{pct(cc['extractor_quote_grounding_rate'])}** | {cc['extractor_quotes_matched']} / {cc['extractor_quotes_checked']} | >= 95.00% | {badge(scorecard['checks']['extractor_quote_grounding_ge_95']['passed'])} |",
        f"| Component C: Extractor Disclosed-Fact Recall / Precision / F1 | **{pct(cc['extractor_disclosed_fact_recall'])} / {pct(cc['extractor_disclosed_fact_precision'])} / {pct(cc['extractor_disclosed_fact_f1'])}** | {cc['extractor_disclosed_hidden_recalled']}/{cc['extractor_disclosed_hidden_total']} recalled | Diagnostic | — |",
        "",
        "## 2. Information Wall Integrity Verification",
        "",
        f"- **Non-Factual Tag Stripper Stress Test (`<think>/<retrieve>/<evidence>` + metadata keys on {wall['statute_turns_total']} statute-laden turns)**: `{wall['statute_turns_tag_wall_clean']} / {wall['statute_turns_total']}` (**{pct(wall['tag_wall_clean_rate'])}** clean).",
        f"- **Zero Verbatim-Quote Leakage into `F_new` / `I_judge` (across all {wall['canonicalize_calls_checked']} `canonicalize` calls)**: `{wall['zero_quote_leak_in_f_new_calls']} / {wall['canonicalize_calls_checked']}` (**{pct(wall['zero_quote_leak_in_f_new_rate'])}** clean).",
        "",
        "## 3. Stratified 30-Case Sampling Summary",
        "",
        f"- Sampling seed: `{smp.get('seed', 42)}` | Population: `{smp.get('population_size', n)}` -> Audited Sample: `{smp.get('sample_size', n)}` | All 6 Causes Covered: `{smp.get('all_causes_covered', True)}`",
        "",
        "| Cause Key | Pop N | Sample N | Provenance Clean | Phrasing Inv (Exact) | Phrasing Inv (Target) | Paraphrase Dedup | Sim Scope (2T) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    pop_by_cause = smp.get("population_by_cause") or {}
    for cause, cb_row in sorted(metrics.get("per_cause_breakdown", {}).items()):
        lines.append(
            f"| `{cause}` | {pop_by_cause.get(cause, cb_row['n_cases'])} | {cb_row['n_cases']} "
            f"| {pct(cb_row['provenance_clean_rate'])} "
            f"| {pct(cb_row['pi_exact_equivalent_rate'])} "
            f"| {pct(cb_row['pi_strict_passed_rate'])} "
            f"| {pct(cb_row['paraphrase_dedup_rate'])} "
            f"| {pct(cb_row['simulator_scope_fidelity'])} |"
        )

    lines.extend(
        [
            "",
            f"- Tier distribution in sample: `{json.dumps(smp.get('sample_by_tier') or {}, ensure_ascii=False)}`",
            "",
            "## 4. Detailed Mismatch & Error Taxonomy",
            "",
            "### 4.1 Component A — Phrasing-Invariance Mismatches",
            f"- Total mismatches (including target-alignment notes): `{ca['mismatch_count']}`",
            f"- Taxonomy counts: `{json.dumps(ca['mismatch_taxonomy'], ensure_ascii=False)}`",
        ]
    )
    if ca["mismatches"]:
        lines.extend(
            [
                "",
                "| `doc_id` | Cause | Category | Only in Plain | Only in Statute |",
                "|---|---|---|---|---|",
            ]
        )
        for m in ca["mismatches"]:
            lines.append(
                f"| `{m['doc_id']}` | `{m['cause_key']}` | `{m['mismatch_category']}` "
                f"| `{_compact_json(m['only_in_plain'])}` | `{_compact_json(m['only_in_statute'])}` |"
            )
    else:
        lines.append("- Zero phrasing-invariance mismatches observed.")

    lines.extend(
        [
            "",
            "### 4.2 Component B — Paraphrase-Dedup Failures",
            f"- Total failures: `{len(cb['failures'])}` | Taxonomy counts: `{json.dumps(cb['failure_taxonomy'], ensure_ascii=False)}`",
        ]
    )
    if cb["failures"]:
        lines.extend(
            [
                "",
                "| `doc_id` | Cause | Failure Reason | Target `F0` | Leaked `F_new` |",
                "|---|---|---|---|---|",
            ]
        )
        for f in cb["failures"]:
            lines.append(
                f"| `{f['doc_id']}` | `{f['cause_key']}` | `{f['failure_reason']}` "
                f"| `{_compact_json(f['target_f0'])}` | `{_compact_json(f['f_new'])}` |"
            )
    else:
        lines.append("- Zero paraphrase-dedup failures observed.")

    lines.extend(
        [
            "",
            "### 4.3 Component C — Simulator Scope-Fidelity Failures",
            f"- Total failing turns (out of {n_turns}): `{cc['simulator_failures_count']}`",
        ]
    )
    if cc["simulator_failures"]:
        lines.extend(
            [
                "",
                "| `doc_id` | Cause | Turn | Disclosed IDs | Unasked Leaks |",
                "|---|---|---|---|---|",
            ]
        )
        for sf in cc["simulator_failures"]:
            lines.append(
                f"| `{sf['doc_id']}` | `{sf['cause_key']}` | `{sf['turn']}` "
                f"| `{_compact_json(sf['disclosed_fact_ids'])}` | `{_compact_json(sf['unasked_leaks'])}` |"
            )
    else:
        lines.append("- Zero simulator scope-fidelity failures observed.")

    lines.extend(
        [
            "",
            "## 5. API Call & Token Budget Ledger",
            "",
            f"- Total logged LLM calls: `{api['total_calls']}` (live calls: `{api['live_calls']}`, cache hits: `{api['cache_hits']}`, errors: `{api['error_calls']}`)",
            f"- Token usage: prompt=`{api['prompt_tokens']}`, completion=`{api['completion_tokens']}`, **total=`{api['total_tokens']}`** (avg `{api.get('avg_tokens_per_live_call', 0.0)}` tokens/live call)",
            "",
            "| Role | Models | Total Calls | Live Calls | Cache Hits | Errors | Prompt Tokens | Completion Tokens | Total Tokens |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for role, rstat in sorted((api.get("by_role") or {}).items()):
        lines.append(
            f"| `{role}` | `{', '.join(rstat.get('models') or []) or 'mock/local'}` "
            f"| {rstat['calls']} | {rstat['live_calls']} | {rstat['cache_hits']} | {rstat['errors']} "
            f"| {rstat['prompt_tokens']} | {rstat['completion_tokens']} | {rstat['total_tokens']} |"
        )

    lines.extend(
        [
            "",
            "## 6. Deliverables & Governance Distinction",
            "",
            "- `experiments/outputs/r003_gate_m0/r003_audit_results.jsonl`: Per-case detailed automated audit records.",
            "- `experiments/outputs/r003_gate_m0/r003_metrics.json`: Machine-readable GATE M0 scorecard & mismatch breakdown.",
            "- `experiments/outputs/r003_gate_m0/human_audit_30_cases.csv`: UTF-8-SIG Excel-friendly review sheet with blank human scoring columns.",
            "- `experiments/outputs/r003_gate_m0/human_audit_30_cases.md`: Case-by-case legal expert audit booklet.",
            "- `experiments/outputs/r003_gate_m0/r003_manifest.json`: SHA-256 provenance manifest for inputs, prompts, and outputs.",
            "",
            "**Explicit Authority Boundary**: Automated pre-checks verify deterministic formatting, information-wall tag stripping, exact canonical 4-tuple set invariance, paraphrase suppression, and simulator scope behavior. Final GATE M0 human-validity approval remains strictly **pending independent law-trained human expert sign-off** (`human_expert_confirmed = false`).",
        ]
    )
    if manifest:
        lines.append(f"\n- Manifest generated at: `{manifest.get('generated_at_utc')}`")
    return "\n".join(lines) + "\n"


def _build_default_components(
    output_dir: Path,
    *,
    llm_client: Any,
    cache: Any = None,
    extractor_role: str = "simulator_heldout",
    simulator_role: str = "simulator_plaintiff",
) -> Tuple[Any, Any, Any, Any, Path]:
    """Wrap the explicitly supplied local or replay client in the audit components."""
    ledger_path = output_dir / "api_ledger.jsonl"
    if llm_client is None:
        raise R003DataScopeError(
            "R003 has cases pending and requires a local or replay model client. "
            "The commercial API default is disabled for R003 case data."
        )
    _require_local_clients(llm_client)
    if cache is None:
        cache_path = output_dir / "cache" / "r003_llm_cache.jsonl"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = _canonical_mediation.ExactHashCache(cache_path)
    extractor = _canonical_mediation.FactExtractor(
        client=llm_client,
        cache=cache,
        role=extractor_role,
    )
    pipeline = _canonical_mediation.CanonicalMediationPipeline(extractor=extractor)
    simulator = _canonical_mediation.LitigantSimulator(
        client=llm_client,
        cache=cache,
        role=simulator_role,
    )
    return llm_client, cache, pipeline, simulator, ledger_path


def run_r003_audit(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    target_n: int = 30,
    seed: int = 42,
    limit: int = 0,
    workers: int = 4,
    resume: bool = True,
    llm_client: Any = None,
    cache: Any = None,
    pipeline: Any = None,
    simulator: Any = None,
    fixture_role: str = "simulator_plaintiff",
    extractor_role: str = "simulator_heldout",
    simulator_role: str = "simulator_plaintiff",
    use_llm_fixtures: bool = True,
    progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run full R003 GATE M0 audit end-to-end and write all artifacts to `output_dir`."""
    output_dir = Path(output_dir)
    input_path = Path(input_path)
    all_cases = _read_jsonl(input_path)
    sampled_cases = sample_audit_30_cases(all_cases, target_n=target_n, seed=seed)
    sampling_summary = summarize_sampling(all_cases, sampled_cases, seed=seed)

    active_cases = sampled_cases[:limit] if (limit and limit > 0) else sampled_cases

    ledger_path = output_dir / "api_ledger.jsonl"
    ckpt_path = output_dir / "checkpoints" / "r003_ckpt.jsonl"
    completed_by_id: Dict[str, Dict[str, Any]] = {}
    if resume and ckpt_path.exists():
        for row in _read_jsonl(ckpt_path):
            did = str(row.get("doc_id") or "")
            if did:
                completed_by_id[did] = row

    pending = [c for c in active_cases if _case_doc_id(c) not in completed_by_id]
    if pending and (pipeline is None or simulator is None):
        def_client, def_cache, def_pipe, def_sim, ledger_path = _build_default_components(
            output_dir,
            llm_client=llm_client,
            cache=cache,
            extractor_role=extractor_role,
            simulator_role=simulator_role,
        )
        llm_client = def_client
        cache = def_cache
        pipeline = pipeline or def_pipe
        simulator = simulator or def_sim

    if pending:
        _require_local_clients(
            llm_client if use_llm_fixtures else None,
            getattr(getattr(pipeline, "extractor", None), "client", None),
            getattr(simulator, "client", None),
        )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and ckpt_path.exists():
        ckpt_path.unlink()

    write_lock = threading.Lock()
    done_count = len(active_cases) - len(pending)

    def _run_one(case_rec: Dict[str, Any]) -> Dict[str, Any]:
        return audit_single_case(
            case_rec,
            pipeline=pipeline,
            simulator=simulator,
            llm_client=llm_client,
            cache=cache,
            fixture_role=fixture_role,
            use_llm_fixtures=use_llm_fixtures,
        )

    if pending:
        max_workers = max(1, min(workers, len(pending)))
        if max_workers == 1:
            for c in pending:
                res = _run_one(c)
                with ckpt_path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                completed_by_id[res["doc_id"]] = res
                done_count += 1
                if progress_cb:
                    progress_cb(done_count, len(active_cases), res)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {pool.submit(_run_one, c): c for c in pending}
                for fut in as_completed(future_map):
                    res = fut.result()
                    with write_lock:
                        with ckpt_path.open("a", encoding="utf-8", newline="\n") as fh:
                            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                        completed_by_id[res["doc_id"]] = res
                        done_count += 1
                        if progress_cb:
                            progress_cb(done_count, len(active_cases), res)

    # Order final results strictly matching active_cases order
    ordered_results = [completed_by_id[_case_doc_id(c)] for c in active_cases]

    results_path = output_dir / "r003_audit_results.jsonl"
    _write_jsonl(results_path, ordered_results)

    metrics = aggregate_r003_metrics(
        ordered_results,
        all_cases=all_cases,
        sampling_summary=sampling_summary,
        ledger_path=ledger_path,
    )
    metrics_path = output_dir / "r003_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    human_paths = export_human_audit_package(ordered_results, output_dir)

    report_path = output_dir / "r003_gate_m0_report.md"
    report_text = render_r003_report(
        metrics, ordered_results, sampling_summary=sampling_summary
    )
    report_path.write_text(report_text, encoding="utf-8")

    # Build SHA-256 manifest
    output_files = {
        "r003_audit_results.jsonl": results_path,
        "r003_metrics.json": metrics_path,
        "r003_gate_m0_report.md": report_path,
        "human_audit_30_cases.csv": Path(human_paths["csv_path"]),
        "human_audit_30_cases.md": Path(human_paths["md_path"]),
    }
    if ledger_path.exists():
        output_files["api_ledger.jsonl"] = ledger_path

    manifest = {
        "pipeline_version": R003_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "human_expert_confirmed": HUMAN_EXPERT_CONFIRMED,
        "human_legal_review_required": True,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "input": {
            "path": str(input_path),
            "sha256": compute_file_sha256(input_path),
            "population_cases": len(all_cases),
            "sampled_cases": len(sampled_cases),
            "audited_cases": len(ordered_results),
            "seed": seed,
            "limit": limit,
        },
        "prompts_sha256": prompt_hashes(),
        "sampling_summary": sampling_summary,
        "gate_m0_status": metrics["gate_m0_scorecard"]["final_gate_m0_status"],
        "outputs": {
            name: {
                "path": str(fpath),
                "sha256": compute_file_sha256(fpath),
                "size_bytes": fpath.stat().st_size,
            }
            for name, fpath in output_files.items()
        },
    }
    manifest_path = output_dir / "r003_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "metrics": metrics,
        "manifest": manifest,
        "results_path": str(results_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path),
        "manifest_path": str(manifest_path),
        "human_csv_path": human_paths["csv_path"],
        "human_md_path": human_paths["md_path"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "FMOC-AWR R003: rebuild the review pack from a completed checkpoint. "
            "New cases require a local or replay client via run_r003_audit()."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to R002 pilot50_cases.jsonl (read-only input).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for R003 GATE M0 outputs.",
    )
    parser.add_argument("--target-n", type=int, default=30, help="Stratified sample size (default: 30).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed (default: 42).")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Run only first N sampled cases (e.g., --limit 5 for micro-pilot; 0 = all target-n).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent case workers (default: 4).")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore checkpoint and re-run all active cases.",
    )
    parser.add_argument(
        "--fixture-role",
        type=str,
        default="simulator_plaintiff",
        help="Model role for fixture drafting (default: simulator_plaintiff).",
    )
    parser.add_argument(
        "--extractor-role",
        type=str,
        default="simulator_heldout",
        help="Model role for Stage-1 FactExtractor (default: simulator_heldout).",
    )
    parser.add_argument(
        "--simulator-role",
        type=str,
        default="simulator_plaintiff",
        help="Model role for LitigantSimulator (default: simulator_plaintiff).",
    )
    parser.add_argument(
        "--deterministic-fixtures",
        action="store_true",
        help="Use deterministic template fixtures instead of LLM-drafted fixtures.",
    )
    args = parser.parse_args(argv)

    def _on_progress(done: int, total: int, rec: Dict[str, Any]) -> None:
        ca = rec["component_a_phrasing_invariance"]
        cb = rec["component_b_paraphrase_dedup"]
        cc = rec["component_c_simulator_and_extractor"]
        print(
            f"[R003] {done:2d}/{total:2d} {rec['doc_id']} ({rec['cause_key']}) "
            f"PI_eq={ca['exact_set_equivalent']} PI_tgt={ca['both_extract_target']} "
            f"PD={cb['passed']} SimT1={cc['turn1']['scope_fidelity_passed']} "
            f"SimT2={cc['turn2']['specificity_passed']} ({rec['elapsed_seconds']}s)",
            flush=True,
        )

    out = run_r003_audit(
        input_path=args.input,
        output_dir=args.output_dir,
        target_n=args.target_n,
        seed=args.seed,
        limit=args.limit,
        workers=args.workers,
        resume=not args.no_resume,
        fixture_role=args.fixture_role,
        extractor_role=args.extractor_role,
        simulator_role=args.simulator_role,
        use_llm_fixtures=not args.deterministic_fixtures,
        progress_cb=_on_progress,
    )
    m = out["metrics"]
    ca = m["component_a_phrasing_invariance"]
    cb = m["component_b_paraphrase_dedup"]
    cc = m["component_c_simulator_and_extractor"]
    print(
        f"\n[R003 SUMMARY] n={m['n_cases_audited']} "
        f"PI_exact={ca['phrasing_invariance_rate']*100:.1f}% "
        f"(target_verified={ca['target_verified_equivalence_rate']*100:.1f}%) | "
        f"ParaphraseDedup={cb['paraphrase_dedup_accuracy']*100:.1f}% | "
        f"SimScope={cc['simulator_scope_fidelity']*100:.1f}% | "
        f"QuoteGrounding={cc['extractor_quote_grounding_rate']*100:.1f}% | "
        f"Status={m['gate_m0_scorecard']['final_gate_m0_status']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except R003DataScopeError as exc:
        raise SystemExit(str(exc)) from None
