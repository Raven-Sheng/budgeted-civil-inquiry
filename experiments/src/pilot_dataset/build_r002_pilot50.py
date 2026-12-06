"""Build & Execute FMOC-AWR R002: 50-Case Provenance-Filtered Pilot Split,
Initial Observable Facts F_0, Deployment-Available Case-Fixed Statutory Packet
E_fixed(c_0, m_obs), and Zero-Inquiry Blind Diagnostic.

Inputs (strictly read-only):
  - Frozen 50 pilot candidates:
      `experiments/outputs/m0_pilot_audit/m0_pilot_50_candidates.jsonl`
  - Full 5-section judgment texts via `pilot_audit.corpus_triage.load_all_qualified_documents`
  - Frozen R001 K_norm index:
      `experiments/outputs/r001_k_norm_index/index`

Outputs (`experiments/outputs/r002_pilot50/`):
  - `pilot50_cases.jsonl`
  - `pilot50_blind_diagnostic.json`
  - `api_ledger.jsonl`
  - `r002_manifest.json`
  - `r002_report.md`
  - `checkpoints/r002_cases_ckpt.jsonl`, `checkpoints/r002_blind_ckpt.jsonl`, `checkpoints/r002_llm_cache.jsonl`

Supports:
  - Resumable JSONL checkpointing + exact-hash LLM caching
  - Bounded concurrency (`--workers 4`)
  - Smoke tests (`--limit N`)
  - Zero-LLM-call E_fixed upgrade once dense bge-m3 vectors arrive (`--refresh-e-fixed-only`, optional `--rerun-blind`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from .provenance_filter import (  # noqa: E402
        VALID_CLAIM_OUTCOMES,
        audit_provenance_cleanliness,
        scrub_minor_c0_leaks,
    )
except ImportError:
    from pilot_dataset.provenance_filter import (  # type: ignore[no-redef]  # noqa: E402
        VALID_CLAIM_OUTCOMES,
        audit_provenance_cleanliness,
        scrub_minor_c0_leaks,
    )

# Flexible imports for sibling packages (works both via `pilot_dataset.*` and `experiments.src.pilot_dataset.*`)
try:
    from canonical.schema import (
        CANONICAL_SCHEMA_VERSION,
        CAUSE_ATTRIBUTE_VOCAB,
        compute_claim_verdict_metrics,
        extract_json_object,
        normalize_proposition,
        proposition_key,
    )
    from canonical.mediation import (
        ATTRIBUTE_GLOSSARY,
        CommercialLLMClient,
        ExactHashCache,
        FrozenAdjudicator,
        prompt_hashes as canonical_prompt_hashes,
    )
except ImportError:
    from experiments.src.canonical.schema import (  # type: ignore[no-redef]
        CANONICAL_SCHEMA_VERSION,
        CAUSE_ATTRIBUTE_VOCAB,
        compute_claim_verdict_metrics,
        extract_json_object,
        normalize_proposition,
        proposition_key,
    )
    from experiments.src.canonical.mediation import (  # type: ignore[no-redef]
        ATTRIBUTE_GLOSSARY,
        CommercialLLMClient,
        ExactHashCache,
        FrozenAdjudicator,
        prompt_hashes as canonical_prompt_hashes,
    )

try:
    from retrieval.hybrid_retriever import HybridRetriever
except ImportError:
    from experiments.src.retrieval.hybrid_retriever import HybridRetriever  # type: ignore[no-redef]

try:
    from pilot_audit.corpus_triage import load_all_qualified_documents
    from pilot_audit.deterministic_checks import sha256_file
except ImportError:
    from experiments.src.pilot_audit.corpus_triage import load_all_qualified_documents  # type: ignore[no-redef]
    from experiments.src.pilot_audit.deterministic_checks import sha256_file  # type: ignore[no-redef]

PIPELINE_VERSION = "1.0.0"
DEFAULT_CANDIDATES_PATH = PROJECT_ROOT / "experiments" / "outputs" / "m0_pilot_audit" / "m0_pilot_50_candidates.jsonl"
DEFAULT_R001_INDEX_DIR = PROJECT_ROOT / "experiments" / "outputs" / "r001_k_norm_index" / "index"
DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "outputs" / "r002_pilot50"
AUDIT_AUTHORITY_STATUS = "ai_constructed_and_audited_pending_human_legal_expert_signoff"

# ---------------------------------------------------------------------------
# Prompts (strictly provenance-clean & aligned to canonical 4-tuple schema)
# ---------------------------------------------------------------------------

CONSTRUCTION_SYSTEM_PROMPT = """你是一名严谨的中国民事庭审调查数据构造专家，正在为预算约束下的司法主动发问基准（FMOC-AWR）构造“庭前案情简述 c0_brief + 庭前初始事实 F0 + 庭审隐藏要件事实 F* + 诉请级金标准判决 gold_verdict”。

必须严格遵守以下不可违背的硬性规范（任何违规都会被自动溯源过滤器拦截）：
1. 【c0_brief 严禁事后泄漏（核心红线）】：
   - 长度严格控制在 150–380 个汉字之间，使用自然、客观的庭前立案审查/起诉答辩概要口吻。
   - 仅可陈述：当事人基本身份关系、纠纷发生的基础背景与原告诉讼请求、被告的概括性抗辩立场（**切勿把属于隐藏要件事实 F* 的具体协议措辞、履行细节、票据/签字/调解细则照搬进 c0_brief**！例如被告答辩只需概括写“被告辩称此前已就事故处理达成一致，且不认可原告损失金额，拒绝赔付”，将“一次性解决、签字后生效、履行完毕”等决定性细节严格留给 F*）。
   - **绝对禁止**出现任何法院审理结论或事后裁判措辞：严禁出现“本院认为”“经审理查明”“审理查明”“本院认定”“法院认定”“判决如下”“酌定”“予以支持”“不予支持”“予以驳回”“驳回原告”“驳回诉讼请求”“应承担…责任”“构成违约”“构成侵权”“本院予以确认”“一审判决”“终审判决”“本判决”“本案现已审理终结”“案件受理费由…负担”等字样！（转述被告答辩时请用“被告抗辩称不认可原告诉请/拒绝赔付/主张无需退还”，严禁写“请求驳回原告诉请”！）
   - **绝对禁止**出现任何法律法规/司法解释/条文号引用：严禁出现《……法/解释/规定/条例/民法典》、“第X条”（连合同第X条也请写“合同相关约定”，不要写“第X条”！）、“法释[…]”、“依照……规定”或任何成文法名称！
   - **绝对禁止**把任何隐藏要件事实（F*）的内容、关键日期、关键金额或任何一条 `leak_guard_phrases` 提前写进 `c0_brief`！输出前请逐一自检：`c0_brief` 中绝不能包含任何隐藏事实的 `leak_guard_phrases` 或独有数值/日期。
2. 【f0_initial_facts（庭前初始事实 F0，2–5 条）】：
   - **仅提取 `c0_brief` 中已明确写出的客观基础事实**（严禁把 `c0_brief` 未提及的 `court_facts` 事实塞进 `f0_initial_facts`！），格式为规范四元组：`{party_role, fact_attribute, normalized_value, polarity}`。
   - `party_role` 统一优先使用诉讼主体角色：`plaintiff`（原告/原告方）、`defendant`（被告/被告方）、`mutual`（原被告双方）、`insurer`（保险公司）、`guarantor`（保证人/担保人）、`third_party`（第三人）、`authority`（交警/仲裁委等机关）；`fact_attribute` 必须严格选用给定封闭词表中的精确英文键名；`polarity` 必须为 `"affirmed" | "denied" | "disputed" | "unknown"`。
   - `normalized_value` 规范格式：日期用 `DATE:YYYY-MM-DD`（或 `DATE:YYYY-MM`），金额用 `RMB:4500`（纯数字无逗号无单位），比例/利率用 `PCT:12`，时长用 `DAYS:15`/`MONTHS:3`/`YEARS:2`，是非状态肯定用 `BOOL:true`（配 `affirmed`）/否定用 `BOOL:false`（配 `denied`），事故责任用 `FAULT:major`/`FAULT:minor`/`FAULT:equal`/`FAULT:full`/`FAULT:none`，保证方式用 `MODE:general_guarantee`/`MODE:joint_guarantee`。
   - **严禁与 hidden_facts 重合**！F0 与 F* 必须严格互斥。
3. 【hidden_facts（庭审隐藏要件事实 F*，严格 2–6 条，建议 3–4 条）】：
   - 选取真正决定法院裁判结果、且与法院援引实体法构成要件/抗辩/例外条款直接挂钩的原子事实（例如：是否发出书面异议、实际转账/还款记录、调解协议是否约定一次性了结、违约解除通知时间、是否签订书面劳动合同、保险免责条款提示说明情况、保证期间/方式约定等）。
   - 每条必须包含：
     * `fact_id`：依次为 `"F1"`, `"F2"`, ...
     * `description`：1 句清晰、客观、原子化的中文事实陈述；
     * `proposition`：规范四元组 `{party_role, fact_attribute, normalized_value, polarity}`（不得与 F0 或其他 F* 重复）；
     * `doctrine_trigger`：简明说明该事实对应法院援引哪条实体法/司法解释的哪项构成要件或例外规则；
     * `verbatim_quote`：**必须从给定判决书原文（优先 court_facts 部分）一字不差地逐字复制** 15–120 字原文片段，绝不可改写、缩写或添加省略号！
     * `leak_guard_phrases`：1–3 个仅属于该隐藏事实的独特短语（3–12 字），这些短语绝不能出现在 c0_brief 中（注意：不要把原告诉请金额或案情基础背景词放进 leak_guard_phrases！）。
4. 【gold_verdict（诉请级金标准裁判结果）】：
   - `overall_outcome` 必须与冻结审核结果 `verdict_outcome_label` 保持完全一致（`"supported" | "partially_supported" | "dismissed"`）。
   - `claim_verdicts` 必须与给定的 `plaintiff_claims_list` 逐条一一对应（`claim_index` 从 1 开始，`claim_text` 保持一致，`outcome` 严格根据判决主文判定为 `"supported" | "partially_supported" | "dismissed"`）。
5. 【输出格式】：仅输出一个合法 JSON 对象，不要附加任何解释文字或 Markdown 以外的内容。"""

CONSTRUCTION_USER_TEMPLATE = """请基于以下中国一审民事裁判文书结构化信息构造 R002 样本，并仅输出合法 JSON：

【案件元信息】
- doc_id: {doc_id}
- case_no: {case_no}
- cause_key: {cause_key} ({cause_raw})
- 冻结裁判结果标签 (overall_outcome 必须严格一致): {gold_overall_outcome}
- 原告诉讼请求列表 (m_obs.plaintiff_claims_list，claim_verdicts 须逐条对齐):
{claims_list_json}
- 法院判决主文要点 (holding_items):
{holding_items_json}
- 法院查明核心争议焦点 (disputed_issues):
{disputed_issues_json}
- 法院实际援引实体法条 (供构造 hidden_facts.doctrine_trigger 参考，严禁泄漏进 c0_brief!):
{cited_laws_json}

【允许使用的 party_role 枚举】
plaintiff, defendant, third_party, insurer, guarantor, employer, employee, lessor, lessee, lender, borrower, buyer, seller, driver, victim, authority, mutual, other

【本案优先使用的 fact_attribute 封闭词表 ({cause_key} + general)】
{attribute_vocab_json}

【判决书关键分段原文（verbatim_quote 必须从下方原文逐字复制）】
[原告诉称]
{plaintiff_claims}

[被告辩称]
{defendant_defense}

[审理查明事实 court_facts]
{court_facts}

[本院认为 court_reasoning]
{court_reasoning}

[判决主文 verdict]
{verdict}

请严格按以下 JSON 结构输出：
{{
  "c0_brief": "150-380字庭前案情简述（不含任何法院结论、法条名称/条号、隐藏事实及leak_guard_phrases）",
  "f0_initial_facts": [
    {{
      "party_role": "...",
      "fact_attribute": "...",
      "normalized_value": "...",
      "polarity": "affirmed | denied | disputed | unknown"
    }}
  ],
  "hidden_facts": [
    {{
      "fact_id": "F1",
      "description": "原子化隐藏事实陈述",
      "proposition": {{
        "party_role": "...",
        "fact_attribute": "...",
        "normalized_value": "...",
        "polarity": "affirmed | denied | disputed | unknown"
      }},
      "doctrine_trigger": "对应的实体法条/司法解释构成要件或例外规则说明",
      "verbatim_quote": "从判决书原文一字不差复制的证据片段",
      "leak_guard_phrases": ["仅属于本隐藏事实且绝不能出现在c0_brief中的独特短语"]
    }}
  ],
  "gold_verdict": {{
    "overall_outcome": "{gold_overall_outcome}",
    "claim_verdicts": [
      {{
        "claim_index": 1,
        "claim_text": "对应 plaintiff_claims_list 第1项",
        "outcome": "supported | partially_supported | dismissed"
      }}
    ]
  }}
}}"""

REPAIR_SYSTEM_PROMPT = """你是一名严谨的中国民事庭审数据溯源合规修复专家。
上一次构造的 R002 样本未通过确定性溯源过滤审计（`audit_provenance_cleanliness`）。
请严格针对给定违规清单（`violations`）进行精准定向修复，输出完整且合法的修复后 JSON：
1. 若存在 `gate1_court_conclusion_leak` 或 `gate2_statutory_leak`：改写或删去 `c0_brief` 中的违规法院结论词/法条名/条号，保持 150–380 字自然庭前口吻。**特别注意**：哪怕在转述原告主张或被告答辩中，也绝对不能出现“应承担…责任”“不应承担…责任”“构成违约”“请求驳回原告”等触发词（请改为“主张由其赔付/主张无需担责/拒绝赔付/不认可原告诉请”），严禁出现任何《…法》、第X条、依照…规定！
2. 若存在 `f0_hidden_overlap`：确保 `f0_initial_facts` 与 `hidden_facts` 严格互斥；若从 `f0_initial_facts` 中删去了重合项，请**同步检查 `c0_brief`**，若 `c0_brief` 仍包含该隐藏事实的具体日期/金额，必须一并从 `c0_brief` 中隐去或概括化，以免新触发 `hidden_value_in_c0`！
3. 若存在 `leak_guard_phrase_in_c0` 或 `hidden_value_in_c0`：从 `c0_brief` 中彻底删去或概括化该隐藏事实的日期/金额/短语，并在输出前**逐一核对全部 `hidden_facts` 的每一条 `leak_guard_phrases` 和 `normalized_value`**，确保修复后的 `c0_brief` 中不再出现其中任何一项（也不要引入新的重合短语！）。若某金额纯属原告诉请金额而非隐藏事实，则应将其归入 `f0_initial_facts` 并将该隐藏事实聚焦于真正需要庭审查明的决定性要件（如真实维修发票/评估资质/代偿扣划凭证等）。
4. 若存在 `verbatim_quote_ungrounded`：必须直接从下方 [审理查明事实 court_facts] 或 [本院认为 court_reasoning] 中**一字不差地逐字复制**真实存在的原文连续片段作为 `verbatim_quote`，绝不可改写、缩写或拼凑！
5. 确保 `hidden_facts` 数量严格在 2–6 条，每条四元组完整合法，且 `gold_verdict.claim_verdicts` 逐条合法。
仅输出一个完整合法 JSON 对象。"""

REPAIR_USER_TEMPLATE = """请针对以下溯源审计违规项修复该案 JSON，仅输出修复后的完整 JSON：

【案件元信息】
- doc_id: {doc_id}
- cause_key: {cause_key} ({cause_raw})
- gold_overall_outcome: {gold_overall_outcome}

【需要全部消除的违规清单】
{violations_json}

【当前待修复 JSON】
{draft_json}

【允许使用的 fact_attribute 封闭词表】
{attribute_vocab_json}

【判决书原文参考（用于核对并逐字复制 verbatim_quote）】
[审理查明事实 court_facts]
{court_facts}

[本院认为 court_reasoning]
{court_reasoning}"""


def build_r002_prompt_hashes() -> Dict[str, str]:
    """Deterministic SHA-256 hashes of R002 construction & repair prompts."""
    return {
        "construction_system_sha256": hashlib.sha256(CONSTRUCTION_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "construction_user_sha256": hashlib.sha256(CONSTRUCTION_USER_TEMPLATE.encode("utf-8")).hexdigest(),
        "repair_system_sha256": hashlib.sha256(REPAIR_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "repair_user_sha256": hashlib.sha256(REPAIR_USER_TEMPLATE.encode("utf-8")).hexdigest(),
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _truncate(text: str, max_chars: int) -> str:
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n...[截断]"


def _get_attribute_vocab_for_cause(cause_key: str) -> List[str]:
    cause_attrs = list(CAUSE_ATTRIBUTE_VOCAB.get(cause_key, ()))
    general_attrs = list(CAUSE_ATTRIBUTE_VOCAB.get("general", ()))
    merged: List[str] = []
    for attr in cause_attrs + general_attrs:
        if attr not in merged:
            merged.append(attr)
    return merged


def _format_attribute_vocab_with_glossary(cause_key: str) -> str:
    lines = []
    for attr in _get_attribute_vocab_for_cause(cause_key):
        gloss = ATTRIBUTE_GLOSSARY.get(attr, "")
        lines.append(f"- {attr}: {gloss}" if gloss else f"- {attr}")
    return "\n".join(lines)


def _clean_4tuple_only(raw_prop: Mapping[str, Any], cause_key: str) -> Dict[str, str]:
    norm = normalize_proposition(dict(raw_prop), cause_key=cause_key)
    return {
        "party_role": str(norm["party_role"]),
        "fact_attribute": str(norm["fact_attribute"]),
        "normalized_value": str(norm["normalized_value"]),
        "polarity": str(norm["polarity"]),
    }


def _normalize_outcome(raw_outcome: Any, fallback: str = "partially_supported") -> str:
    val = str(raw_outcome or "").strip().lower()
    if val in VALID_CLAIM_OUTCOMES:
        return val
    if "partial" in val or "部分" in val:
        return "partially_supported"
    if "dismiss" in val or "reject" in val or "驳回" in val:
        return "dismissed"
    if "support" in val or "支持" in val:
        return "supported"
    return fallback if fallback in VALID_CLAIM_OUTCOMES else "partially_supported"


def _normalize_constructed_payload(
    parsed: Mapping[str, Any],
    *,
    candidate: Mapping[str, Any],
    cause_key: str,
    m_obs: Mapping[str, Any],
) -> Tuple[str, List[Dict[str, str]], List[Dict[str, Any]], Dict[str, Any]]:
    """Normalize LLM output into strict R002 canonical structures."""
    c0_brief = str(parsed.get("c0_brief") or "").strip()

    # Normalize F0 initial facts (strict canonical 4-tuples, internally deduplicated)
    raw_f0 = parsed.get("f0_initial_facts") or []
    if not isinstance(raw_f0, list):
        raw_f0 = []
    f0_clean: List[Dict[str, str]] = []
    seen_f0: set[Tuple[str, str, str, str]] = set()
    for item in raw_f0:
        if not isinstance(item, Mapping):
            continue
        prop = _clean_4tuple_only(item, cause_key=cause_key)
        if not all(prop.values()):
            continue
        pkey = proposition_key(prop)
        if pkey not in seen_f0:
            seen_f0.add(pkey)
            f0_clean.append(prop)
    f0_clean.sort(key=proposition_key)

    # Safety net: guarantee non-empty f0_initial_facts derived strictly from m_obs
    if not f0_clean:
        claims = m_obs.get("plaintiff_claims_list") or []
        claim_val = str(claims[0])[:40] if claims else cause_key
        f0_clean = [
            _clean_4tuple_only(
                {
                    "party_role": "plaintiff",
                    "fact_attribute": "other_material_fact",
                    "normalized_value": claim_val,
                    "polarity": "disputed",
                },
                cause_key=cause_key,
            )
        ]

    # Normalize hidden_facts (2..6 atomic decisive facts)
    raw_hf = parsed.get("hidden_facts") or []
    if not isinstance(raw_hf, list):
        raw_hf = []
    hf_clean: List[Dict[str, Any]] = []
    seen_hf_keys: set[Tuple[str, str, str, str]] = set()
    for idx, item in enumerate(raw_hf, start=1):
        if not isinstance(item, Mapping):
            continue
        raw_prop = item.get("proposition") if isinstance(item.get("proposition"), Mapping) else item
        prop = _clean_4tuple_only(raw_prop, cause_key=cause_key)
        pkey = proposition_key(prop)
        if pkey in seen_hf_keys:
            continue
        seen_hf_keys.add(pkey)
        guards = item.get("leak_guard_phrases") or []
        if isinstance(guards, str):
            guards = [guards]
        clean_guards = [str(g).strip() for g in guards if str(g).strip()][:4]
        hf_clean.append({
            "fact_id": f"F{len(hf_clean) + 1}",
            "description": str(item.get("description") or "").strip(),
            "proposition": prop,
            "doctrine_trigger": str(item.get("doctrine_trigger") or "").strip(),
            "verbatim_quote": str(item.get("verbatim_quote") or "").strip(),
            "leak_guard_phrases": clean_guards,
        })
        if len(hf_clean) >= 6:
            break

    # Normalize gold_verdict aligned strictly with frozen verdict_result
    frozen_verdict = candidate.get("verdict_result") or {}
    frozen_overall = _normalize_outcome(frozen_verdict.get("outcome_label"))
    raw_gv = parsed.get("gold_verdict") if isinstance(parsed.get("gold_verdict"), Mapping) else {}
    raw_cvs = raw_gv.get("claim_verdicts") if isinstance(raw_gv.get("claim_verdicts"), list) else []

    claims_list = list(m_obs.get("plaintiff_claims_list") or [])
    norm_cvs: List[Dict[str, Any]] = []
    if claims_list:
        for idx, claim_text in enumerate(claims_list, start=1):
            matched_cv: Optional[Mapping[str, Any]] = None
            if idx - 1 < len(raw_cvs) and isinstance(raw_cvs[idx - 1], Mapping):
                matched_cv = raw_cvs[idx - 1]
            outcome = _normalize_outcome(
                matched_cv.get("outcome") if matched_cv else None,
                fallback=frozen_overall,
            )
            norm_cvs.append({
                "claim_index": idx,
                "claim_text": str(claim_text).strip(),
                "outcome": outcome,
            })
    elif raw_cvs:
        for idx, cv in enumerate(raw_cvs, start=1):
            if not isinstance(cv, Mapping):
                continue
            ctext = str(cv.get("claim_text") or f"诉请{idx}").strip()
            norm_cvs.append({
                "claim_index": idx,
                "claim_text": ctext,
                "outcome": _normalize_outcome(cv.get("outcome"), fallback=frozen_overall),
            })
    else:
        norm_cvs.append({
            "claim_index": 1,
            "claim_text": str((candidate.get("party_claims") or {}).get("plaintiff_claims_summary") or "原告诉讼请求").strip(),
            "outcome": frozen_overall,
        })

    gold_verdict = {
        "overall_outcome": frozen_overall,
        "claim_verdicts": norm_cvs,
        "holding_items": list(frozen_verdict.get("holding_items") or []),
        "verdict_summary": str(frozen_verdict.get("verdict_summary") or "").strip(),
    }
    return c0_brief, f0_clean, hf_clean, gold_verdict


# ---------------------------------------------------------------------------
# Deployment-available E_fixed(c_0, m_obs) builder
# ---------------------------------------------------------------------------

def build_e_fixed_packet(
    retriever: HybridRetriever,
    c0_brief: str,
    m_obs: Mapping[str, Any],
    *,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Retrieve case-fixed statutory packet E_fixed(c_0, m_obs) via R001 HybridRetriever."""
    if retriever.has_dense_index:
        mode = "hybrid"
        status = "frozen_hybrid_rrf"
    else:
        mode = "bm25"
        status = "provisional_bm25_pending_bge_m3"

    pkt = retriever.retrieve_case_fixed_packet(
        c_0=c0_brief,
        m_obs=dict(m_obs),
        top_k=top_k,
        mode=mode,
    )
    return {
        "e_fixed_status": status,
        "e_fixed_mode": mode,
        "r001_index_fingerprint": retriever.index_fingerprint,
        "top_k": int(top_k),
        "query": pkt["query"],
        "query_hash": pkt["query_hash"],
        "fusion_method": pkt["fusion_method"],
        "cache_hit": bool(pkt["cache_hit"]),
        "provisions": pkt["provisions"],
        "formatted_evidence": pkt["formatted_evidence"],
    }


# ---------------------------------------------------------------------------
# Per-case LLM construction + audit + targeted repair
# ---------------------------------------------------------------------------

def _call_cached_llm(
    llm_client: Any,
    *,
    cache: Optional[ExactHashCache],
    component: str,
    role: str,
    prompt_sha256: str,
    input_payload: Mapping[str, Any],
    messages: List[Dict[str, str]],
    max_output_tokens: int,
) -> Tuple[Dict[str, Any], str, bool]:
    """Invoke LLMClient with optional ExactHashCache."""
    cache_key: Optional[str] = None
    if cache is not None:
        cache_key = cache.make_key(
            component=component,
            role=role,
            prompt_sha256=prompt_sha256,
            input_payload=dict(input_payload),
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return cached, cache_key, True

    resp = llm_client.complete(
        role=role,
        messages=messages,
        max_output_tokens=max_output_tokens,
    )
    if cache is not None and cache_key is not None:
        cache.set(cache_key, resp)
    if cache_key is None:
        raw_blob = json.dumps(
            {
                "component": component,
                "role": role,
                "prompt_sha256": prompt_sha256,
                "input_payload": dict(input_payload),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        cache_key = hashlib.sha256(raw_blob.encode("utf-8")).hexdigest()
    return resp, cache_key, False


def construct_single_case(
    candidate: Mapping[str, Any],
    doc: Mapping[str, Any],
    llm_client: Any,
    retriever: HybridRetriever,
    *,
    cache: Optional[ExactHashCache] = None,
    construction_role: str = "simulator_plaintiff",
    max_output_tokens: int = 2200,
    top_k: int = 5,
    max_repair_passes: int = 2,
) -> Dict[str, Any]:
    """Construct, audit, repair (up to `max_repair_passes`), and attach E_fixed for one pilot case."""
    doc_id = str(candidate["doc_id"])
    case_no = str(candidate.get("case_no") or doc.get("case_no") or "")
    cause_key = str(candidate["cause_key"])
    cause_raw = str(candidate.get("cause_raw") or doc.get("cause_raw") or cause_key)
    full_text = str(doc.get("full_text") or "")
    sections = doc.get("sections") or {}

    party_claims = candidate.get("party_claims") or {}
    claims_list = [str(c).strip() for c in (party_claims.get("plaintiff_claims_list") or []) if str(c).strip()]
    if not claims_list and party_claims.get("plaintiff_claims_summary"):
        claims_list = [str(party_claims["plaintiff_claims_summary"]).strip()]

    m_obs: Dict[str, Any] = {
        "cause_key": cause_key,
        "cause_raw": cause_raw,
        "plaintiff_claims_list": claims_list,
    }

    frozen_verdict = candidate.get("verdict_result") or {}
    gold_overall_outcome = _normalize_outcome(frozen_verdict.get("outcome_label"))
    attr_vocab_block = _format_attribute_vocab_with_glossary(cause_key)
    p_hashes = build_r002_prompt_hashes()

    cited_laws_compact = []
    for item in (candidate.get("cited_substantive_laws") or {}).get("items") or []:
        cited_laws_compact.append({
            "law_name": item.get("law_name"),
            "articles": item.get("articles"),
            "law_status": item.get("law_status"),
        })

    disputed_compact = [
        {"issue": d.get("issue")}
        for d in (candidate.get("disputed_issues") or [])
        if isinstance(d, Mapping) and d.get("issue")
    ]

    court_facts_txt = _truncate(sections.get("court_facts") or "", 4500)
    court_reasoning_txt = _truncate(sections.get("court_reasoning") or "", 3000)

    user_prompt = CONSTRUCTION_USER_TEMPLATE.format(
        doc_id=doc_id,
        case_no=case_no,
        cause_key=cause_key,
        cause_raw=cause_raw,
        gold_overall_outcome=gold_overall_outcome,
        claims_list_json=json.dumps(claims_list, ensure_ascii=False),
        holding_items_json=json.dumps(frozen_verdict.get("holding_items") or [], ensure_ascii=False),
        disputed_issues_json=json.dumps(disputed_compact, ensure_ascii=False),
        cited_laws_json=json.dumps(cited_laws_compact, ensure_ascii=False),
        attribute_vocab_json=attr_vocab_block,
        plaintiff_claims=_truncate(sections.get("plaintiff_claims") or party_claims.get("plaintiff_verbatim_quote") or "", 1500),
        defendant_defense=_truncate(sections.get("defendant_defense") or party_claims.get("defendant_verbatim_quote") or "", 1500),
        court_facts=court_facts_txt,
        court_reasoning=court_reasoning_txt,
        verdict=_truncate(sections.get("verdict") or frozen_verdict.get("verbatim_quote") or "", 1000),
    )

    messages = [
        {"role": "system", "content": CONSTRUCTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    construct_prompt_hash = hashlib.sha256(
        (p_hashes["construction_system_sha256"] + p_hashes["construction_user_sha256"]).encode("utf-8")
    ).hexdigest()

    resp, input_hash, cache_hit = _call_cached_llm(
        llm_client,
        cache=cache,
        component="r002_construct",
        role=construction_role,
        prompt_sha256=construct_prompt_hash,
        input_payload={
            "doc_id": doc_id,
            "full_text_sha256": candidate.get("full_text_sha256"),
            "cause_key": cause_key,
            "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
        },
        messages=messages,
        max_output_tokens=max_output_tokens,
    )

    parsed = extract_json_object(resp["text"])
    c0_brief, f0_facts, hidden_facts, gold_verdict = _normalize_constructed_payload(
        parsed,
        candidate=candidate,
        cause_key=cause_key,
        m_obs=m_obs,
    )

    # Gate 1-4 initial provenance audit
    initial_audit = audit_provenance_cleanliness(
        c0_text=c0_brief,
        f0=f0_facts,
        hidden_facts=hidden_facts,
        claim_verdicts=gold_verdict["claim_verdicts"],
        raw_judgment_text=full_text if full_text else None,
        cause_key=cause_key,
    )

    repair_attempted = False
    repair_count = 0
    repair_usage: Optional[Dict[str, Any]] = None
    repair_cache_hit = False
    scrub_applied = False
    final_audit = initial_audit

    # Up to `max_repair_passes` bounded targeted LLM repair passes if violations detected
    repair_prompt_hash = hashlib.sha256(
        (p_hashes["repair_system_sha256"] + p_hashes["repair_user_sha256"]).encode("utf-8")
    ).hexdigest()
    for pass_idx in range(1, max(0, int(max_repair_passes)) + 1):
        if final_audit["clean"]:
            break
        repair_attempted = True
        repair_count = pass_idx
        draft_obj = {
            "c0_brief": c0_brief,
            "f0_initial_facts": f0_facts,
            "hidden_facts": hidden_facts,
            "gold_verdict": {
                "overall_outcome": gold_verdict["overall_outcome"],
                "claim_verdicts": gold_verdict["claim_verdicts"],
            },
        }
        repair_user_prompt = REPAIR_USER_TEMPLATE.format(
            doc_id=doc_id,
            cause_key=cause_key,
            cause_raw=cause_raw,
            gold_overall_outcome=gold_overall_outcome,
            violations_json=json.dumps(final_audit["violations"], ensure_ascii=False, indent=2),
            draft_json=json.dumps(draft_obj, ensure_ascii=False, indent=2),
            attribute_vocab_json=attr_vocab_block,
            court_facts=court_facts_txt,
            court_reasoning=court_reasoning_txt,
        )
        repair_messages = [
            {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
            {"role": "user", "content": repair_user_prompt},
        ]
        repair_resp, _rhash, r_hit = _call_cached_llm(
            llm_client,
            cache=cache,
            component=f"r002_repair_p{pass_idx}",
            role=construction_role,
            prompt_sha256=repair_prompt_hash,
            input_payload={
                "doc_id": doc_id,
                "pass_idx": pass_idx,
                "initial_input_hash": input_hash,
                "violations": final_audit["violations"],
            },
            messages=repair_messages,
            max_output_tokens=max_output_tokens,
        )
        repair_cache_hit = repair_cache_hit or r_hit
        repair_usage = repair_resp.get("usage")
        repaired_parsed = extract_json_object(repair_resp["text"])
        r_c0, r_f0, r_hf, r_gv = _normalize_constructed_payload(
            repaired_parsed,
            candidate=candidate,
            cause_key=cause_key,
            m_obs=m_obs,
        )
        repaired_audit = audit_provenance_cleanliness(
            c0_text=r_c0,
            f0=r_f0,
            hidden_facts=r_hf,
            claim_verdicts=r_gv["claim_verdicts"],
            raw_judgment_text=full_text if full_text else None,
            cause_key=cause_key,
        )
        # Accept repair if clean or fewer/equal violations
        if repaired_audit["clean"] or (
            repaired_audit["leak_counts"]["total_violations"]
            <= final_audit["leak_counts"]["total_violations"]
        ):
            c0_brief, f0_facts, hidden_facts, gold_verdict = r_c0, r_f0, r_hf, r_gv
            final_audit = repaired_audit

    # Deterministic boilerplate scrub fallback ONLY if Gate 1/2 leaks remain and scrub strictly helps
    if not final_audit["clean"] and (
        final_audit["leak_counts"]["court_conclusion_leaks"] > 0
        or final_audit["leak_counts"]["statutory_leaks"] > 0
    ):
        scrubbed_c0 = scrub_minor_c0_leaks(c0_brief)
        if scrubbed_c0 and scrubbed_c0 != c0_brief:
            scrub_audit = audit_provenance_cleanliness(
                c0_text=scrubbed_c0,
                f0=f0_facts,
                hidden_facts=hidden_facts,
                claim_verdicts=gold_verdict["claim_verdicts"],
                raw_judgment_text=full_text if full_text else None,
                cause_key=cause_key,
            )
            if (
                scrub_audit["leak_counts"]["total_violations"]
                < final_audit["leak_counts"]["total_violations"]
            ):
                c0_brief = scrubbed_c0
                final_audit = scrub_audit
                scrub_applied = True

    # Build deployment-available case-fixed statutory packet E_fixed(c_0, m_obs)
    e_fixed_packet = build_e_fixed_packet(
        retriever=retriever,
        c0_brief=c0_brief,
        m_obs=m_obs,
        top_k=top_k,
    )

    return {
        "pipeline_version": PIPELINE_VERSION,
        "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
        "human_expert_confirmed": False,
        "human_legal_review_required": True,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "doc_id": doc_id,
        "selection_rank": int(candidate.get("selection_rank") or 0),
        "case_no": case_no,
        "cause_key": cause_key,
        "cause_raw": cause_raw,
        "final_tier": str(candidate.get("final_tier") or ""),
        "full_text_sha256": str(candidate.get("full_text_sha256") or ""),
        "c0_brief": c0_brief,
        "m_obs": m_obs,
        "f0_initial_facts": f0_facts,
        "hidden_facts": hidden_facts,
        "gold_verdict": gold_verdict,
        "cited_substantive_laws": cited_laws_compact,
        "raw_facts_reference": court_facts_txt,
        "e_fixed_status": e_fixed_packet["e_fixed_status"],
        "e_fixed_mode": e_fixed_packet["e_fixed_mode"],
        "r001_index_fingerprint": e_fixed_packet["r001_index_fingerprint"],
        "e_fixed_packet": e_fixed_packet,
        "provenance_audit": {
            "initial_audit": initial_audit,
            "repair_attempted": repair_attempted,
            "repair_count": repair_count,
            "scrub_applied": scrub_applied,
            "final_audit": final_audit,
            "clean": bool(final_audit["clean"]),
        },
        "construction_meta": {
            "role": construction_role,
            "provider": resp.get("provider"),
            "requested_model": resp.get("requested_model"),
            "response_model": resp.get("response_model"),
            "input_hash": input_hash,
            "cache_hit": cache_hit,
            "usage": resp.get("usage"),
            "repair_cache_hit": repair_cache_hit,
            "repair_usage": repair_usage,
        },
    }


# ---------------------------------------------------------------------------
# Zero-Inquiry Blind Diagnostic (strictly diagnostic — ZERO case rejection!)
# ---------------------------------------------------------------------------

def _confusion_matrix(gold: Sequence[str], pred: Sequence[str]) -> Dict[str, Dict[str, int]]:
    labels = list(VALID_CLAIM_OUTCOMES)
    matrix: Dict[str, Dict[str, int]] = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, pred):
        g_norm = g if g in matrix else "partially_supported"
        p_norm = p if p in matrix[g_norm] else "partially_supported"
        matrix[g_norm][p_norm] += 1
    return matrix


def scored_claim_outcomes(
    result: Mapping[str, Any],
) -> Iterable[Tuple[int, str, str]]:
    """Yield claim index, gold label and prediction under the blind scoring rules."""
    gold_overall = str(result["gold_overall_outcome"])
    predicted_overall = str(result["pred_overall_outcome"])
    gold_claims = result.get("gold_claim_verdicts") or []
    predicted_claims = result.get("pred_claim_verdicts") or []
    predicted_by_index = {
        int(claim.get("claim_index", i + 1)): str(claim.get("outcome", predicted_overall))
        for i, claim in enumerate(predicted_claims)
    }
    for i, claim in enumerate(gold_claims):
        index = int(claim.get("claim_index", i + 1))
        gold = _normalize_outcome(claim.get("outcome"), fallback=gold_overall)
        if i < len(predicted_claims) and isinstance(predicted_claims[i], Mapping):
            predicted = predicted_claims[i].get("outcome", predicted_overall)
        else:
            predicted = predicted_by_index.get(index, predicted_by_index.get(index - 1, predicted_overall))
        yield index, gold, _normalize_outcome(predicted, fallback=predicted_overall)


def _aggregate_blind_diagnostic(
    cases: Sequence[Mapping[str, Any]],
    per_case_results: Sequence[Mapping[str, Any]],
    *,
    adjudicator_role: str,
    fallback_role: Optional[str],
) -> Dict[str, Any]:
    """Compute overall, claim-level, per-cause, per-tier, confusion & token metrics."""
    gold_overall: List[str] = []
    pred_overall: List[str] = []
    gold_claims: List[str] = []
    pred_claims: List[str] = []

    by_cause_overall: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))
    by_cause_claims: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))
    by_tier_overall: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))

    fallback_used_count = 0
    cache_hits = 0
    error_count = 0
    latencies: List[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    models_seen: Counter[str] = Counter()

    for case, res in zip(cases, per_case_results):
        cause = str(case["cause_key"])
        tier = str(case.get("final_tier") or "unknown")
        g_ov = str(res["gold_overall_outcome"])
        p_ov = str(res["pred_overall_outcome"])
        gold_overall.append(g_ov)
        pred_overall.append(p_ov)
        by_cause_overall[cause][0].append(g_ov)
        by_cause_overall[cause][1].append(p_ov)
        by_tier_overall[tier][0].append(g_ov)
        by_tier_overall[tier][1].append(p_ov)

        for _, g_out, p_out in scored_claim_outcomes(res):
            gold_claims.append(g_out)
            pred_claims.append(p_out)
            by_cause_claims[cause][0].append(g_out)
            by_cause_claims[cause][1].append(p_out)

        if res.get("fallback_used"):
            fallback_used_count += 1
        if res.get("cache_hit"):
            cache_hits += 1
        if res.get("error"):
            error_count += 1
        if isinstance(res.get("elapsed_ms"), (int, float)):
            latencies.append(float(res["elapsed_ms"]))
        usage = res.get("usage") or {}
        if isinstance(usage, Mapping):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            prompt_tokens += pt
            completion_tokens += ct
            total_tokens += tt
        m_meta = res.get("model_meta") or {}
        model_label = str(m_meta.get("response_model") or m_meta.get("requested_model") or "unknown")
        models_seen[model_label] += 1

    overall_metrics = compute_claim_verdict_metrics(pred_overall, gold_overall)
    claim_metrics = compute_claim_verdict_metrics(pred_claims, gold_claims)

    by_cause_summary: Dict[str, Any] = {}
    for cause in sorted(by_cause_overall.keys()):
        g_o, p_o = by_cause_overall[cause]
        g_c, p_c = by_cause_claims[cause]
        ov_m = compute_claim_verdict_metrics(p_o, g_o)
        cl_m = compute_claim_verdict_metrics(p_c, g_c)
        by_cause_summary[cause] = {
            "count": len(g_o),
            "overall_accuracy": ov_m["accuracy"],
            "overall_macro_f1": ov_m["macro_f1"],
            "claim_count": len(g_c),
            "claim_accuracy": cl_m["accuracy"],
            "claim_macro_f1": cl_m["macro_f1"],
        }

    by_tier_summary: Dict[str, Any] = {}
    for tier in sorted(by_tier_overall.keys()):
        g_o, p_o = by_tier_overall[tier]
        ov_m = compute_claim_verdict_metrics(p_o, g_o)
        by_tier_summary[tier] = {
            "count": len(g_o),
            "overall_accuracy": ov_m["accuracy"],
            "overall_macro_f1": ov_m["macro_f1"],
        }

    n_cases = len(cases)
    e_fixed_statuses = sorted({str(c.get("e_fixed_status") or "unknown") for c in cases})
    e_fixed_modes = sorted({str(c.get("e_fixed_mode") or "unknown") for c in cases})

    return {
        "pipeline_version": PIPELINE_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "diagnostic_policy": "zero_inquiry_blind_diagnostic_only_zero_case_rejection",
        "human_expert_confirmed": False,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "num_cases": n_cases,
        "cases_rejected_for_blind_correctness": 0,
        "e_fixed_status": e_fixed_statuses[0] if len(e_fixed_statuses) == 1 else e_fixed_statuses,
        "e_fixed_mode": e_fixed_modes[0] if len(e_fixed_modes) == 1 else e_fixed_modes,
        "adjudicator_config": {
            "primary_role": adjudicator_role,
            "fallback_role": fallback_role,
            "models_observed": dict(models_seen),
            "fallback_used_count": fallback_used_count,
            "cache_hits": cache_hits,
            "error_count": error_count,
        },
        "overall_metrics": overall_metrics,
        "claim_level_metrics": claim_metrics,
        "confusion_matrix": _confusion_matrix(gold_overall, pred_overall),
        "by_cause": by_cause_summary,
        "by_tier": by_tier_summary,
        "token_and_latency_stats": {
            "prompt_tokens_total": prompt_tokens,
            "completion_tokens_total": completion_tokens,
            "total_tokens": total_tokens,
            "avg_tokens_per_case": round(total_tokens / n_cases, 2) if n_cases else 0.0,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        },
        "per_case": list(per_case_results),
    }


def run_blind_diagnostic(
    cases: Sequence[Mapping[str, Any]],
    adjudicator: FrozenAdjudicator,
    *,
    workers: int = 4,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Zero-Inquiry Blind Diagnostic on all cases without dropping a single case."""
    ckpt_by_key: Dict[str, Dict[str, Any]] = {}
    if checkpoint_path is not None and checkpoint_path.is_file():
        with checkpoint_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    ck = str(rec.get("blind_ckpt_key") or "")
                    if ck:
                        ckpt_by_key[ck] = rec
                except Exception:
                    continue

    write_lock = threading.Lock()
    results_by_doc: Dict[str, Dict[str, Any]] = {}

    def _case_ckpt_key(case: Mapping[str, Any]) -> str:
        payload = {
            "doc_id": case["doc_id"],
            "e_fixed_query_hash": (case.get("e_fixed_packet") or {}).get("query_hash"),
            "e_fixed_mode": case.get("e_fixed_mode"),
            "f0": case.get("f0_initial_facts"),
            "adjudicator_role": getattr(adjudicator, "role", "judge"),
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    def _eval_one(case: Mapping[str, Any]) -> Dict[str, Any]:
        doc_id = str(case["doc_id"])
        ck = _case_ckpt_key(case)
        if ck in ckpt_by_key:
            return ckpt_by_key[ck]

        t0 = time.perf_counter()
        err_msg: Optional[str] = None
        try:
            adj_out = adjudicator.adjudicate(
                f0=list(case["f0_initial_facts"]),
                f_new=[],
                e_fixed=list((case.get("e_fixed_packet") or {}).get("provisions") or []),
                m_obs=dict(case["m_obs"]),
                mode="canonical",
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            adj_out = {
                "overall_outcome": "partially_supported",
                "claim_verdicts": [
                    {
                        "claim_index": cv["claim_index"],
                        "claim_text": cv["claim_text"],
                        "outcome": "partially_supported",
                    }
                    for cv in (case["gold_verdict"].get("claim_verdicts") or [])
                ],
                "rationale": f"ERROR: {err_msg}",
                "input_hash": None,
                "cache_hit": False,
                "model_meta": {"error": err_msg},
                "fallback_used": False,
                "usage": {},
            }
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        gold_ov = str(case["gold_verdict"]["overall_outcome"])
        pred_ov = _normalize_outcome(adj_out.get("overall_outcome"))
        usage = adj_out.get("usage")
        if usage is None and isinstance(adj_out.get("model_meta"), Mapping):
            usage = adj_out["model_meta"].get("usage")

        rec = {
            "blind_ckpt_key": ck,
            "doc_id": doc_id,
            "case_no": case.get("case_no"),
            "cause_key": case["cause_key"],
            "final_tier": case.get("final_tier"),
            "e_fixed_status": case.get("e_fixed_status"),
            "gold_overall_outcome": gold_ov,
            "pred_overall_outcome": pred_ov,
            "overall_correct": (pred_ov == gold_ov),
            "gold_claim_verdicts": case["gold_verdict"]["claim_verdicts"],
            "pred_claim_verdicts": adj_out.get("claim_verdicts") or [],
            "rationale": adj_out.get("rationale") or "",
            "input_hash": adj_out.get("input_hash"),
            "cache_hit": bool(adj_out.get("cache_hit", False)),
            "fallback_used": bool(adj_out.get("fallback_used", False)),
            "model_meta": adj_out.get("model_meta") or {},
            "usage": usage or {},
            "elapsed_ms": elapsed_ms,
            "error": err_msg,
        }
        if checkpoint_path is not None and err_msg is None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with write_lock:
                with checkpoint_path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    max_w = max(1, int(workers))
    if max_w == 1:
        for case in cases:
            rec = _eval_one(case)
            results_by_doc[rec["doc_id"]] = rec
    else:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = {pool.submit(_eval_one, c): str(c["doc_id"]) for c in cases}
            for fut in as_completed(futs):
                rec = fut.result()
                results_by_doc[rec["doc_id"]] = rec

    ordered_results = [results_by_doc[str(c["doc_id"])] for c in cases]
    return _aggregate_blind_diagnostic(
        cases=cases,
        per_case_results=ordered_results,
        adjudicator_role=str(getattr(adjudicator, "role", "judge")),
        fallback_role=getattr(adjudicator, "fallback_role", None),
    )


# ---------------------------------------------------------------------------
# Ledger summarization, Manifest & Report generation
# ---------------------------------------------------------------------------

def _summarize_api_ledger(ledger_path: Path) -> Dict[str, Any]:
    if not ledger_path.is_file():
        return {
            "total_logged_calls": 0,
            "by_role": {},
            "prompt_tokens_total": 0,
            "completion_tokens_total": 0,
            "total_tokens": 0,
            "error_count": 0,
            "avg_latency_ms": 0.0,
        }
    rows: List[Dict[str, Any]] = []
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    by_role: Dict[str, Dict[str, Any]] = {}
    prompt_total = 0
    comp_total = 0
    tok_total = 0
    errors = 0
    latencies: List[float] = []

    for r in rows:
        role = str(r.get("role") or "unknown")
        bucket = by_role.setdefault(
            role,
            {
                "calls": 0,
                "errors": 0,
                "cache_hits": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "latencies": [],
                "models": Counter(),
            },
        )
        bucket["calls"] += 1
        if r.get("error"):
            bucket["errors"] += 1
            errors += 1
        if r.get("cache_hit"):
            bucket["cache_hits"] += 1

        tokens = r.get("tokens") or r.get("usage") or {}
        if isinstance(tokens, Mapping):
            pt = int(tokens.get("prompt_tokens") or 0)
            ct = int(tokens.get("completion_tokens") or 0)
            tt = int(tokens.get("total_tokens") or (pt + ct))
            bucket["prompt_tokens"] += pt
            bucket["completion_tokens"] += ct
            bucket["total_tokens"] += tt
            prompt_total += pt
            comp_total += ct
            tok_total += tt

        lat = r.get("elapsed_ms")
        if isinstance(lat, (int, float)):
            bucket["latencies"].append(float(lat))
            latencies.append(float(lat))
        m_name = r.get("response_model") or r.get("requested_model")
        if m_name:
            bucket["models"][str(m_name)] += 1

    clean_by_role: Dict[str, Any] = {}
    for role, b in sorted(by_role.items()):
        lats = b["latencies"]
        calls = b["calls"]
        clean_by_role[role] = {
            "calls": calls,
            "errors": b["errors"],
            "cache_hits": b["cache_hits"],
            "prompt_tokens": b["prompt_tokens"],
            "completion_tokens": b["completion_tokens"],
            "total_tokens": b["total_tokens"],
            "avg_tokens_per_call": round(b["total_tokens"] / calls, 2) if calls else 0.0,
            "avg_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
            "median_latency_ms": round(statistics.median(lats), 2) if lats else 0.0,
            "models": dict(b["models"]),
        }

    return {
        "total_logged_calls": len(rows),
        "by_role": clean_by_role,
        "prompt_tokens_total": prompt_total,
        "completion_tokens_total": comp_total,
        "total_tokens": tok_total,
        "avg_tokens_per_call": round(tok_total / len(rows), 2) if rows else 0.0,
        "error_count": errors,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    tmp.replace(path)


def _render_r002_report(
    cases: Sequence[Mapping[str, Any]],
    blind_diag: Optional[Mapping[str, Any]],
    ledger_summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> str:
    n = len(cases)
    cause_counts = Counter(c["cause_key"] for c in cases)
    tier_counts = Counter(c.get("final_tier") or "unknown" for c in cases)
    gold_ov_counts = Counter(c["gold_verdict"]["overall_outcome"] for c in cases)

    hf_counts = [len(c["hidden_facts"]) for c in cases]
    f0_counts = [len(c["f0_initial_facts"]) for c in cases]
    c0_lens = [len(c["c0_brief"]) for c in cases]
    grounding_rates = [float(c["provenance_audit"]["final_audit"]["grounding_rate"]) for c in cases]

    init_clean = sum(1 for c in cases if c["provenance_audit"]["initial_audit"]["clean"])
    final_clean = sum(1 for c in cases if c["provenance_audit"]["final_audit"]["clean"])
    repaired_n = sum(1 for c in cases if c["provenance_audit"]["repair_attempted"])
    scrubbed_n = sum(1 for c in cases if c["provenance_audit"]["scrub_applied"])

    init_leaks = Counter()
    final_leaks = Counter()
    residual_cases: List[Tuple[str, List[Dict[str, Any]]]] = []
    for c in cases:
        for k, v in c["provenance_audit"]["initial_audit"]["leak_counts"].items():
            init_leaks[k] += int(v)
        for k, v in c["provenance_audit"]["final_audit"]["leak_counts"].items():
            final_leaks[k] += int(v)
        if not c["provenance_audit"]["final_audit"]["clean"]:
            residual_cases.append((c["doc_id"], c["provenance_audit"]["final_audit"]["violations"]))

    e_fixed_status = manifest.get("e_fixed_status", "unknown")
    e_fixed_mode = manifest.get("e_fixed_mode", "unknown")
    r001_fp = manifest.get("r001_index_fingerprint", "unknown")

    lines: List[str] = [
        "# FMOC-AWR R002 Report: 50-Case Provenance-Filtered Pilot Split & Zero-Inquiry Blind Diagnostic",
        "",
        "## 1. Governance, Freeze & Provisional $E_{\\text{fixed}}$ Disclosure",
        f"- **Generated (UTC)**: `{manifest['generated_at_utc']}`",
        f"- **Pipeline / Canonical Schema Version**: `{PIPELINE_VERSION}` / `{CANONICAL_SCHEMA_VERSION}`",
        f"- **Human Legal Expert Sign-Off**: `human_expert_confirmed = false` (`{AUDIT_AUTHORITY_STATUS}`)",
        f"- **Pilot Split Size**: **{n}** cases (exact frozen `doc_id` order preserved; **0** cases dropped for blind correctness)",
        f"- **Case-Fixed Statutory Packet $E_{{\\text{{fixed}}}}(c_0, m_{{\\text{{obs}}}})$ Status**: `{e_fixed_status}` (mode=`{e_fixed_mode}`, top-5)",
        f"- **Frozen R001 Index Fingerprint**: `{r001_fp}`",
        "",
    ]

    if e_fixed_status == "provisional_bm25_pending_bge_m3":
        lines.extend([
            "> **[Provisional BM25 Disclosure]** Local R001 index currently contains the frozen BM25 index (`has_dense_index=false`), so `e_fixed_packet` is explicitly tagged `provisional_bm25_pending_bge_m3`. Once Colab Pro `BAAI/bge-m3` embeddings (`dense_embeddings.npy` + `dense_faiss.index`) sync back to `experiments/outputs/r001_k_norm_index/index`, refresh all 50 `e_fixed_packet` records with **0 construction LLM calls** using the single command below:",
            ">",
            "> ```powershell",
            "> python experiments/src/pilot_dataset/build_r002_pilot50.py --refresh-e-fixed-only --rerun-blind",
            "> ```",
            "",
        ])

    lines.extend([
        "## 2. Dataset Composition & Structural Statistics",
        f"- **Hidden Decisive Facts $|\\mathcal{{F}}^*|$**: total={sum(hf_counts)}, mean={sum(hf_counts)/n:.2f}, min={min(hf_counts)}, median={statistics.median(hf_counts):.1f}, max={max(hf_counts)}" if n else "- Empty dataset",
        f"- **Initial Observable Facts $|F_0|$**: total={sum(f0_counts)}, mean={sum(f0_counts)/n:.2f}, min={min(f0_counts)}, max={max(f0_counts)}" if n else "",
        f"- **Pre-Trial Brief `c0_brief` Length (chars)**: mean={sum(c0_lens)/n:.1f}, min={min(c0_lens)}, median={statistics.median(c0_lens):.1f}, max={max(c0_lens)}" if n else "",
        f"- **Hidden-Fact Verbatim Grounding Rate**: mean={sum(grounding_rates)/n*100:.2f}% ({sum(1 for g in grounding_rates if g == 1.0)}/{n} cases at 100.0%)" if n else "",
        f"- **Gold Overall Outcome Distribution**: `supported`={gold_ov_counts['supported']}, `partially_supported`={gold_ov_counts['partially_supported']}, `dismissed`={gold_ov_counts['dismissed']}",
        "",
        "### 2.1 Breakdown by Civil Cause of Action",
        "| Cause Key | Cases | Avg $|F_0|$ | Avg $|\\mathcal{F}^*|$ | Final Clean |",
        "|---|---:|---:|---:|---:|",
    ])

    for cause in sorted(cause_counts.keys()):
        sub = [c for c in cases if c["cause_key"] == cause]
        avg_f0 = sum(len(c["f0_initial_facts"]) for c in sub) / len(sub)
        avg_hf = sum(len(c["hidden_facts"]) for c in sub) / len(sub)
        cln = sum(1 for c in sub if c["provenance_audit"]["final_audit"]["clean"])
        lines.append(f"| `{cause}` | {len(sub)} | {avg_f0:.2f} | {avg_hf:.2f} | {cln}/{len(sub)} ({cln/len(sub)*100:.1f}%) |")

    lines.extend([
        "",
        "### 2.2 Breakdown by M0 Eligibility Tier",
        "| Tier | Cases |",
        "|---|---:|",
    ])
    for tier, cnt in sorted(tier_counts.items()):
        lines.append(f"| `{tier}` | {cnt} |")

    hf_hist = Counter(hf_counts)
    lines.extend([
        "",
        "### 2.3 $|\\mathcal{F}^*|$ Cardinality Distribution",
        "| $|\\mathcal{F}^*|$ | Cases |",
        "|---:|---:|",
    ])
    for k in sorted(hf_hist.keys()):
        lines.append(f"| {k} | {hf_hist[k]} |")

    lines.extend([
        "",
        "## 3. Provenance-Violation Filter & Targeted Repair Audit",
        f"- **Initial Cleanliness Pass Rate (before repair)**: **{init_clean}/{n} ({init_clean/n*100:.2f}%)**" if n else "",
        f"- **Targeted LLM Repair Pass Invoked**: {repaired_n}/{n} cases (max 2 bounded passes/case); deterministic boilerplate scrub applied on {scrubbed_n}/{n} cases",
        f"- **Final Provenance Cleanliness Pass Rate**: **{final_clean}/{n} ({final_clean/n*100:.2f}%)**" if n else "",
        "",
        "| Violation Gate / Type | Initial Count | Final Count |",
        "|---|---:|---:|",
        f"| Gate 1: Court conclusion / post-trial phrasing leaks | {init_leaks['court_conclusion_leaks']} | {final_leaks['court_conclusion_leaks']} |",
        f"| Gate 2: Statutory / judicial-interpretation leaks | {init_leaks['statutory_leaks']} | {final_leaks['statutory_leaks']} |",
        f"| Gate 3a: $F_0 \\cap \\mathcal{{F}}^*$ canonical overlap leaks | {init_leaks['f0_hidden_overlap_leaks']} | {final_leaks['f0_hidden_overlap_leaks']} |",
        f"| Gate 3b/c: Hidden phrase / value leaks in `c0_brief` | {init_leaks['hidden_phrase_or_value_leaks']} | {final_leaks['hidden_phrase_or_value_leaks']} |",
        f"| Gate 4: Structural / verbatim-grounding errors | {init_leaks['structural_or_grounding_errors']} | {final_leaks['structural_or_grounding_errors']} |",
        f"| **Total Violations** | **{init_leaks['total_violations']}** | **{final_leaks['total_violations']}** |",
        "",
    ])

    if residual_cases:
        lines.append("### 3.1 Transparent Residual Audit Warnings")
        for doc_id, viols in residual_cases:
            codes = ", ".join(f"{v['code']}({v.get('span', '')})" for v in viols[:5])
            lines.append(f"- `{doc_id}` ({len(viols)} residual): {codes}")
        lines.append("")
    else:
        lines.append("- **Residual Warnings**: None (0 residual provenance or grounding violations across all cases).")
        lines.append("")

    # Section 4: Zero-Inquiry Blind Diagnostic
    lines.append("## 4. Zero-Inquiry Blind Diagnostic (Diagnostic Floor — 0 Cases Rejected)")
    if blind_diag:
        ov = blind_diag["overall_metrics"]
        cl = blind_diag["claim_level_metrics"]
        adj_cfg = blind_diag["adjudicator_config"]
        tl = blind_diag["token_and_latency_stats"]
        lines.extend([
            f"- **Adjudicator Primary Role**: `{adj_cfg['primary_role']}` (fallback role: `{adj_cfg['fallback_role']}`, `fallback_used_count = {adj_cfg['fallback_used_count']}`, `error_count = {adj_cfg['error_count']}`)",
            f"- **Observed Adjudicator Models**: `{json.dumps(adj_cfg['models_observed'], ensure_ascii=False)}`",
            f"- **Case-Level Overall Accuracy**: **{ov['accuracy']*100:.2f}%** ({ov['correct']}/{ov['count']}) | **Macro-F1**: **{ov['macro_f1']*100:.2f}%**",
            f"- **Claim-Level Verdict Accuracy**: **{cl['accuracy']*100:.2f}%** ({cl['correct']}/{cl['count']}) | **Claim Macro-F1**: **{cl['macro_f1']*100:.2f}%**",
            f"- **Adjudicator Tokens & Latency**: total={tl['total_tokens']:,} tokens (avg {tl['avg_tokens_per_case']:.1f}/case), avg latency={tl['avg_latency_ms']:.1f} ms (median={tl['median_latency_ms']:.1f} ms)",
            "",
            "### 4.1 Per-Cause Zero-Inquiry Blind Breakdown",
            "| Cause Key | Cases | Overall Acc | Overall Macro-F1 | Claims | Claim Acc | Claim Macro-F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cause, stats in sorted(blind_diag["by_cause"].items()):
            lines.append(
                f"| `{cause}` | {stats['count']} | {stats['overall_accuracy']*100:.2f}% | "
                f"{stats['overall_macro_f1']*100:.2f}% | {stats['claim_count']} | "
                f"{stats['claim_accuracy']*100:.2f}% | {stats['claim_macro_f1']*100:.2f}% |"
            )

        cm = blind_diag["confusion_matrix"]
        lines.extend([
            "",
            "### 4.2 Overall Outcome Confusion Matrix (Rows = Gold, Cols = Blind Pred)",
            "| Gold \\\\ Pred | `supported` | `partially_supported` | `dismissed` |",
            "|---|---:|---:|---:|",
        ])
        for g in VALID_CLAIM_OUTCOMES:
            row = cm.get(g, {})
            lines.append(
                f"| `{g}` | {row.get('supported', 0)} | {row.get('partially_supported', 0)} | {row.get('dismissed', 0)} |"
            )
        lines.append("")
    else:
        lines.append("- Blind diagnostic skipped or not yet executed.")
        lines.append("")

    # Section 5: API Token & Call Ledger
    lines.extend([
        "## 5. Measured Commercial API Call, Token & Latency Ledger",
        f"- **Total Logged Live API Calls**: {ledger_summary['total_logged_calls']} (errors={ledger_summary['error_count']})",
        f"- **Total Tokens**: {ledger_summary['total_tokens']:,} (prompt={ledger_summary['prompt_tokens_total']:,}, completion={ledger_summary['completion_tokens_total']:,}, avg={ledger_summary.get('avg_tokens_per_call', 0.0):.1f}/call)",
        f"- **Latency (ms)**: avg={ledger_summary['avg_latency_ms']:.1f}, median={ledger_summary.get('median_latency_ms', 0.0):.1f}",
        "",
        "| Role | Calls | Errors | Prompt Tokens | Completion Tokens | Total Tokens | Avg Tok/Call | Avg Latency (ms) | Models |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for role, b in sorted((ledger_summary.get("by_role") or {}).items()):
        models_str = ", ".join(f"{k}({v})" for k, v in b["models"].items()) or "-"
        lines.append(
            f"| `{role}` | {b['calls']} | {b['errors']} | {b['prompt_tokens']:,} | {b['completion_tokens']:,} | "
            f"{b['total_tokens']:,} | {b['avg_tokens_per_call']:.1f} | {b['avg_latency_ms']:.1f} | `{models_str}` |"
        )

    lines.extend([
        "",
        "## 6. Output Artifacts & SHA-256 Integrity",
        "| Artifact | SHA-256 |",
        "|---|---|",
    ])
    for name, info in sorted((manifest.get("outputs") or {}).items()):
        lines.append(f"| `{name}` | `{info.get('sha256', '')}` |")
    lines.append("")
    return "\n".join(lines)


def _build_and_write_manifest_and_report(
    *,
    cases: Sequence[Mapping[str, Any]],
    blind_diag: Optional[Mapping[str, Any]],
    out_dir: Path,
    candidates_path: Optional[Path],
    r001_index_dir: Path,
    retriever: HybridRetriever,
    ledger_path: Path,
) -> Tuple[Dict[str, Any], Path, Path]:
    cases_path = out_dir / "pilot50_cases.jsonl"
    blind_path = out_dir / "pilot50_blind_diagnostic.json"
    manifest_path = out_dir / "r002_manifest.json"
    report_path = out_dir / "r002_report.md"

    e_fixed_status = "frozen_hybrid_rrf" if retriever.has_dense_index else "provisional_bm25_pending_bge_m3"
    e_fixed_mode = "hybrid" if retriever.has_dense_index else "bm25"

    inputs_meta: Dict[str, Any] = {}
    if candidates_path is not None and candidates_path.is_file():
        inputs_meta["m0_pilot_50_candidates.jsonl"] = {
            "path": str(candidates_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if candidates_path.is_relative_to(PROJECT_ROOT)
            else str(candidates_path),
            "sha256": sha256_file(candidates_path),
            "size_bytes": candidates_path.stat().st_size,
        }
    r001_manifest_file = r001_index_dir / "index_manifest.json"
    if r001_manifest_file.is_file():
        inputs_meta["r001_index_manifest.json"] = {
            "path": str(r001_manifest_file.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if r001_manifest_file.is_relative_to(PROJECT_ROOT)
            else str(r001_manifest_file),
            "sha256": sha256_file(r001_manifest_file),
            "size_bytes": r001_manifest_file.stat().st_size,
        }

    outputs_meta: Dict[str, Any] = {}
    for fname, fpath in (
        ("pilot50_cases.jsonl", cases_path),
        ("pilot50_blind_diagnostic.json", blind_path),
        ("api_ledger.jsonl", ledger_path),
    ):
        if fpath.is_file():
            outputs_meta[fname] = {
                "sha256": sha256_file(fpath),
                "size_bytes": fpath.stat().st_size,
            }

    ledger_summary = _summarize_api_ledger(ledger_path)
    init_clean = sum(1 for c in cases if c["provenance_audit"]["initial_audit"]["clean"])
    final_clean = sum(1 for c in cases if c["provenance_audit"]["final_audit"]["clean"])

    manifest: Dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "human_expert_confirmed": False,
        "human_legal_review_required": True,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "num_cases": len(cases),
        "cases_rejected_for_blind_correctness": 0,
        "e_fixed_status": e_fixed_status,
        "e_fixed_mode": e_fixed_mode,
        "r001_index_fingerprint": retriever.index_fingerprint,
        "r001_has_dense_index": bool(retriever.has_dense_index),
        "provenance_summary": {
            "initial_clean_count": init_clean,
            "initial_clean_rate": round(init_clean / len(cases), 4) if cases else 0.0,
            "final_clean_count": final_clean,
            "final_clean_rate": round(final_clean / len(cases), 4) if cases else 0.0,
        },
        "prompt_hashes": {
            "r002_prompts": build_r002_prompt_hashes(),
            "canonical_prompts": canonical_prompt_hashes(),
        },
        "inputs": inputs_meta,
        "outputs": outputs_meta,
        "api_ledger_summary": ledger_summary,
    }

    report_md = _render_r002_report(
        cases=cases,
        blind_diag=blind_diag,
        ledger_summary=ledger_summary,
        manifest=manifest,
    )
    report_path.write_text(report_md, encoding="utf-8", newline="\n")
    manifest["outputs"]["r002_report.md"] = {
        "sha256": sha256_file(report_path),
        "size_bytes": report_path.stat().st_size,
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest, manifest_path, report_path


# ---------------------------------------------------------------------------
# Public Pipeline Entrypoints (full build & 0-LLM-call E_fixed refresh)
# ---------------------------------------------------------------------------

def refresh_e_fixed_only(
    *,
    cases_path: Path,
    retriever: HybridRetriever,
    out_dir: Path,
    candidates_path: Optional[Path] = DEFAULT_CANDIDATES_PATH,
    r001_index_dir: Path = DEFAULT_R001_INDEX_DIR,
    top_k: int = 5,
    rerun_blind: bool = False,
    adjudicator: Optional[FrozenAdjudicator] = None,
    adjudicator_role: str = "judge",
    adjudicator_fallback_role: Optional[str] = "simulator_heldout",
    workers: int = 4,
) -> Dict[str, Any]:
    """Refresh ONLY `e_fixed_packet` on existing `pilot50_cases.jsonl` (0 construction LLM calls)."""
    if not cases_path.is_file():
        raise FileNotFoundError(f"Existing cases file not found: {cases_path}")

    cases: List[Dict[str, Any]] = []
    with cases_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))

    for case in cases:
        pkt = build_e_fixed_packet(
            retriever=retriever,
            c0_brief=case["c0_brief"],
            m_obs=case["m_obs"],
            top_k=top_k,
        )
        case["e_fixed_packet"] = pkt
        case["e_fixed_status"] = pkt["e_fixed_status"]
        case["e_fixed_mode"] = pkt["e_fixed_mode"]
        case["r001_index_fingerprint"] = pkt["r001_index_fingerprint"]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_cases_path = out_dir / "pilot50_cases.jsonl"
    _write_jsonl_atomic(out_cases_path, cases)

    ledger_path = out_dir / "api_ledger.jsonl"
    blind_path = out_dir / "pilot50_blind_diagnostic.json"
    blind_diag: Optional[Dict[str, Any]] = None

    if rerun_blind:
        if adjudicator is None:
            cache = ExactHashCache(out_dir / "checkpoints" / "r002_llm_cache.jsonl")
            client = CommercialLLMClient(ledger_path=ledger_path)
            adjudicator = FrozenAdjudicator(
                client=client,
                role=adjudicator_role,
                fallback_role=adjudicator_fallback_role,
                cache=cache,
            )
        blind_diag = run_blind_diagnostic(
            cases=cases,
            adjudicator=adjudicator,
            workers=workers,
            checkpoint_path=out_dir / "checkpoints" / "r002_blind_ckpt.jsonl",
        )
        _write_json_atomic(blind_path, blind_diag)
    elif blind_path.is_file():
        with blind_path.open("r", encoding="utf-8") as fh:
            blind_diag = json.load(fh)

    manifest, manifest_path, report_path = _build_and_write_manifest_and_report(
        cases=cases,
        blind_diag=blind_diag,
        out_dir=out_dir,
        candidates_path=candidates_path,
        r001_index_dir=r001_index_dir,
        retriever=retriever,
        ledger_path=ledger_path,
    )
    return {
        "cases": cases,
        "blind_diagnostic": blind_diag,
        "manifest": manifest,
        "cases_path": out_cases_path,
        "manifest_path": manifest_path,
        "report_path": report_path,
    }


def build_pilot50_pipeline(
    *,
    candidates: Optional[Sequence[Mapping[str, Any]]] = None,
    docs_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    candidates_path: Path = DEFAULT_CANDIDATES_PATH,
    r001_index_dir: Path = DEFAULT_R001_INDEX_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    llm_client: Optional[Any] = None,
    adjudicator: Optional[FrozenAdjudicator] = None,
    retriever: Optional[HybridRetriever] = None,
    construction_role: str = "simulator_plaintiff",
    adjudicator_role: str = "judge",
    adjudicator_fallback_role: Optional[str] = "simulator_heldout",
    max_output_tokens: int = 2200,
    top_k: int = 5,
    workers: int = 4,
    limit: Optional[int] = None,
    skip_blind: bool = False,
) -> Dict[str, Any]:
    """Run full R002 pilot dataset construction + zero-inquiry blind diagnostic."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cases_ckpt_path = ckpt_dir / "r002_cases_ckpt.jsonl"
    blind_ckpt_path = ckpt_dir / "r002_blind_ckpt.jsonl"
    llm_cache_path = ckpt_dir / "r002_llm_cache.jsonl"
    ledger_path = out_dir / "api_ledger.jsonl"

    if candidates is None:
        loaded_cands: List[Dict[str, Any]] = []
        with Path(candidates_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    loaded_cands.append(json.loads(line))
        candidates = loaded_cands
    cand_list = list(candidates)
    if limit is not None and limit > 0:
        cand_list = cand_list[:limit]

    if docs_by_id is None:
        all_docs, _, _ = load_all_qualified_documents()
        docs_by_id = {str(d["doc_id"]): d for d in all_docs}

    if retriever is None:
        retriever = HybridRetriever(
            index_dir=r001_index_dir,
            verify_manifest=True,
        )

    cache = ExactHashCache(llm_cache_path)
    if llm_client is None:
        llm_client = CommercialLLMClient(ledger_path=ledger_path)

    # Load resumable case construction checkpoints
    ckpt_cases: Dict[str, Dict[str, Any]] = {}
    if cases_ckpt_path.is_file():
        with cases_ckpt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("doc_id"):
                        ckpt_cases[str(rec["doc_id"])] = rec
                except Exception:
                    continue

    ckpt_lock = threading.Lock()
    built_by_doc: Dict[str, Dict[str, Any]] = {}

    def _build_one(cand: Mapping[str, Any]) -> Dict[str, Any]:
        did = str(cand["doc_id"])
        if did in ckpt_cases:
            existing = dict(ckpt_cases[did])
            # Always keep E_fixed synchronized with current retriever fingerprint/mode
            if (
                existing.get("r001_index_fingerprint") != retriever.index_fingerprint
                or existing.get("e_fixed_mode") != ("hybrid" if retriever.has_dense_index else "bm25")
            ):
                pkt = build_e_fixed_packet(retriever, existing["c0_brief"], existing["m_obs"], top_k=top_k)
                existing["e_fixed_packet"] = pkt
                existing["e_fixed_status"] = pkt["e_fixed_status"]
                existing["e_fixed_mode"] = pkt["e_fixed_mode"]
                existing["r001_index_fingerprint"] = pkt["r001_index_fingerprint"]
            return existing

        doc = docs_by_id.get(did)
        if doc is None:
            raise KeyError(f"Full judgment document not found for doc_id={did!r}")

        rec = construct_single_case(
            candidate=cand,
            doc=doc,
            llm_client=llm_client,
            retriever=retriever,
            cache=cache,
            construction_role=construction_role,
            max_output_tokens=max_output_tokens,
            top_k=top_k,
        )
        with ckpt_lock:
            with cases_ckpt_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    max_w = max(1, int(workers))
    if max_w == 1:
        for cand in cand_list:
            rec = _build_one(cand)
            built_by_doc[rec["doc_id"]] = rec
    else:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = {pool.submit(_build_one, cand): str(cand["doc_id"]) for cand in cand_list}
            for fut in as_completed(futs):
                rec = fut.result()
                built_by_doc[rec["doc_id"]] = rec

    # Preserve EXACT frozen candidate doc_id order!
    ordered_cases = [built_by_doc[str(c["doc_id"])] for c in cand_list]
    cases_out_path = out_dir / "pilot50_cases.jsonl"
    _write_jsonl_atomic(cases_out_path, ordered_cases)

    # Zero-Inquiry Blind Diagnostic (STRICTLY diagnostic — ZERO case rejection!)
    blind_diag: Optional[Dict[str, Any]] = None
    blind_out_path = out_dir / "pilot50_blind_diagnostic.json"
    if not skip_blind:
        if adjudicator is None:
            adjudicator = FrozenAdjudicator(
                client=llm_client,
                role=adjudicator_role,
                fallback_role=adjudicator_fallback_role,
                cache=cache,
            )
        blind_diag = run_blind_diagnostic(
            cases=ordered_cases,
            adjudicator=adjudicator,
            workers=max_w,
            checkpoint_path=blind_ckpt_path,
        )
        _write_json_atomic(blind_out_path, blind_diag)

    # Ensure api_ledger.jsonl exists even in offline mock/cache-hit runs
    if not ledger_path.exists():
        ledger_path.write_text("", encoding="utf-8")

    manifest, manifest_path, report_path = _build_and_write_manifest_and_report(
        cases=ordered_cases,
        blind_diag=blind_diag,
        out_dir=out_dir,
        candidates_path=candidates_path if Path(candidates_path).is_file() else None,
        r001_index_dir=r001_index_dir,
        retriever=retriever,
        ledger_path=ledger_path,
    )

    return {
        "cases": ordered_cases,
        "blind_diagnostic": blind_diag,
        "manifest": manifest,
        "cases_path": cases_out_path,
        "blind_path": blind_out_path,
        "manifest_path": manifest_path,
        "report_path": report_path,
        "ledger_path": ledger_path,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build FMOC-AWR R002 50-case provenance-filtered pilot split & zero-inquiry blind diagnostic."
    )
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES_PATH)
    parser.add_argument("--r001-index-dir", type=Path, default=DEFAULT_R001_INDEX_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases for smoke tests.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k provisions for E_fixed(c_0, m_obs).")
    parser.add_argument("--construction-role", type=str, default="simulator_plaintiff")
    parser.add_argument("--adjudicator-role", type=str, default="judge")
    parser.add_argument("--adjudicator-fallback-role", type=str, default="simulator_heldout")
    parser.add_argument("--max-output-tokens", type=int, default=2200)
    parser.add_argument("--skip-blind", action="store_true", help="Skip zero-inquiry blind diagnostic.")
    parser.add_argument(
        "--refresh-e-fixed-only",
        action="store_true",
        help="0-LLM-call mode: reload pilot50_cases.jsonl and regenerate ONLY e_fixed_packet with current R001 index.",
    )
    parser.add_argument(
        "--rerun-blind",
        action="store_true",
        help="Used with --refresh-e-fixed-only to also re-run zero-inquiry blind diagnostic on updated E_fixed.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.refresh_e_fixed_only:
        retriever = HybridRetriever(index_dir=args.r001_index_dir, verify_manifest=True)
        res = refresh_e_fixed_only(
            cases_path=args.out_dir / "pilot50_cases.jsonl",
            retriever=retriever,
            out_dir=args.out_dir,
            candidates_path=args.candidates,
            r001_index_dir=args.r001_index_dir,
            top_k=args.top_k,
            rerun_blind=args.rerun_blind,
            adjudicator_role=args.adjudicator_role,
            adjudicator_fallback_role=args.adjudicator_fallback_role or None,
            workers=args.workers,
        )
        print(
            f"[R002 refresh-e-fixed-only] cases={len(res['cases'])} "
            f"status={res['manifest']['e_fixed_status']} mode={res['manifest']['e_fixed_mode']} "
            f"report={res['report_path']}"
        )
        return 0

    res = build_pilot50_pipeline(
        candidates_path=args.candidates,
        r001_index_dir=args.r001_index_dir,
        out_dir=args.out_dir,
        construction_role=args.construction_role,
        adjudicator_role=args.adjudicator_role,
        adjudicator_fallback_role=args.adjudicator_fallback_role or None,
        max_output_tokens=args.max_output_tokens,
        top_k=args.top_k,
        workers=args.workers,
        limit=args.limit,
        skip_blind=args.skip_blind,
    )
    prov = res["manifest"]["provenance_summary"]
    blind = res.get("blind_diagnostic") or {}
    ov = (blind.get("overall_metrics") or {})
    print(
        f"[R002 complete] cases={len(res['cases'])} "
        f"clean={prov['final_clean_count']}/{len(res['cases'])} ({prov['final_clean_rate']*100:.1f}%) "
        f"e_fixed={res['manifest']['e_fixed_status']} "
        f"blind_acc={ov.get('accuracy', 0.0)*100:.2f}% blind_f1={ov.get('macro_f1', 0.0)*100:.2f}% "
        f"report={res['report_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
