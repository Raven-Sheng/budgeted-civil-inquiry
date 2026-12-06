"""Dual-model independent legal judgment auditor and Model-3 disagreement arbitrator.

Uses ONLY the pre-configured commercial API roles in `experiments/configs/commercial_api.json`
without modifying any API configuration or secret key:
- Model 1 (Primary Extractor & Auditor): role `simulator_plaintiff` (DeepSeek)
- Model 2 (Independent Blind Reviewer):  role `simulator_heldout`   (Qwen)
- Model 3 (Evidence-Bounded Arbitrator): role `judge`               (MiniMax, disagreements only)
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from commercial_api import CommercialAPI, CommercialAPIError  # noqa: E402

from .deterministic_checks import quote_in_source, verify_extraction_grounding
from .schema import (
    CRITICAL_DIFF_FIELDS,
    assert_non_expert_governance,
    extract_critical_summary,
    governance_block,
    normalize_model_extraction,
)

MODEL1_ROLE = "simulator_plaintiff"  # DeepSeek (temperature=0, thinking disabled)
MODEL2_ROLE = "simulator_heldout"    # Qwen     (temperature=0, enable_thinking=false)
MODEL3_ROLE = "judge"                # MiniMax  (reasoning_effort=medium, disagreements only)

EXTRACTION_SYSTEM_PROMPT = """你是一名严谨的中国民事裁判文书结构化信息抽取与合规预审助手。
你的任务是仅依据给定判决书原文逐案提取关键法律与事实要素，为后续人工法律专家终审准备结构化底稿。

必须严格遵守以下硬性原则（违反即判定审核失败）：
1. 【严禁猜测】只能抽取判决书正文明确写明的信息。正文未写明、被截断、存在矛盾或无法判断的字段，必须填 null 或 "insufficient_evidence" / "unclear"，并将 has_insufficient_evidence 设为 true。严禁根据案号年份推测判决日期或事实发生时间，严禁根据《民法典时间效力若干规定》自动推定适用民法典实体条文。
2. 【逐字原文证据】几乎每个抽取项都必须附带直接从判决书原文复制的 verbatim_quote（20–120 字为宜，必须逐字一致，不要改写、不要编造）。
3. 【精准区分核心事实时间与程序/背景时间】
   - 必须把核心实体法律事实时间（如事故发生、借款/转账、合同签订/履行/违约/到期、解除/离职、欠租/腾退、保证代偿）与纯粹程序时间（如2021年起诉/立案/开庭/送达/申请仲裁/财产保全/鉴定报告日期）以及背景日期（如出生日期、公司成立日期、法律修正日期）严格分开！
   - fact_time_category 判定规则（仅看核心实体法律事实，不看单纯起诉/开庭日期）：
     * "post_2021_strict"：全部核心实体法律事实均明确发生于 2021-01-01 及以后。
     * "cross_2021_continuing"：核心实体法律事实始于 2021-01-01 之前，但合同履行、违约、欠薪/在职解除、租赁占有、借款还款/到期、保证代偿、损害持续等实质法律事实明确延续或发生至 2021-01-01 及以后（仅起诉/审理在2021年不算跨时点！）。
     * "pre_2021_only"：全部核心实体法律事实均发生于 2021-01-01 之前（即使起诉、开庭、判决或计算利息“至实际清偿之日止”在2021年，若无2021年发生的实质新事实或具体延续节点，仍为 pre_2021_only）。
     * "insufficient_evidence"：原文缺少关键事实时间或时间信息残缺/矛盾，无法确定。
   - 若 fact_time_category == "cross_2021_continuing"，则 is_cross_timepoint 必须为 true。
4. 【精准提取法院实际援引的实体法】
   - 只将法院在“本院认为”中作为裁判依据实际援引的实体法（含法律、行政法规、司法解释）放入 cited_substantive_laws.items；将《民事诉讼法》《民事诉讼证据若干规定》《诉讼费用交纳办法》等纯粹程序法放入 cited_procedural_laws。
   - 严禁把《中华人民共和国劳动合同法》误判为旧《合同法》！《劳动法》《劳动合同法》《道路交通安全法》《保险法》均属于现行有效单行法（current_special_law）。
   - 已废止旧法（repealed_old_law / repealed_old_interpretation）包括：《合同法》《担保法》《侵权责任法》《物权法》《民法通则》《民法总则》《婚姻法》《继承法》及其废止旧司法解释。只要法院在“本院认为”中作为依据援引了旧法，has_old_law_citation 必须为 true；若同时援引旧法与民法典，has_mixed_old_and_new_law 必须为 true。
   - 若“本院认为”只援引了程序法而未援引具体实体法条，或法律适用含混不清，则 is_substantive_law_clear 必须为 false，has_insufficient_evidence 设为 true。
5. 【严格核查程序缺陷与案由】
   - 若判决书出现《民事诉讼法》第一百四十四条、被告未到庭/缺席判决/未作答辩、实为裁定书/调解书、或缺失实质答辩，has_procedural_defect 必须为 true。
   - 核对输入给定的 assigned_cause_key 是否与判决书实际审理案由一致，不一致则 assigned_cause_matches_text 设为 false。
6. 【输出格式】仅输出一个合法 JSON 对象，不要输出任何额外说明文字或 Markdown 之外的文本。"""

EXTRACTION_USER_TEMPLATE = """请严格按照系统指令审核以下判决书并仅输出 JSON：

元信息（仅供参考核对，不得替代原文证据）：
- doc_id: {doc_id}
- assigned_cause_key: {cause_key} ({cause_raw})

输出 JSON 必须严格包含以下键名与类型：
{{
  "judgment_date": {{
    "iso_date": "YYYY-MM-DD 或 null（仅从裁判人员署名落款日期提取，严禁从案号推断）",
    "raw_text": "落款原始日期字符串或 null",
    "source": "judicial_signature | other_text | missing",
    "verbatim_quote": "包含审判员/审判长署名与落款日期的原文逐字片段，或 null"
  }},
  "key_fact_dates": {{
    "events": [
      {{
        "date_text": "原文日期或期间",
        "iso_start": "YYYY-MM-DD 或 YYYY-MM 或 YYYY 或 null",
        "iso_end": "YYYY-MM-DD 或 YYYY-MM 或 YYYY 或 null",
        "event_summary": "简明事实描述",
        "event_role": "core_substantive | continuing_performance_or_breach | procedural_or_litigation | background_context",
        "verbatim_quote": "原文逐字片段"
      }}
    ],
    "earliest_core_fact_date": "最早核心实体事实日期（YYYY-MM-DD/YYYY-MM/YYYY/null，排除程序与出生等背景日期）",
    "latest_core_fact_date": "最晚核心实体事实日期（YYYY-MM-DD/YYYY-MM/YYYY/null，排除单纯起诉/立案/开庭/判决日期）",
    "fact_time_category": "post_2021_strict | cross_2021_continuing | pre_2021_only | insufficient_evidence",
    "time_assessment_basis": "1-2句仅依据原文日期的判定说明"
  }},
  "cited_substantive_laws": {{
    "items": [
      {{
        "law_name": "法院在本院认为中实际援引的实体法名称",
        "articles": ["具体条文号，如 第五百零九条第一款"],
        "law_status": "current_civil_code | current_special_law | current_judicial_interpretation | temporal_validity_interpretation | repealed_old_law | repealed_old_interpretation | unclear",
        "verbatim_quote": "本院认为中援引该法条的原文逐字片段"
      }}
    ],
    "cited_procedural_laws": ["法院援引的程序法及条文列表"],
    "has_old_law_citation": false,
    "has_mixed_old_and_new_law": false,
    "has_temporal_interpretation": false,
    "is_substantive_law_clear": true,
    "law_clarity_note": "简明说明法律适用是否明确"
  }},
  "disputed_issues": [
    {{
      "issue": "本案核心争议焦点（简洁明确）",
      "verbatim_quote": "证明该争议焦点的原文逐字片段"
    }}
  ],
  "party_claims": {{
    "plaintiff_claims_summary": "原告核心诉讼请求与事实理由摘要",
    "plaintiff_claims_list": ["原告诉请1", "原告诉请2"],
    "plaintiff_verbatim_quote": "原告诉称/诉讼请求原文逐字片段",
    "defendant_defense_summary": "被告核心答辩意见摘要（若无答辩填 null）",
    "defendant_defense_points": ["被告答辩要点1"],
    "defendant_verbatim_quote": "被告辩称原文逐字片段（若无填 null）"
  }},
  "verdict_result": {{
    "outcome_label": "supported | partially_supported | dismissed | unclear",
    "holding_items": ["判决主文第1项摘要", "判决主文第2项摘要"],
    "verdict_summary": "裁判结果总括",
    "verbatim_quote": "判决如下后的主文原文逐字片段"
  }},
  "quality_and_risk_flags": {{
    "assigned_cause_matches_text": true,
    "actual_cause_in_text": "判决书载明的实际案由",
    "has_procedural_defect": false,
    "procedural_defect_detail": "如缺席判决/民诉法144条/案由不符等具体说明，无则 null",
    "has_insufficient_evidence": false,
    "insufficient_evidence_reasons": [],
    "is_cross_timepoint": false,
    "non_guessing_uncertainty_notes": ["需交由法律专家人工复核的存疑点，无则空数组"]
  }}
}}

【判决书原文开始】
{full_text}
【判决书原文结束】"""

ARBITRATION_SYSTEM_PROMPT = """你是一名严格遵循文本证据的中国民事裁判文书分歧仲裁审核员（第三独立模型）。
你收到一篇完整判决书原文，以及两位独立预审模型（Model 1 与 Model 2）和确定性规则检查之间存在的分歧列表。

仲裁硬性原则：
1. 【证据优先，严禁猜测】只能依据判决书原文中明确写出的字句进行裁决，必须给出逐字一致的原文证据（arbitration_verbatim_quotes）。
2. 【存疑即标记未解决】如果原文确实存在歧义、缺失关键日期、法律适用表述模糊或证据不足，必须将 resolution_status 设为 "unresolved_ambiguous"，绝不可为了凑数而强行猜出一个结论！
3. 【严格时间口径】单纯在 2021 年起诉、立案、送达、开庭、申请保全、委托鉴定或套话式“计算至实际清偿之日止”不构成 2021 年实体核心事实；只有合同履行、欠薪/解除、违约/到期、借款/还款、交通事故、租期占有、保证代偿等实体法律事实本身发生在 2021-01-01 及以后，才属于 post_2021_strict 或 cross_2021_continuing。
4. 【严格旧法与缺席红线】《劳动合同法》不是旧《合同法》；若法院“本院认为”确实援引《合同法》《担保法》《侵权责任法》《物权法》《民法通则》等旧法作为裁判依据，has_old_law_citation 必须为 true；若援引《民事诉讼法》第一百四十四条或写明被告未到庭/缺席判决，has_procedural_defect 必须为 true。
5. 【输出格式】仅输出一个合法 JSON 对象。"""

ARBITRATION_USER_TEMPLATE = """请针对以下分歧字段依据判决书原文进行独立仲裁，仅输出 JSON：

案号与元数据：
- doc_id: {doc_id}
- assigned_cause_key: {cause_key} ({cause_raw})

分歧详情（Model 1 vs Model 2 vs 确定性规则）：
{conflict_json}

输出 JSON 必须严格包含以下键名：
{{
  "resolution_status": "resolved_by_text_evidence | unresolved_ambiguous",
  "preferred_base_model": "model1 | model2 | neither",
  "resolved_fields": {{
    "judgment_date_iso": "YYYY-MM-DD 或 null",
    "earliest_core_fact_date": "YYYY-MM-DD/YYYY-MM/YYYY 或 null",
    "latest_core_fact_date": "YYYY-MM-DD/YYYY-MM/YYYY 或 null",
    "fact_time_category": "post_2021_strict | cross_2021_continuing | pre_2021_only | insufficient_evidence",
    "is_cross_timepoint": false,
    "has_old_law_citation": false,
    "has_mixed_old_and_new_law": false,
    "is_substantive_law_clear": true,
    "has_insufficient_evidence": false,
    "has_procedural_defect": false,
    "assigned_cause_matches_text": true,
    "verdict_outcome_label": "supported | partially_supported | dismissed | unclear"
  }},
  "arbitration_rationale": "逐项针对分歧字段的简明原文论证",
  "arbitration_verbatim_quotes": ["直接复制自原文的关键证据片段1", "片段2"],
  "uncertainty_notes": ["仍需法律专家人工核验的风险点"]
}}

【判决书原文开始】
{full_text}
【判决书原文结束】"""


def prompt_bundle_hashes() -> Dict[str, str]:
    """Deterministic SHA-256 hashes of all prompt templates for freeze reproducibility."""
    return {
        "extraction_system_sha256": hashlib.sha256(EXTRACTION_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "extraction_user_sha256": hashlib.sha256(EXTRACTION_USER_TEMPLATE.encode("utf-8")).hexdigest(),
        "arbitration_system_sha256": hashlib.sha256(ARBITRATION_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "arbitration_user_sha256": hashlib.sha256(ARBITRATION_USER_TEMPLATE.encode("utf-8")).hexdigest(),
    }


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from LLM text output, stripping optional Markdown fences."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

    start = cleaned.find("{")
    if start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start: end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM response did not contain a valid JSON object.")


def _call_json_with_retry(
    api: CommercialAPI,
    role: str,
    messages: List[Dict[str, str]],
    *,
    max_output_tokens: int,
    max_retries: int = 3,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Invoke a configured commercial API role and parse JSON with bounded backoff."""
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            comp = api.complete(role, messages, max_output_tokens=max_output_tokens)
            parsed = extract_json_object(comp.text)
            meta = {
                "role": comp.role,
                "provider": comp.provider,
                "requested_model": comp.requested_model,
                "response_model": comp.response_model,
                "completion_id": comp.completion_id,
                "usage": comp.usage,
                "attempts": attempt,
            }
            return parsed, meta
        except (CommercialAPIError, ValueError) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 6.0))
    raise RuntimeError(f"{role} failed after {max_retries} attempts: {last_err}")


def detect_disagreements(
    m1: Dict[str, Any],
    m1_grounding: Dict[str, Any],
    m2: Dict[str, Any],
    m2_grounding: Dict[str, Any],
    det: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Compare Model 1, Model 2, and deterministic checks across all critical audit gates."""
    c1 = extract_critical_summary(m1)
    c2 = extract_critical_summary(m2)
    conflicts: List[Dict[str, Any]] = []

    for field in CRITICAL_DIFF_FIELDS:
        v1, v2 = c1[field], c2[field]
        if v1 != v2:
            conflicts.append({
                "field": field,
                "conflict_type": "model1_vs_model2",
                "model1_value": v1,
                "model2_value": v2,
                "deterministic_reference": _det_ref_for_field(field, det),
            })

    # Deterministic cross-checks even when Model 1 == Model 2
    conflict_fields = {c["field"] for c in conflicts}

    det_iso = det["signature_date"]["iso_date"]
    if det_iso and (c1["judgment_date_iso"] != det_iso or c2["judgment_date_iso"] != det_iso):
        if "judgment_date_iso" not in conflict_fields:
            conflicts.append({
                "field": "judgment_date_iso",
                "conflict_type": "models_vs_deterministic_signature_date",
                "model1_value": c1["judgment_date_iso"],
                "model2_value": c2["judgment_date_iso"],
                "deterministic_reference": det_iso,
            })

    det_old = det["reasoning_laws"]["has_old_law_in_reasoning"]
    if det_old and (not c1["has_old_law_citation"] or not c2["has_old_law_citation"]):
        if "has_old_law_citation" not in conflict_fields:
            conflicts.append({
                "field": "has_old_law_citation",
                "conflict_type": "models_vs_deterministic_old_law_regex",
                "model1_value": c1["has_old_law_citation"],
                "model2_value": c2["has_old_law_citation"],
                "deterministic_reference": det["reasoning_laws"]["repealed_old_law_hits"],
            })

    det_default = det["has_hidden_default_defect"]
    if det_default and (not c1["has_procedural_defect"] or not c2["has_procedural_defect"]):
        if "has_procedural_defect" not in conflict_fields:
            conflicts.append({
                "field": "has_procedural_defect",
                "conflict_type": "models_vs_deterministic_default_regex",
                "model1_value": c1["has_procedural_defect"],
                "model2_value": c2["has_procedural_defect"],
                "deterministic_reference": det["hidden_default_hits"],
            })

    det_proc_only = det["reasoning_laws"]["is_procedural_only_reasoning"]
    if det_proc_only and (c1["is_substantive_law_clear"] or c2["is_substantive_law_clear"]):
        if "is_substantive_law_clear" not in conflict_fields:
            conflicts.append({
                "field": "is_substantive_law_clear",
                "conflict_type": "models_vs_deterministic_procedural_only",
                "model1_value": c1["is_substantive_law_clear"],
                "model2_value": c2["is_substantive_law_clear"],
                "deterministic_reference": "is_procedural_only_reasoning=True",
            })

    if not m1_grounding["critical_quotes_all_matched"] or not m2_grounding["critical_quotes_all_matched"]:
        conflicts.append({
            "field": "verbatim_quote_grounding",
            "conflict_type": "critical_quote_verification_failed",
            "model1_value": m1_grounding["critical_failed_fields"],
            "model2_value": m2_grounding["critical_failed_fields"],
            "deterministic_reference": "all_critical_quotes_must_match_source_text",
        })

    return conflicts


def _det_ref_for_field(field: str, det: Dict[str, Any]) -> Any:
    if field == "judgment_date_iso":
        return det["signature_date"]["iso_date"]
    if field == "has_old_law_citation":
        return det["reasoning_laws"]["repealed_old_law_hits"]
    if field == "has_procedural_defect":
        return det["hidden_default_hits"]
    if field == "is_substantive_law_clear":
        return {
            "has_current_substantive_law": det["reasoning_laws"]["has_current_substantive_law"],
            "is_procedural_only_reasoning": det["reasoning_laws"]["is_procedural_only_reasoning"],
        }
    if field in ("fact_time_category", "is_cross_timepoint"):
        return {
            "rough_year_bucket": det["court_facts_dates"]["rough_year_bucket"],
            "min_year": det["court_facts_dates"]["non_background_min_year"],
            "max_year": det["court_facts_dates"]["non_background_max_year"],
        }
    return None


def classify_final_tier_and_exclusions(
    reconciled: Dict[str, Any],
    disagreement_status: str,
    critical_grounding_ok: bool,
) -> Tuple[str, List[str]]:
    """Assign final tier (P1/P2/P3/EXCLUDED) and explicit machine-readable exclusion codes."""
    excl: List[str] = []

    if disagreement_status == "audit_execution_error":
        excl.append("audit_execution_error")
    elif disagreement_status == "unresolved_escalated_to_human":
        excl.append("unresolved_model_disagreement_escalated_to_human")

    jdate = reconciled["judgment_date"]["iso_date"]
    if not jdate:
        excl.append("judgment_date_missing_or_unverified")
    elif jdate < "2021-01-01":
        excl.append("judgment_date_before_2021")

    laws = reconciled["cited_substantive_laws"]
    if laws["has_old_law_citation"]:
        excl.append("repealed_old_law_cited")
    if laws["has_mixed_old_and_new_law"]:
        excl.append("mixed_old_and_new_law_cited")
    if not laws["is_substantive_law_clear"]:
        excl.append("substantive_law_unclear_or_procedural_only")

    flags = reconciled["quality_and_risk_flags"]
    kfacts = reconciled["key_fact_dates"]
    if flags["has_insufficient_evidence"] or kfacts["fact_time_category"] == "insufficient_evidence":
        excl.append("insufficient_evidence")
    if flags["has_procedural_defect"]:
        excl.append("procedural_defect_or_default_judgment")
    if not flags["assigned_cause_matches_text"]:
        excl.append("cause_mismatch_with_judgment_text")
    if reconciled["verdict_result"]["outcome_label"] == "unclear":
        excl.append("verdict_outcome_unclear")
    if not critical_grounding_ok:
        excl.append("critical_verbatim_quote_grounding_failed")

    if excl:
        return "EXCLUDED", excl

    fcat = kfacts["fact_time_category"]
    is_cross = bool(flags["is_cross_timepoint"]) or (fcat == "cross_2021_continuing")
    if fcat == "post_2021_strict" and not is_cross:
        return "P1_STRICT_2021_CLEAR_LAW", []
    if fcat == "cross_2021_continuing" or is_cross:
        return "P2_CROSS_2021_CLEAR_CURRENT_LAW", []
    if fcat == "pre_2021_only":
        return "P3_PRE_2021_CURRENT_LAW_FALLBACK", []
    return "EXCLUDED", ["insufficient_evidence"]


def reconcile_extractions(
    doc: Dict[str, Any],
    det: Dict[str, Any],
    m1: Dict[str, Any],
    m1_grounding: Dict[str, Any],
    m2: Dict[str, Any],
    m2_grounding: Dict[str, Any],
    conflicts: List[Dict[str, Any]],
    arb: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Reconcile Model 1, Model 2, Deterministic Checks, and optional Model 3 Arbitration."""
    full_text = doc["full_text"]

    # Choose base extraction with higher verified quote grounding rate
    base_choice = "model1"
    if m2_grounding["grounding_rate"] > m1_grounding["grounding_rate"]:
        base_choice = "model2"
    if arb and arb.get("preferred_base_model") in ("model1", "model2"):
        pref = arb["preferred_base_model"]
        pref_g = m1_grounding if pref == "model1" else m2_grounding
        if pref_g["grounding_rate"] >= 0.5:
            base_choice = pref

    base = json.loads(json.dumps(m1 if base_choice == "model1" else m2, ensure_ascii=False))
    other = m2 if base_choice == "model1" else m1
    base_grounding = m1_grounding if base_choice == "model1" else m2_grounding

    # Determine disagreement resolution status conservatively (never guess!)
    if not conflicts:
        disagreement_status = "unanimous_consensus"
        arb_grounding = None
        critical_grounding_ok = (
            m1_grounding["critical_quotes_all_matched"]
            and m2_grounding["critical_quotes_all_matched"]
        )
    else:
        if not arb:
            disagreement_status = "unresolved_escalated_to_human"
            arb_grounding = None
            critical_grounding_ok = False
        else:
            arb_quotes = arb.get("arbitration_verbatim_quotes") or []
            matched_arb_quotes = [
                q for q in arb_quotes if isinstance(q, str) and quote_in_source(q, full_text)[0]
            ]
            arb_grounding = {
                "total_quotes": len(arb_quotes),
                "matched_quotes": len(matched_arb_quotes),
                "all_matched": len(arb_quotes) > 0 and len(matched_arb_quotes) == len(arb_quotes),
            }
            res_status = arb.get("resolution_status")
            rfields = arb.get("resolved_fields") if isinstance(arb.get("resolved_fields"), dict) else {}

            # Check for 3-way split on key semantic categorical fields
            c1 = extract_critical_summary(m1)
            c2 = extract_critical_summary(m2)
            three_way_split = False
            for k in ("fact_time_category", "has_old_law_citation", "is_substantive_law_clear"):
                if k in rfields and rfields[k] not in (c1[k], c2[k]):
                    # Allow only if deterministic check explicitly supports Model 3's value
                    det_supports = (
                        (k == "has_old_law_citation" and rfields[k] is True and det["reasoning_laws"]["has_old_law_in_reasoning"])
                        or (k == "is_substantive_law_clear" and rfields[k] is False and det["reasoning_laws"]["is_procedural_only_reasoning"])
                    )
                    if not det_supports:
                        three_way_split = True

            if (
                res_status != "resolved_by_text_evidence"
                or len(matched_arb_quotes) == 0
                or three_way_split
            ):
                disagreement_status = "unresolved_escalated_to_human"
                critical_grounding_ok = False
            else:
                disagreement_status = "resolved_by_model3_with_evidence"
                # Apply Model 3 resolved critical fields onto reconciled copy
                if "judgment_date_iso" in rfields:
                    base["judgment_date"]["iso_date"] = rfields["judgment_date_iso"]
                if "earliest_core_fact_date" in rfields and rfields["earliest_core_fact_date"]:
                    base["key_fact_dates"]["earliest_core_fact_date"] = rfields["earliest_core_fact_date"]
                if "latest_core_fact_date" in rfields and rfields["latest_core_fact_date"]:
                    base["key_fact_dates"]["latest_core_fact_date"] = rfields["latest_core_fact_date"]
                if rfields.get("fact_time_category") in (
                    "post_2021_strict", "cross_2021_continuing", "pre_2021_only", "insufficient_evidence"
                ):
                    base["key_fact_dates"]["fact_time_category"] = rfields["fact_time_category"]
                if "is_cross_timepoint" in rfields:
                    base["quality_and_risk_flags"]["is_cross_timepoint"] = bool(
                        rfields["is_cross_timepoint"]
                    )
                if "has_old_law_citation" in rfields:
                    base["cited_substantive_laws"]["has_old_law_citation"] = bool(
                        rfields["has_old_law_citation"]
                    )
                if "has_mixed_old_and_new_law" in rfields:
                    base["cited_substantive_laws"]["has_mixed_old_and_new_law"] = bool(
                        rfields["has_mixed_old_and_new_law"]
                    )
                if "is_substantive_law_clear" in rfields:
                    base["cited_substantive_laws"]["is_substantive_law_clear"] = bool(
                        rfields["is_substantive_law_clear"]
                    )
                if "has_insufficient_evidence" in rfields:
                    base["quality_and_risk_flags"]["has_insufficient_evidence"] = bool(
                        rfields["has_insufficient_evidence"]
                    )
                if "has_procedural_defect" in rfields:
                    base["quality_and_risk_flags"]["has_procedural_defect"] = bool(
                        rfields["has_procedural_defect"]
                    )
                if "assigned_cause_matches_text" in rfields:
                    base["quality_and_risk_flags"]["assigned_cause_matches_text"] = bool(
                        rfields["assigned_cause_matches_text"]
                    )
                if rfields.get("verdict_outcome_label") in (
                    "supported", "partially_supported", "dismissed", "unclear"
                ):
                    base["verdict_result"]["outcome_label"] = rfields["verdict_outcome_label"]

                # Synchronize cross-timepoint boolean with fact_time_category
                if base["key_fact_dates"]["fact_time_category"] == "cross_2021_continuing":
                    base["quality_and_risk_flags"]["is_cross_timepoint"] = True

                # Merge arbitration uncertainty notes
                for note in arb.get("uncertainty_notes") or []:
                    if note and note not in base["quality_and_risk_flags"]["non_guessing_uncertainty_notes"]:
                        base["quality_and_risk_flags"]["non_guessing_uncertainty_notes"].append(note)

                # Deterministic hard veto: explicit Art. 144 / absent-defendant wording cannot be silently cleared
                if det["has_hidden_default_defect"] and not base["quality_and_risk_flags"]["has_procedural_defect"]:
                    base["quality_and_risk_flags"]["has_procedural_defect"] = True
                    base["quality_and_risk_flags"]["procedural_defect_detail"] = (
                        f"Deterministic hard guardrail triggered: {det['hidden_default_hits']}"
                    )

                # Critical quote grounding satisfied if either base model OR arbitration quotes verified
                critical_grounding_ok = (
                    base_grounding["critical_quotes_all_matched"]
                    or (m1_grounding["critical_quotes_all_matched"] or m2_grounding["critical_quotes_all_matched"])
                    or len(matched_arb_quotes) > 0
                )

    # Also enforce deterministic signature date if missing from base but verified deterministically
    if not base["judgment_date"]["iso_date"] and det["signature_date"]["iso_date"] and not conflicts:
        base["judgment_date"] = dict(det["signature_date"])

    # Merge non-guessing uncertainty notes from both models so zero human warnings are lost
    for note in other["quality_and_risk_flags"]["non_guessing_uncertainty_notes"]:
        if note not in base["quality_and_risk_flags"]["non_guessing_uncertainty_notes"]:
            base["quality_and_risk_flags"]["non_guessing_uncertainty_notes"].append(note)

    # Build consolidated verbatim evidence bundle
    verbatim_evidence = {
        "judgment_date_quote": base["judgment_date"]["verbatim_quote"] or det["signature_date"]["verbatim_quote"],
        "key_fact_date_quotes": [
            {"date_text": ev["date_text"], "event_role": ev["event_role"], "quote": ev["verbatim_quote"]}
            for ev in base["key_fact_dates"]["events"] if ev.get("verbatim_quote")
        ],
        "substantive_law_quotes": [
            {"law_name": lw["law_name"], "articles": lw["articles"], "quote": lw["verbatim_quote"]}
            for lw in base["cited_substantive_laws"]["items"] if lw.get("verbatim_quote")
        ],
        "disputed_issue_quotes": [
            {"issue": iss["issue"], "quote": iss["verbatim_quote"]}
            for iss in base["disputed_issues"] if iss.get("verbatim_quote")
        ],
        "plaintiff_claims_quote": base["party_claims"]["plaintiff_verbatim_quote"],
        "defendant_defense_quote": base["party_claims"]["defendant_verbatim_quote"],
        "verdict_result_quote": base["verdict_result"]["verbatim_quote"],
        "arbitration_quotes": (arb.get("arbitration_verbatim_quotes") or []) if arb else [],
    }

    final_tier, exclusion_codes = classify_final_tier_and_exclusions(
        base, disagreement_status, critical_grounding_ok
    )

    is_cross = bool(base["quality_and_risk_flags"]["is_cross_timepoint"]) or (
        base["key_fact_dates"]["fact_time_category"] == "cross_2021_continuing"
    )
    is_pre_2021 = base["key_fact_dates"]["fact_time_category"] == "pre_2021_only"
    is_strict_2021 = (
        base["key_fact_dates"]["fact_time_category"] == "post_2021_strict" and not is_cross
    )

    reconciled_grounding = verify_extraction_grounding(base, full_text)
    gov = governance_block()
    record = {
        **gov,
        "doc_id": doc["doc_id"],
        "case_no": doc["case_no"],
        "cause_key": doc["cause_key"],
        "cause_raw": doc.get("cause_raw"),
        "full_text_sha256": det["full_text_sha256"],
        "preferred_base_model": base_choice,
        "disagreement_status": disagreement_status,
        "disagreement_occurred": len(conflicts) > 0,
        "conflict_fields": [c["field"] for c in conflicts],
        "conflicts": conflicts,
        "final_tier": final_tier,
        "exclusion_codes": exclusion_codes,
        "flags": {
            "is_facts_strictly_2021_plus": is_strict_2021,
            "is_cross_timepoint": is_cross,
            "is_pre_2021_facts_only": is_pre_2021,
            "has_old_law_citation": bool(base["cited_substantive_laws"]["has_old_law_citation"]),
            "has_mixed_old_and_new_law": bool(base["cited_substantive_laws"]["has_mixed_old_and_new_law"]),
            "has_temporal_interpretation": bool(base["cited_substantive_laws"]["has_temporal_interpretation"]),
            "is_substantive_law_clear": bool(base["cited_substantive_laws"]["is_substantive_law_clear"]),
            "has_insufficient_evidence": bool(base["quality_and_risk_flags"]["has_insufficient_evidence"]),
            "has_procedural_defect": bool(base["quality_and_risk_flags"]["has_procedural_defect"]),
            "assigned_cause_matches_text": bool(base["quality_and_risk_flags"]["assigned_cause_matches_text"]),
            "requires_time_effect_human_check": bool(is_cross or is_pre_2021 or base["cited_substantive_laws"]["has_temporal_interpretation"]),
            "human_legal_review_priority": (
                "high" if (len(conflicts) > 0 or is_cross or base["quality_and_risk_flags"]["non_guessing_uncertainty_notes"]) else "standard"
            ),
        },
        "extracted": base,
        "verbatim_evidence": verbatim_evidence,
        "reconciled_grounding": reconciled_grounding,
        "arbitration_summary": (
            {
                "resolution_status": arb.get("resolution_status"),
                "preferred_base_model": arb.get("preferred_base_model"),
                "arbitration_rationale": arb.get("arbitration_rationale"),
                "arbitration_grounding": arb_grounding,
            }
            if arb
            else None
        ),
    }
    assert_non_expert_governance(record)
    return record


def audit_single_case(
    api: CommercialAPI,
    doc: Dict[str, Any],
    queue_row: Dict[str, Any],
) -> Dict[str, Any]:
    """Run independent blind Model 1 + Model 2 audit, diffing, and conditional Model 3 arbitration."""
    det = queue_row["deterministic_checks"]
    user_msg = EXTRACTION_USER_TEMPLATE.format(
        doc_id=doc["doc_id"],
        cause_key=doc["cause_key"],
        cause_raw=doc.get("cause_raw") or doc["cause_key"],
        full_text=doc["full_text"],
    )
    messages = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    started = time.time()
    try:
        # Blind parallel execution of Model 1 (DeepSeek) and Model 2 (Qwen) on the same case
        with ThreadPoolExecutor(max_workers=2) as pair_pool:
            fut1 = pair_pool.submit(
                _call_json_with_retry, api, MODEL1_ROLE, messages, max_output_tokens=6144
            )
            fut2 = pair_pool.submit(
                _call_json_with_retry, api, MODEL2_ROLE, messages, max_output_tokens=6144
            )
            raw1, meta1 = fut1.result()
            raw2, meta2 = fut2.result()

        m1 = normalize_model_extraction(raw1)
        m2 = normalize_model_extraction(raw2)
        g1 = verify_extraction_grounding(m1, doc["full_text"])
        g2 = verify_extraction_grounding(m2, doc["full_text"])

        conflicts = detect_disagreements(m1, g1, m2, g2, det)
        arb_raw: Optional[Dict[str, Any]] = None
        meta3: Optional[Dict[str, Any]] = None

        if conflicts:
            conflict_payload = {
                "conflicts": conflicts,
                "model1_critical": extract_critical_summary(m1),
                "model1_time_basis": m1["key_fact_dates"]["time_assessment_basis"],
                "model1_law_note": m1["cited_substantive_laws"]["law_clarity_note"],
                "model1_grounding_failed": g1["critical_failed_fields"],
                "model2_critical": extract_critical_summary(m2),
                "model2_time_basis": m2["key_fact_dates"]["time_assessment_basis"],
                "model2_law_note": m2["cited_substantive_laws"]["law_clarity_note"],
                "model2_grounding_failed": g2["critical_failed_fields"],
                "deterministic_signature_date": det["signature_date"],
                "deterministic_old_law_hits": det["reasoning_laws"]["repealed_old_law_hits"],
                "deterministic_hidden_default_hits": det["hidden_default_hits"],
                "deterministic_procedural_only": det["reasoning_laws"]["is_procedural_only_reasoning"],
            }
            arb_user = ARBITRATION_USER_TEMPLATE.format(
                doc_id=doc["doc_id"],
                cause_key=doc["cause_key"],
                cause_raw=doc.get("cause_raw") or doc["cause_key"],
                conflict_json=json.dumps(conflict_payload, ensure_ascii=False, indent=2),
                full_text=doc["full_text"],
            )
            arb_messages = [
                {"role": "system", "content": ARBITRATION_SYSTEM_PROMPT},
                {"role": "user", "content": arb_user},
            ]
            try:
                arb_raw, meta3 = _call_json_with_retry(
                    api, MODEL3_ROLE, arb_messages, max_output_tokens=8192
                )
            except Exception as arb_exc:
                # Conservative: if Model 3 errors out, keep arb_raw=None -> unresolved_escalated_to_human
                arb_raw = None
                meta3 = {"role": MODEL3_ROLE, "error": str(arb_exc)}

        reconciled = reconcile_extractions(doc, det, m1, g1, m2, g2, conflicts, arb_raw)
        return {
            **reconciled,
            "queue_order": queue_row["queue_order"],
            "queue_reason": queue_row["queue_reason"],
            "deterministic_bucket": queue_row["deterministic_bucket"],
            "in_pilot_120": queue_row["in_pilot_120"],
            "in_pool_1200": queue_row["in_pool_1200"],
            "exception_score": queue_row["exception_score"],
            "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.time() - started, 2),
            "model1": {"meta": meta1, "grounding": g1, "extracted": m1},
            "model2": {"meta": meta2, "grounding": g2, "extracted": m2},
            "model3_arbitration": (
                {"meta": meta3, "raw_output": arb_raw} if (meta3 or arb_raw) else None
            ),
            "deterministic_checks": det,
        }
    except Exception as exc:
        gov = governance_block()
        err_record = {
            **gov,
            "doc_id": doc["doc_id"],
            "case_no": doc["case_no"],
            "cause_key": doc["cause_key"],
            "cause_raw": doc.get("cause_raw"),
            "full_text_sha256": det["full_text_sha256"],
            "queue_order": queue_row["queue_order"],
            "queue_reason": queue_row["queue_reason"],
            "deterministic_bucket": queue_row["deterministic_bucket"],
            "in_pilot_120": queue_row["in_pilot_120"],
            "in_pool_1200": queue_row["in_pool_1200"],
            "exception_score": queue_row["exception_score"],
            "disagreement_status": "audit_execution_error",
            "disagreement_occurred": True,
            "conflict_fields": ["audit_execution_error"],
            "conflicts": [],
            "final_tier": "EXCLUDED",
            "exclusion_codes": ["audit_execution_error"],
            "error": str(exc),
            "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.time() - started, 2),
            "deterministic_checks": det,
        }
        assert_non_expert_governance(err_record)
        return err_record


def run_batch_dual_model_audit(
    queue_rows: List[Dict[str, Any]],
    docs_by_id: Dict[str, Dict[str, Any]],
    checkpoint_path: Path,
    *,
    workers: int = 5,
    resume: bool = True,
    progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """Execute resumable concurrent dual-model audit with per-case JSONL checkpointing."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    completed: Dict[str, Dict[str, Any]] = {}

    if resume and checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    # Retry prior execution errors or Model-3 API truncation errors on resume
                    m3_err = ((rec.get("model3_arbitration") or {}).get("meta") or {}).get("error")
                    if rec.get("disagreement_status") != "audit_execution_error" and not m3_err:
                        completed[rec["doc_id"]] = rec
                except Exception:
                    continue

    pending = [r for r in queue_rows if r["doc_id"] not in completed]
    total = len(queue_rows)
    done_count = len(completed)

    if pending:
        api = CommercialAPI()
        write_lock = threading.Lock()
        mode = "a" if (resume and checkpoint_path.exists()) else "w"
        with checkpoint_path.open(mode, encoding="utf-8") as out_fh:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                future_map = {
                    executor.submit(audit_single_case, api, docs_by_id[row["doc_id"]], row): row
                    for row in pending
                }
                for fut in as_completed(future_map):
                    rec = fut.result()
                    with write_lock:
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        completed[rec["doc_id"]] = rec
                        done_count += 1
                        if progress_cb:
                            progress_cb(done_count, total, rec)

    # Return strictly in deterministic queue_order
    ordered = [completed[row["doc_id"]] for row in queue_rows if row["doc_id"] in completed]
    # Rewrite clean deduplicated checkpoint file in deterministic order
    tmp_path = checkpoint_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in ordered:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(checkpoint_path)
    return ordered
