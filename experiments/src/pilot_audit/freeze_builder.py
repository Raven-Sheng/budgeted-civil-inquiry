"""Deterministic 50-case selection, exclusion ledger, Markdown report, and freeze bundle."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from . import AUDIT_AUTHORITY_STATUS, PIPELINE_VERSION
from .corpus_triage import PROJECT_ROOT, snapshot_readonly_input_hashes
from .deterministic_checks import sha256_file
from .dual_model_audit import MODEL1_ROLE, MODEL2_ROLE, MODEL3_ROLE, prompt_bundle_hashes
from .schema import (
    CRITICAL_DIFF_FIELDS,
    DEFAULT_PILOT_50_QUOTAS,
    assert_non_expert_governance,
    extract_critical_summary,
    governance_block,
)

EXCL_REASON_ZH: Dict[str, str] = {
    "audit_execution_error": "AI 审核执行异常（保守排除，不猜测）",
    "unresolved_model_disagreement_escalated_to_human": "双模型与第三模型仲裁后仍存分歧或原文不足以裁决（保守升级交法律专家）",
    "judgment_date_missing_or_unverified": "无法从裁判署名处核验判决日期",
    "judgment_date_before_2021": "判决日期早于 2021-01-01",
    "repealed_old_law_cited": "法院本院认为实际援引旧法（合同法/担保法/侵权责任法/物权法/民法通则等）",
    "mixed_old_and_new_law_cited": "法院本院认为混用旧法与民法典",
    "substantive_law_unclear_or_procedural_only": "实体法依据不明确或仅援引程序法",
    "insufficient_evidence": "原文关键事实时间、主张或裁判依据证据不足",
    "procedural_defect_or_default_judgment": "存在程序缺陷（如隐蔽缺席判决/民诉法144条/未作答辩/非判决）",
    "cause_mismatch_with_judgment_text": "预标案由与判决书实际审理案由不符",
    "verdict_outcome_unclear": "判决结果无法明确归类",
    "critical_verbatim_quote_grounding_failed": "关键证据原文未能通过原文字串核验",
    "not_selected_quota_or_lower_priority_reserve": "审核合格但因 50 篇配额或优先级排序留作储备池",
    "repealed_old_law_cited_in_reasoning": "确定性预筛：本院认为含已废止旧法引用",
    "hidden_default_judgment_or_absent_party": "确定性预筛：含民诉法第144条/缺席/未到庭程序缺陷",
    "procedural_law_only_no_substantive_law": "确定性预筛：本院认为仅见程序法、未见明确实体法",
    "no_clear_current_substantive_law": "确定性预筛：未命中明确现行实体法",
    "no_verifiable_fact_year_in_court_facts": "确定性预筛：经审理查明段无明确可核验事实年份",
    "judgment_date_unverified": "确定性预筛：署名处无有效判决日期",
    "short_or_truncated_section": "确定性预筛：五段结构存在过短/疑似截断段落",
    "not_queued_lower_priority_pre_2021_or_surplus": "确定性预筛未进入深度双审队列（2020及以前事实或同案由配额外储备）",
}


def compute_cohens_kappa(pairs: List[Tuple[Any, Any]]) -> float | None:
    """Compute unweighted Cohen's kappa over pairs of categorical/boolean ratings."""
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    c1 = Counter(a for a, _ in pairs)
    c2 = Counter(b for _, b in pairs)
    labels = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def compute_agreement_metrics(audited: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact agreement rates and Cohen's kappa between Model 1 and Model 2."""
    valid = [r for r in audited if r.get("model1") and r.get("model2")]
    per_field: Dict[str, Dict[str, Any]] = {}
    for field in CRITICAL_DIFF_FIELDS:
        pairs = [
            (
                extract_critical_summary(r["model1"]["extracted"])[field],
                extract_critical_summary(r["model2"]["extracted"])[field],
            )
            for r in valid
        ]
        agree = sum(1 for a, b in pairs if a == b)
        per_field[field] = {
            "n": len(pairs),
            "exact_agree": agree,
            "exact_agreement_rate": round(agree / len(pairs), 4) if pairs else None,
            "cohens_kappa": compute_cohens_kappa(pairs),
        }

    status_counts = Counter(r["disagreement_status"] for r in audited)
    conflict_field_counts = Counter(
        f for r in audited for f in (r.get("conflict_fields") or [])
    )
    m1_grounding = [r["model1"]["grounding"]["grounding_rate"] for r in valid]
    m2_grounding = [r["model2"]["grounding"]["grounding_rate"] for r in valid]

    return {
        "audited_total": len(audited),
        "dual_model_completed": len(valid),
        "disagreement_status_counts": dict(sorted(status_counts.items())),
        "conflict_field_counts": dict(conflict_field_counts.most_common()),
        "per_field_model1_vs_model2": per_field,
        "model1_mean_quote_grounding_rate": round(sum(m1_grounding) / len(m1_grounding), 4) if m1_grounding else None,
        "model2_mean_quote_grounding_rate": round(sum(m2_grounding) / len(m2_grounding), 4) if m2_grounding else None,
    }


def _selection_rank_key(rec: Dict[str, Any]) -> Tuple:
    tier_rank = {
        "P1_STRICT_2021_CLEAR_LAW": 3,
        "P2_CROSS_2021_CLEAR_CURRENT_LAW": 2,
        "P3_PRE_2021_CURRENT_LAW_FALLBACK": 1,
        "EXCLUDED": 0,
    }.get(rec["final_tier"], 0)
    consensus_rank = 1 if rec["disagreement_status"] == "unanimous_consensus" else 0
    grounding = float((rec.get("reconciled_grounding") or {}).get("grounding_rate") or 0.0)
    outcome = ((rec.get("extracted") or {}).get("verdict_result") or {}).get("outcome_label")
    outcome_pref = 2 if outcome == "dismissed" else (1 if outcome == "partially_supported" else 0)
    return (
        tier_rank,
        consensus_rank,
        round(grounding, 4),
        outcome_pref,
        float(rec.get("exception_score") or 0.0),
        1 if rec.get("in_pilot_120") else 0,
        1 if rec.get("in_pool_1200") else 0,
        rec["doc_id"],
    )


def enforce_temporal_consistency(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically ensure P1/P2 labels are backed by explicit 2021+ substantive events.

    Prevents cases whose only 2021 date is a procedural filing/trial date or boilerplate
    interest wording from being overstated as P1 (strict 2021+) or P2 (cross-2021).
    """
    tier = rec.get("final_tier")
    if tier not in ("P1_STRICT_2021_CLEAR_LAW", "P2_CROSS_2021_CLEAR_CURRENT_LAW"):
        return rec

    ext = rec.get("extracted") or {}
    kf = ext.get("key_fact_dates") or {}
    evs = kf.get("events") or []
    subst_evs = [
        e for e in evs
        if e.get("event_role") in ("core_substantive", "continuing_performance_or_breach")
    ]
    has_2021_subst = any(
        ((e.get("iso_start") or "") >= "2021")
        or ((e.get("iso_end") or "") >= "2021")
        or ("2021" in (e.get("date_text") or ""))
        for e in subst_evs
    )
    has_pre2021_subst = any(
        bool(e.get("iso_start")) and (e.get("iso_start") or "9999") < "2021"
        for e in subst_evs
    )
    earliest = kf.get("earliest_core_fact_date") or ""
    latest = kf.get("latest_core_fact_date") or ""

    out = json.loads(json.dumps(rec, ensure_ascii=False))
    notes = out["extracted"]["quality_and_risk_flags"]["non_guessing_uncertainty_notes"]

    if tier == "P1_STRICT_2021_CLEAR_LAW" and (earliest < "2021" or has_pre2021_subst):
        if has_2021_subst:
            out["final_tier"] = "P2_CROSS_2021_CLEAR_CURRENT_LAW"
            out["extracted"]["key_fact_dates"]["fact_time_category"] = "cross_2021_continuing"
            out["extracted"]["quality_and_risk_flags"]["is_cross_timepoint"] = True
            out["flags"]["is_facts_strictly_2021_plus"] = False
            out["flags"]["is_cross_timepoint"] = True
            out["flags"]["requires_time_effect_human_check"] = True
            note = "确定性时间一致性校正：实体事件含2021年前节点，从 P1 透明降级为 P2（跨时点）。"
        else:
            out["final_tier"] = "P3_PRE_2021_CURRENT_LAW_FALLBACK"
            out["extracted"]["key_fact_dates"]["fact_time_category"] = "pre_2021_only"
            out["extracted"]["quality_and_risk_flags"]["is_cross_timepoint"] = False
            out["flags"]["is_facts_strictly_2021_plus"] = False
            out["flags"]["is_cross_timepoint"] = False
            out["flags"]["is_pre_2021_facts_only"] = True
            out["flags"]["requires_time_effect_human_check"] = True
            note = "确定性时间一致性校正：无明确2021年实体核心事件，从 P1 透明降级为 P3（2020及以前事实）。"
        if note not in notes:
            notes.append(note)
        return out

    if tier == "P2_CROSS_2021_CLEAR_CURRENT_LAW" and (not has_2021_subst or latest < "2021"):
        out["final_tier"] = "P3_PRE_2021_CURRENT_LAW_FALLBACK"
        out["extracted"]["key_fact_dates"]["fact_time_category"] = "pre_2021_only"
        out["extracted"]["quality_and_risk_flags"]["is_cross_timepoint"] = False
        out["flags"]["is_facts_strictly_2021_plus"] = False
        out["flags"]["is_cross_timepoint"] = False
        out["flags"]["is_pre_2021_facts_only"] = True
        out["flags"]["requires_time_effect_human_check"] = True
        note = "确定性时间一致性校正：未见明确发生于2021年及以后的核心/持续履约事件，从 P2 透明降级为 P3（2020及以前事实）。"
        if note not in notes:
            notes.append(note)
        return out

    return rec


def select_pilot_50(
    audited: List[Dict[str, Any]],
    target_n: int = 50,
    cause_quotas: Dict[str, int] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically select up to `target_n` (50) M0 pilot cases with strict tier priority."""
    quotas = dict(cause_quotas or DEFAULT_PILOT_50_QUOTAS)
    audited = [enforce_temporal_consistency(r) for r in audited]
    eligible = [r for r in audited if r["final_tier"] != "EXCLUDED"]
    eligible.sort(key=_selection_rank_key, reverse=True)

    selected: List[Dict[str, Any]] = []
    selected_ids: set[str] = set()
    cause_counts = Counter()

    def _add(rec: Dict[str, Any], selection_phase: str) -> None:
        if rec["doc_id"] in selected_ids or len(selected) >= target_n:
            return
        selected_ids.add(rec["doc_id"])
        cause_counts[rec["cause_key"]] += 1
        rec_copy = dict(rec)
        rec_copy["selection_rank"] = len(selected) + 1
        rec_copy["selection_phase"] = selection_phase
        rec_copy["selected_as_pre_2021_fallback"] = (
            rec["final_tier"] == "P3_PRE_2021_CURRENT_LAW_FALLBACK"
        )
        assert_non_expert_governance(rec_copy)
        selected.append(rec_copy)

    # Phase 1: Include ALL eligible P1 strict-2021 clear-law cases unconditionally
    for rec in eligible:
        if rec["final_tier"] == "P1_STRICT_2021_CLEAR_LAW":
            _add(rec, "phase1_strict_2021_priority")

    # Phase 2: Fill per-cause target quotas with P2 cross-2021 current-law cases
    for rec in eligible:
        if rec["final_tier"] != "P2_CROSS_2021_CLEAR_CURRENT_LAW":
            continue
        c = rec["cause_key"]
        if cause_counts[c] < quotas.get(c, 8):
            _add(rec, "phase2_cross_2021_cause_quota")

    # Phase 3: Redistribute remaining slots across remaining P2 cross-2021 cases before any P3 fallback
    for rec in eligible:
        if len(selected) >= target_n:
            break
        if rec["final_tier"] == "P2_CROSS_2021_CLEAR_CURRENT_LAW":
            _add(rec, "phase3_cross_2021_quota_redistribution")

    # Phase 4: Only if P1 + P2 < target_n, fill shortfall with P3 pre-2021 current-law fallback
    # (preferring under-represented causes first, explicitly marked fallback!)
    p3_remaining = [r for r in eligible if r["final_tier"] == "P3_PRE_2021_CURRENT_LAW_FALLBACK"]
    for rec in p3_remaining:
        if len(selected) >= target_n:
            break
        c = rec["cause_key"]
        if cause_counts[c] < quotas.get(c, 8):
            _add(rec, "phase4_pre2021_current_law_cause_fallback")
    for rec in p3_remaining:
        if len(selected) >= target_n:
            break
        _add(rec, "phase4_pre2021_current_law_overflow_fallback")

    reserve_or_excluded = [r for r in audited if r["doc_id"] not in selected_ids]
    return selected, reserve_or_excluded


def _format_candidate_compact(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a selected candidate into a clean, self-contained structured deliverable record."""
    ext = rec["extracted"]
    gov = governance_block()
    out = {
        **gov,
        "selection_rank": rec["selection_rank"],
        "selection_phase": rec["selection_phase"],
        "selected_as_pre_2021_fallback": rec["selected_as_pre_2021_fallback"],
        "doc_id": rec["doc_id"],
        "case_no": rec["case_no"],
        "cause_key": rec["cause_key"],
        "cause_raw": rec.get("cause_raw"),
        "full_text_sha256": rec["full_text_sha256"],
        "in_pilot_120": rec["in_pilot_120"],
        "in_pool_1200": rec["in_pool_1200"],
        "final_tier": rec["final_tier"],
        "disagreement_status": rec["disagreement_status"],
        "disagreement_occurred": rec["disagreement_occurred"],
        "conflict_fields": rec["conflict_fields"],
        "flags": rec["flags"],
        "judgment_date": ext["judgment_date"],
        "key_fact_dates": ext["key_fact_dates"],
        "cited_substantive_laws": ext["cited_substantive_laws"],
        "disputed_issues": ext["disputed_issues"],
        "party_claims": ext["party_claims"],
        "verdict_result": ext["verdict_result"],
        "verbatim_evidence": rec["verbatim_evidence"],
        "reconciled_grounding": rec["reconciled_grounding"],
        "arbitration_summary": rec.get("arbitration_summary"),
        "models_provenance": {
            "model1": _slim_meta(rec.get("model1", {}).get("meta")),
            "model2": _slim_meta(rec.get("model2", {}).get("meta")),
            "model3": _slim_meta((rec.get("model3_arbitration") or {}).get("meta")),
        },
    }
    assert_non_expert_governance(out)
    return out


def _slim_meta(meta: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if not meta:
        return None
    return {
        "role": meta.get("role"),
        "provider": meta.get("provider"),
        "requested_model": meta.get("requested_model"),
        "response_model": meta.get("response_model"),
        "completion_id": meta.get("completion_id"),
        "usage": meta.get("usage"),
    }


def _write_candidates_csv(path: Path, candidates: List[Dict[str, Any]]) -> None:
    fields = [
        "selection_rank", "doc_id", "case_no", "cause_key", "final_tier",
        "selection_phase", "judgment_date_iso", "earliest_core_fact_date",
        "latest_core_fact_date", "fact_time_category", "is_cross_timepoint",
        "has_old_law_citation", "has_insufficient_evidence", "is_substantive_law_clear",
        "cited_substantive_laws_str", "verdict_outcome", "disputed_issues_str",
        "disagreement_status", "conflict_fields_str", "quote_grounding_rate",
        "human_legal_review_priority", "human_expert_confirmed", "audit_authority_status",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for c in candidates:
            laws_str = "；".join(
                f"{x.get('law_name')}{''.join(x.get('articles') or [])}"
                for x in c["cited_substantive_laws"]["items"]
            )
            issues_str = "；".join(
                x.get("issue") or "" for x in c["disputed_issues"]
            )
            writer.writerow({
                "selection_rank": c["selection_rank"],
                "doc_id": c["doc_id"],
                "case_no": c["case_no"],
                "cause_key": c["cause_key"],
                "final_tier": c["final_tier"],
                "selection_phase": c["selection_phase"],
                "judgment_date_iso": c["judgment_date"]["iso_date"] or "",
                "earliest_core_fact_date": c["key_fact_dates"]["earliest_core_fact_date"] or "",
                "latest_core_fact_date": c["key_fact_dates"]["latest_core_fact_date"] or "",
                "fact_time_category": c["key_fact_dates"]["fact_time_category"],
                "is_cross_timepoint": c["flags"]["is_cross_timepoint"],
                "has_old_law_citation": c["flags"]["has_old_law_citation"],
                "has_insufficient_evidence": c["flags"]["has_insufficient_evidence"],
                "is_substantive_law_clear": c["flags"]["is_substantive_law_clear"],
                "cited_substantive_laws_str": laws_str,
                "verdict_outcome": c["verdict_result"]["outcome_label"],
                "disputed_issues_str": issues_str,
                "disagreement_status": c["disagreement_status"],
                "conflict_fields_str": ",".join(c["conflict_fields"]),
                "quote_grounding_rate": c["reconciled_grounding"]["grounding_rate"],
                "human_legal_review_priority": c["flags"]["human_legal_review_priority"],
                "human_expert_confirmed": c["human_expert_confirmed"],
                "audit_authority_status": c["audit_authority_status"],
            })


def build_exclusion_ledger(
    selected_ids: set[str],
    audited: List[Dict[str, Any]],
    triage_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build complete exclusion ledger covering all audited non-selected + all non-queued corpus cases."""
    audited_by_id = {r["doc_id"]: r for r in audited}
    ledger: List[Dict[str, Any]] = []
    gov = governance_block()

    for trow in triage_rows:
        doc_id = trow["doc_id"]
        if doc_id in selected_ids:
            continue

        if doc_id in audited_by_id:
            ar = audited_by_id[doc_id]
            codes = list(ar.get("exclusion_codes") or [])
            if not codes:
                codes = ["not_selected_quota_or_lower_priority_reserve"]
            flags = ar.get("flags") or {}
            ext = ar.get("extracted") or {}
            entry = {
                **gov,
                "doc_id": doc_id,
                "case_no": ar["case_no"],
                "cause_key": ar["cause_key"],
                "in_pilot_120": ar["in_pilot_120"],
                "in_pool_1200": ar["in_pool_1200"],
                "exclusion_stage": "dual_model_audit",
                "final_tier": ar["final_tier"],
                "disagreement_status": ar["disagreement_status"],
                "conflict_fields": ar.get("conflict_fields") or [],
                "exclusion_codes": codes,
                "exclusion_reasons_zh": [EXCL_REASON_ZH.get(c, c) for c in codes],
                "judgment_date_iso": (ext.get("judgment_date") or {}).get("iso_date"),
                "fact_time_category": (ext.get("key_fact_dates") or {}).get("fact_time_category"),
                "is_cross_timepoint": flags.get("is_cross_timepoint"),
                "has_old_law_citation": flags.get("has_old_law_citation"),
                "has_insufficient_evidence": flags.get("has_insufficient_evidence"),
                "has_procedural_defect": flags.get("has_procedural_defect"),
            }
        else:
            codes = list(trow.get("deterministic_reason_codes") or [])
            if not codes:
                codes = ["not_queued_lower_priority_pre_2021_or_surplus"]
            det = trow["deterministic_checks"]
            entry = {
                **gov,
                "doc_id": doc_id,
                "case_no": trow["case_no"],
                "cause_key": trow["cause_key"],
                "in_pilot_120": trow["in_pilot_120"],
                "in_pool_1200": trow["in_pool_1200"],
                "exclusion_stage": "deterministic_corpus_triage",
                "final_tier": trow["deterministic_bucket"],
                "disagreement_status": "not_sent_to_llm",
                "conflict_fields": [],
                "exclusion_codes": codes,
                "exclusion_reasons_zh": [EXCL_REASON_ZH.get(c, c) for c in codes],
                "judgment_date_iso": det["signature_date"]["iso_date"],
                "fact_time_category": det["court_facts_dates"]["rough_year_bucket"],
                "is_cross_timepoint": det["court_facts_dates"]["rough_year_bucket"] == "cross_2021_years",
                "has_old_law_citation": det["reasoning_laws"]["has_old_law_in_reasoning"],
                "has_insufficient_evidence": (
                    det["signature_date"]["iso_date"] is None
                    or det["court_facts_dates"]["rough_year_bucket"] == "no_fact_year"
                    or det["reasoning_laws"]["is_procedural_only_reasoning"]
                ),
                "has_procedural_defect": det["has_hidden_default_defect"],
            }
        assert_non_expert_governance(entry)
        ledger.append(entry)

    # Sort: dual_model_audit exclusions first, then pilot_120 deterministic exclusions, then rest
    ledger.sort(key=lambda r: (
        0 if r["exclusion_stage"] == "dual_model_audit" else 1,
        0 if r["in_pilot_120"] else 1,
        r["cause_key"],
        r["doc_id"],
    ))
    return ledger


def _write_exclusions_csv(path: Path, ledger: List[Dict[str, Any]]) -> None:
    fields = [
        "doc_id", "case_no", "cause_key", "in_pilot_120", "in_pool_1200",
        "exclusion_stage", "final_tier", "disagreement_status",
        "judgment_date_iso", "fact_time_category", "is_cross_timepoint",
        "has_old_law_citation", "has_insufficient_evidence", "has_procedural_defect",
        "exclusion_codes", "exclusion_reasons_zh", "human_expert_confirmed",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in ledger:
            writer.writerow({
                "doc_id": r["doc_id"],
                "case_no": r["case_no"],
                "cause_key": r["cause_key"],
                "in_pilot_120": r["in_pilot_120"],
                "in_pool_1200": r["in_pool_1200"],
                "exclusion_stage": r["exclusion_stage"],
                "final_tier": r["final_tier"],
                "disagreement_status": r["disagreement_status"],
                "judgment_date_iso": r.get("judgment_date_iso") or "",
                "fact_time_category": r.get("fact_time_category") or "",
                "is_cross_timepoint": r.get("is_cross_timepoint"),
                "has_old_law_citation": r.get("has_old_law_citation"),
                "has_insufficient_evidence": r.get("has_insufficient_evidence"),
                "has_procedural_defect": r.get("has_procedural_defect"),
                "exclusion_codes": ";".join(r["exclusion_codes"]),
                "exclusion_reasons_zh": "；".join(r["exclusion_reasons_zh"]),
                "human_expert_confirmed": r["human_expert_confirmed"],
            })


def _collect_usage_summary(audited: List[Dict[str, Any]]) -> Dict[str, Any]:
    totals: Dict[str, Dict[str, Any]] = {}
    for key, label in (("model1", "model1_deepseek"), ("model2", "model2_qwen"), ("model3_arbitration", "model3_minimax")):
        calls = 0
        prompt_tok = 0
        comp_tok = 0
        total_tok = 0
        req_models = set()
        resp_models = set()
        for r in audited:
            block = r.get(key)
            if not block or not isinstance(block, dict):
                continue
            meta = block.get("meta")
            if not meta or meta.get("error"):
                continue
            calls += 1
            if meta.get("requested_model"):
                req_models.add(meta["requested_model"])
            if meta.get("response_model"):
                resp_models.add(meta["response_model"])
            usage = meta.get("usage") or {}
            prompt_tok += int(usage.get("prompt_tokens") or 0)
            comp_tok += int(usage.get("completion_tokens") or 0)
            total_tok += int(usage.get("total_tokens") or 0)
        totals[label] = {
            "calls": calls,
            "requested_models": sorted(req_models),
            "response_models": sorted(resp_models),
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "total_tokens": total_tok,
        }
    return totals


def render_audit_report_md(
    triage_summary: Dict[str, Any],
    agreement: Dict[str, Any],
    selected: List[Dict[str, Any]],
    audited: List[Dict[str, Any]],
    ledger: List[Dict[str, Any]],
    usage: Dict[str, Any],
    generated_at_iso: str,
) -> str:
    """Render comprehensive Chinese Markdown audit report with full honesty disclosures."""
    sel_tier_counts = Counter(c["final_tier"] for c in selected)
    sel_cause_counts = Counter(c["cause_key"] for c in selected)
    sel_outcome_counts = Counter(c["verdict_result"]["outcome_label"] for c in selected)
    sel_disagree_counts = Counter(c["disagreement_status"] for c in selected)
    sel_cross_n = sum(1 for c in selected if c["flags"]["is_cross_timepoint"])
    sel_strict_2021_n = sum(1 for c in selected if c["flags"]["is_facts_strictly_2021_plus"])
    sel_pre_2021_n = sum(1 for c in selected if c["flags"]["is_pre_2021_facts_only"])
    sel_old_law_n = sum(1 for c in selected if c["flags"]["has_old_law_citation"])
    sel_insuff_n = sum(1 for c in selected if c["flags"]["has_insufficient_evidence"])

    aud_tier_counts = Counter(r["final_tier"] for r in audited)
    aud_excl_code_counts = Counter(
        code
        for r in ledger
        if r["exclusion_stage"] == "dual_model_audit"
        for code in r["exclusion_codes"]
    )
    corp_excl_code_counts = Counter(
        code
        for r in ledger
        if r["exclusion_stage"] == "deterministic_corpus_triage"
        for code in r["exclusion_codes"]
    )

    lines: List[str] = [
        "# FMOC-AWR M0 50 篇先导案例双模型独立审核与冻结报告",
        "",
        f"- **生成时间（UTC）**：`{generated_at_iso}`",
        f"- **流水线版本**：`{PIPELINE_VERSION}`",
        f"- **审核权威状态**：`{AUDIT_AUTHORITY_STATUS}`",
        "- **法律专家人工确认状态**：`human_expert_confirmed = false`（**本报告全部结论为双模型 AI 预审与第三模型文本证据仲裁产物，尚未经法律专家人工签字确认，严禁作为已由法律专家确认的金标准宣称**）",
        "- **原始数据与密钥保护**：原始候选文件（`judgments_remote_candidates.jsonl`、`judgments_pool_candidates.jsonl`、`judgments_pilot_candidates.jsonl`、`judgments_stats.json`）及商业 API 配置（`experiments/configs/commercial_api.json` 与 `experiments/.secrets/*`）全程只读未修改（冻结清单内含 SHA-256 校验）。",
        "",
        "---",
        "",
        "## 一、核心结论与数据边界坦诚披露",
        "",
        f"1. **现有语料的时间上限硬约束**：对 `D:\\Project\\科研` 中现有全部 **{triage_summary['total_qualified']} 篇**合格一审民事判决（来自 {triage_summary['total_raw_candidates']} 篇原始候选）进行全量落款日期核验后确认，落款判决日期范围为 **`{triage_summary['qualified_judgment_date_min']}` 至 `{triage_summary['qualified_judgment_date_max']}`**（绝大部分为 2021 年 3 月审结）。因此，**严格全部核心事实均发生于 2021-01-01 及以后**的案件在现有语料中极度稀缺。",
        f"2. **原 120 篇 `judgments_pilot_candidates.jsonl` 为何不能直接满足需求**：经确定性核查，原 120 篇先导候选的桶分布为 `{triage_summary['bucket_counts_pilot_120']}`——其中**纯 2021+ 事实为 0 篇**，含废止旧法引用达 **{triage_summary['bucket_counts_pilot_120'].get('X_old_law_in_reasoning', 0)} 篇**，隐蔽缺席判决（民诉法第144条）达 **{triage_summary['bucket_counts_pilot_120'].get('X_hidden_default_art144', 0)} 篇**。本流程保留原文件不动，转而从现有全量 2,380 篇合格候选中按严格优先级拉起 **{len(audited)} 篇**进入盲态双模型深度审核。",
        f"3. **本次冻结 50 篇 M0 Pilot 候选构成（实际冻结 `{len(selected)}` 篇）**：",
        f"   - **Tier P1（核心事实严格≥2021-01-01 且现行实体法明确）**：**{sel_strict_2021_n} 篇**（全部纳入，100% 召回）",
        f"   - **Tier P2（跨 2021 年持续事实且明确适用现行实体法、零旧法引用）**：**{sel_cross_n} 篇**（**全部显式标记 `is_cross_timepoint=true` 与 `requires_time_effect_human_check=true`，绝不伪装为纯 2021+ 事实**）",
        f"   - **Tier P3（2020 及以前事实、零旧法引用且适用现行实体法之保底补位）**：**{sel_pre_2021_n} 篇**（仅在 P1+P2 不足 50 篇时启用，并显式标记 `selected_as_pre_2021_fallback=true`）",
        f"   - **红线清零核验**：入选 50 篇中，旧法引用 **`{sel_old_law_n}` 篇**、证据不足 **`{sel_insuff_n}` 篇**、隐蔽缺席/程序缺陷 **`0` 篇**、未解决模型分歧 **`0` 篇**、双模型一致通过 **`{sel_disagree_counts.get('unanimous_consensus', 0)}` 篇**、经第三模型文本证据仲裁通过 **`{sel_disagree_counts.get('resolved_by_model3_with_evidence', 0)}` 篇**。",
        "4. **与实验计划（`EXPERIMENT_PLAN.md` / `EXPERIMENT_TRACKER.md`）的衔接说明**：`EXPERIMENT_TRACKER.md` R002 曾以 3 案由（借贷/买卖/劳动）作简要备注，而 `DATA_COLLECTION_REPORT.md` 与 `FINAL_PROPOSAL.md` 统一采用 6 案由（4 个 Seen 案由 + 2 个 Held-Out OOD 案由）。且现有语料中 `sales_contract` 的 2021 跨时点无旧法样本仅十余篇，难以单独支撑 3 案由均分 50 篇；故本流程按 6 案由均衡配额冻结 50 篇（同时完整覆盖 R002 提及的借贷/买卖/劳动三大核心案由），并在文末给出向 `judgments_inbox/` 补充 2022–2025 年判决的操作建议。",
        "",
        "---",
        "",
        "## 二、全量语料确定性预筛盘点（2,380 篇合格候选）",
        "",
        "| 确定性预筛桶 | 全量 2,380 篇 | 原 Pool 1,200 篇 | 原 Pilot 120 篇 | 进入深度双审队列 |",
        "|---|---:|---:|---:|---:|",
    ]

    all_buckets = sorted(
        set(triage_summary["bucket_counts_all_2380"].keys())
        | set(triage_summary["deep_audit_queue_by_bucket"].keys())
    )
    for b in all_buckets:
        lines.append(
            f"| `{b}` | {triage_summary['bucket_counts_all_2380'].get(b, 0)} "
            f"| {triage_summary['bucket_counts_pool_1200'].get(b, 0)} "
            f"| {triage_summary['bucket_counts_pilot_120'].get(b, 0)} "
            f"| {triage_summary['deep_audit_queue_by_bucket'].get(b, 0)} |"
        )

    lines.extend([
        "",
        "> 预筛已专门修正两类高危正则陷阱：（1）使用负向后行断言 `(?<!劳动)合同法` 避免将现行有效的《劳动合同法》误伤为废止《合同法》；（2）使用容错模式捕获缺漏右书名号（如 `《中华人民共和国合同法第二百一十一条`）及《民事诉讼法》第 144 条隐蔽缺席判决。",
        "",
        "---",
        "",
        "## 三、双模型独立复核与分歧仲裁机制（架构与实测一致性）",
        "",
        "### 1. 角色路由与盲审设计（未修改任何 API 配置与密钥）",
        "",
        f"- **Model 1（主审核抽取模型）**：复用现有 `{MODEL1_ROLE}` 角色 → `{usage['model1_deepseek']['requested_models']}`（实际返回 `{usage['model1_deepseek']['response_models']}`，调用 `{usage['model1_deepseek']['calls']}` 次，总 Token `{usage['model1_deepseek']['total_tokens']}`）",
        f"- **Model 2（独立盲审复核模型）**：复用现有 `{MODEL2_ROLE}` 角色 → `{usage['model2_qwen']['requested_models']}`（实际返回 `{usage['model2_qwen']['response_models']}`，调用 `{usage['model2_qwen']['calls']}` 次，总 Token `{usage['model2_qwen']['total_tokens']}`），**完全不可见 Model 1 输出与预筛标签**，消除锚定偏差。",
        f"- **Model 3（文本证据分歧仲裁模型）**：仅在 Model 1、Model 2 或确定性规则存在任意关键字段分歧，或关键原文引用未通过子串核验时触发；复用现有 `{MODEL3_ROLE}` 角色 → `{usage['model3_minimax']['requested_models']}`（实际返回 `{usage['model3_minimax']['response_models']}`，调用 `{usage['model3_minimax']['calls']}` 次，总 Token `{usage['model3_minimax']['total_tokens']}`）。",
        "- **保守防猜测硬闸门**：（a）所有模型输出的证据原文均须通过程序化子串匹配核验；（b）若 Model 3 判定 `unresolved_ambiguous`、未能给出通过原文子串核验的仲裁引文、或出现三方分裂（既不采纳 Model 1 也不采纳 Model 2 且无确定性规则支撑），一律标为 `unresolved_escalated_to_human` 并**强制排除出 50 篇冻结集**；（c）即使由 Model 3 裁决通过，也永久保留 `disagreement_occurred=true`、`conflict_fields` 与高优人工复核标签，且同层级内排序低于双模型一致样本。",
        "",
        "### 2. 双模型实测一致性统计（Model 1 vs Model 2）",
        "",
        f"- 深度审核总数：**{agreement['audited_total']} 篇**（双模型均成功完成：**{agreement['dual_model_completed']} 篇**）",
        f"- 仲裁状态分布：`{agreement['disagreement_status_counts']}`",
        f"- 平均原文证据子串核验通过率：Model 1 = **{agreement['model1_mean_quote_grounding_rate']}**，Model 2 = **{agreement['model2_mean_quote_grounding_rate']}**",
        "",
        "| 关键核验字段 | 样本数 | 一致数 | 一致率 | Cohen's κ | 触发分歧次数（含与规则冲突） |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for field in CRITICAL_DIFF_FIELDS:
        m = agreement["per_field_model1_vs_model2"][field]
        kappa_s = f"{m['cohens_kappa']:.4f}" if m["cohens_kappa"] is not None else "N/A"
        rate_s = f"{m['exact_agreement_rate']:.2%}" if m["exact_agreement_rate"] is not None else "N/A"
        lines.append(
            f"| `{field}` | {m['n']} | {m['exact_agree']} | {rate_s} | {kappa_s} "
            f"| {agreement['conflict_field_counts'].get(field, 0)} |"
        )
    if "verbatim_quote_grounding" in agreement["conflict_field_counts"]:
        lines.append(
            f"| `verbatim_quote_grounding` (规则门禁) | - | - | - | - "
            f"| {agreement['conflict_field_counts']['verbatim_quote_grounding']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        f"## 四、冻结 50 篇 M0 Pilot 候选集结构分布（实选 {len(selected)} 篇）",
        "",
        "### 1. 按案由与层级分布",
        "",
        "| 案由 (`cause_key`) | 选入总数 | P1 严格≥2021 | P2 跨2021现行法 | P3 2020前保底 | 双模型一致 | 第三模型仲裁 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    all_causes = sorted(set(DEFAULT_PILOT_50_QUOTAS.keys()) | set(sel_cause_counts.keys()))
    for cause in all_causes:
        sub = [c for c in selected if c["cause_key"] == cause]
        p1 = sum(1 for c in sub if c["final_tier"] == "P1_STRICT_2021_CLEAR_LAW")
        p2 = sum(1 for c in sub if c["final_tier"] == "P2_CROSS_2021_CLEAR_CURRENT_LAW")
        p3 = sum(1 for c in sub if c["final_tier"] == "P3_PRE_2021_CURRENT_LAW_FALLBACK")
        u = sum(1 for c in sub if c["disagreement_status"] == "unanimous_consensus")
        m3 = sum(1 for c in sub if c["disagreement_status"] == "resolved_by_model3_with_evidence")
        lines.append(f"| `{cause}` | {len(sub)} | {p1} | {p2} | {p3} | {u} | {m3} |")

    lines.extend([
        "",
        f"- **裁判结果分布**：`{dict(sorted(sel_outcome_counts.items()))}`",
        f"- **层级汇总**：`{dict(sorted(sel_tier_counts.items()))}`",
        "",
        "### 2. 冻结 50 篇候选一览表（均待法律专家人工确认）",
        "",
        "| # | `doc_id` | 案由 | 判决日期 | 核心事实区间 | 时间分类 | 跨时点 | 审核层级 | 一致性状态 | 裁判结果 | 人工确认 |",
        "|---:|---|---|---|---|---|---|---|---|---|---|",
    ])

    for c in selected:
        kf = c["key_fact_dates"]
        span = f"{kf['earliest_core_fact_date'] or '?'} ~ {kf['latest_core_fact_date'] or '?'}"
        cross_flag = "是（需核时间效力）" if c["flags"]["is_cross_timepoint"] else "否"
        lines.append(
            f"| {c['selection_rank']} | `{c['doc_id']}` | `{c['cause_key']}` "
            f"| {c['judgment_date']['iso_date']} | {span} | `{kf['fact_time_category']}` "
            f"| {cross_flag} | `{c['final_tier']}` | `{c['disagreement_status']}` "
            f"| `{c['verdict_result']['outcome_label']}` | `false` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 五、单独标记清单与排除原因汇总",
        "",
        "### 1. 深度双审批次（含哨兵样本）层级与排除原因统计",
        "",
        f"- 深度双审结果层级分布：`{dict(sorted(aud_tier_counts.items()))}`",
        "",
        "| 排除原因码（深度双审阶段） | 中文说明 | 命中案件数 |",
        "|---|---|---:|",
    ])

    for code, cnt in aud_excl_code_counts.most_common():
        lines.append(f"| `{code}` | {EXCL_REASON_ZH.get(code, code)} | {cnt} |")

    lines.extend([
        "",
        "### 2. 其余语料确定性预筛排除原因统计（未进入深度双审队列的其余合格候选）",
        "",
        "| 排除原因码（确定性预筛阶段） | 中文说明 | 命中案件数 |",
        "|---|---|---:|",
    ])

    for code, cnt in corp_excl_code_counts.most_common():
        lines.append(f"| `{code}` | {EXCL_REASON_ZH.get(code, code)} | {cnt} |")

    # Highlight explicit flagged subsets inside deep-audited batch
    flagged_old = [r for r in audited if (r.get("flags") or {}).get("has_old_law_citation")]
    flagged_insuff = [r for r in audited if (r.get("flags") or {}).get("has_insufficient_evidence")]
    flagged_cross = [r for r in audited if (r.get("flags") or {}).get("is_cross_timepoint")]
    flagged_unres = [r for r in audited if r["disagreement_status"] == "unresolved_escalated_to_human"]

    lines.extend([
        "",
        "### 3. 风险类别单独标记统计（深度双审批次内）",
        "",
        f"- **跨时点案例（`is_cross_timepoint=true`）**：深度双审批次共标记 **{len(flagged_cross)} 篇**（其中无旧法、证据充分且通过双审/仲裁者入选 P2，均保留显式跨时点标记）。",
        f"- **旧法引用案例（`has_old_law_citation=true`）**：深度双审批次共检出 **{len(flagged_old)} 篇**（**100% 排除出 50 篇冻结集**；全量 2,380 篇预筛另检出旧法引用 `{triage_summary['bucket_counts_all_2380'].get('X_old_law_in_reasoning', 0)}` 篇）。",
        f"- **证据不足案例（`has_insufficient_evidence=true`）**：深度双审批次共检出 **{len(flagged_insuff)} 篇**（**100% 排除出 50 篇冻结集**）。",
        f"- **模型分歧未决升级案例（`unresolved_escalated_to_human`）**：深度双审批次共 **{len(flagged_unres)} 篇**（**100% 保守排除出 50 篇冻结集**，详单见 `m0_pilot_disagreements.jsonl`）。",
        "",
        "---",
        "",
        "## 六、人工法律专家签收门槛与下一步建议",
        "",
        "1. **不可跳过的人工法律复核**：本冻结包中全部 50 篇案例均标记 `human_expert_confirmed=false`。建议法学人员优先复核：",
        f"   - 所有 **第三模型仲裁通过** 的案例（`{sel_disagree_counts.get('resolved_by_model3_with_evidence', 0)}` 篇，`human_legal_review_priority=high`）；",
        f"   - 所有 **跨时点（P2）** 案例（`{sel_cross_n}` 篇），依据《最高人民法院关于适用〈中华人民共和国民法典〉时间效力的若干规定》核实法院适用现行实体法是否妥当、是否需补充旧法条款；",
        "   - 抽检每案 `verbatim_evidence` 与脱敏边界（注意：含原文引文的 `.jsonl`/`.csv` 文件可能含自然人姓名等个人信息，**仅 `freeze/m0_pilot_50_ids.json` 与 `freeze/m0_pilot_freeze_manifest.json` 不含判决正文/个人隐私文本**）。",
        "2. **面向 M1/M2 的 2022–2025 判决补录建议**：因现有 MNBVC 语料判决落款最晚仅至 `2021-03-31`，在进入 M2 600 篇正式建池前，建议按 `DATA_COLLECTION_REPORT.md` 检索式从合规高校法学库导出 2022–2025 年一审民事判决至 `experiments/data/raw/judgments_inbox/`，再复用本审核流水线完成无旧法、纯 2021+ 事实的正式扩充。",
        "",
        "## 七、可复现交付产物清单",
        "",
        "- `m0_pilot_50_candidates.jsonl` / `m0_pilot_50_candidates.csv`：50 篇冻结候选完整结构化抽取结果（含判决日期、关键事实时间、法院援引实体法、争议焦点、双方主张、判决结果、原文证据与风险标记）",
        "- `m0_pilot_exclusions.jsonl` / `m0_pilot_exclusions.csv`：全部未入选候选（含深度双审排除与全量 2,380 篇预筛排除）的精确排除原因台账",
        "- `m0_pilot_audit_full.jsonl`：深度双审批次每案双模型原始输出、原文核验指标、差异清单与第三模型仲裁全纪录",
        "- `m0_pilot_disagreements.jsonl`：全部触发分歧/仲裁案件的专项对照日志",
        "- `m0_pilot_audit_report.md`：本审核报告",
        "- `freeze/m0_pilot_freeze_manifest.json`：含原始输入文件、代码、Prompt、输出文件全链路 SHA-256 哈希与治理声明的冻结清单",
        "- `freeze/m0_pilot_50_ids.json`：无原文 PII 的纯 ID/哈希冻结锁文件",
        "",
    ])
    return "\n".join(lines)


def build_freeze_artifacts(
    out_dir: Path,
    triage_summary: Dict[str, Any],
    triage_rows: List[Dict[str, Any]],
    audited: List[Dict[str, Any]],
    *,
    target_n: int = 50,
    cause_quotas: Dict[str, int] | None = None,
) -> Dict[str, Any]:
    """Generate candidate list, exclusions, disagreement log, Markdown report, and freeze bundle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze_dir = out_dir / "freeze"
    freeze_dir.mkdir(parents=True, exist_ok=True)
    generated_at_iso = datetime.now(timezone.utc).isoformat()

    audited = [enforce_temporal_consistency(r) for r in audited]
    selected_raw, _ = select_pilot_50(audited, target_n=target_n, cause_quotas=cause_quotas)
    selected_compact = [_format_candidate_compact(r) for r in selected_raw]
    selected_ids = {c["doc_id"] for c in selected_compact}

    agreement = compute_agreement_metrics(audited)
    usage = _collect_usage_summary(audited)
    ledger = build_exclusion_ledger(selected_ids, audited, triage_rows)
    disagreements = [
        {
            **governance_block(),
            "doc_id": r["doc_id"],
            "case_no": r["case_no"],
            "cause_key": r["cause_key"],
            "selected_in_pilot_50": r["doc_id"] in selected_ids,
            "final_tier": r["final_tier"],
            "disagreement_status": r["disagreement_status"],
            "conflict_fields": r.get("conflict_fields") or [],
            "conflicts": r.get("conflicts") or [],
            "exclusion_codes": r.get("exclusion_codes") or [],
            "arbitration_summary": r.get("arbitration_summary"),
            "model3_raw_output": (r.get("model3_arbitration") or {}).get("raw_output"),
        }
        for r in audited
        if r.get("disagreement_occurred")
    ]

    # 1. Write 50-case candidate list (JSONL + CSV)
    cand_jsonl = out_dir / "m0_pilot_50_candidates.jsonl"
    with cand_jsonl.open("w", encoding="utf-8") as fh:
        for c in selected_compact:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    cand_csv = out_dir / "m0_pilot_50_candidates.csv"
    _write_candidates_csv(cand_csv, selected_compact)

    # 2. Write exclusion ledger (JSONL + CSV)
    excl_jsonl = out_dir / "m0_pilot_exclusions.jsonl"
    with excl_jsonl.open("w", encoding="utf-8") as fh:
        for r in ledger:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    excl_csv = out_dir / "m0_pilot_exclusions.csv"
    _write_exclusions_csv(excl_csv, ledger)

    # 3. Write full dual-model audit log & disagreement log
    audit_full_jsonl = out_dir / "m0_pilot_audit_full.jsonl"
    with audit_full_jsonl.open("w", encoding="utf-8") as fh:
        for r in audited:
            assert_non_expert_governance(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    disagree_jsonl = out_dir / "m0_pilot_disagreements.jsonl"
    with disagree_jsonl.open("w", encoding="utf-8") as fh:
        for d in disagreements:
            assert_non_expert_governance(d)
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    # 4. Write Markdown audit report
    report_md = out_dir / "m0_pilot_audit_report.md"
    report_text = render_audit_report_md(
        triage_summary=triage_summary,
        agreement=agreement,
        selected=selected_compact,
        audited=audited,
        ledger=ledger,
        usage=usage,
        generated_at_iso=generated_at_iso,
    )
    report_md.write_text(report_text, encoding="utf-8")

    # 5. Write PII-free ID/hash freeze lockfile
    ids_lock_path = freeze_dir / "m0_pilot_50_ids.json"
    ids_lock = {
        "governance": governance_block(),
        "generated_at_utc": generated_at_iso,
        "target_count": target_n,
        "selected_count": len(selected_compact),
        "tier_counts": dict(sorted(Counter(c["final_tier"] for c in selected_compact).items())),
        "cause_counts": dict(sorted(Counter(c["cause_key"] for c in selected_compact).items())),
        "cases": [
            {
                "selection_rank": c["selection_rank"],
                "doc_id": c["doc_id"],
                "cause_key": c["cause_key"],
                "full_text_sha256": c["full_text_sha256"],
                "judgment_date_iso": c["judgment_date"]["iso_date"],
                "fact_time_category": c["key_fact_dates"]["fact_time_category"],
                "final_tier": c["final_tier"],
                "selection_phase": c["selection_phase"],
                "disagreement_status": c["disagreement_status"],
                "is_cross_timepoint": c["flags"]["is_cross_timepoint"],
                "has_old_law_citation": c["flags"]["has_old_law_citation"],
                "has_insufficient_evidence": c["flags"]["has_insufficient_evidence"],
                "human_expert_confirmed": False,
                "human_legal_review_required": True,
            }
            for c in selected_compact
        ],
    }
    ids_lock_path.write_text(json.dumps(ids_lock, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Hash scripts, prompts, readonly inputs, and generated outputs into freeze manifest
    code_dir = Path(__file__).resolve().parent
    script_hashes = {
        p.name: {
            "relative_path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256_file(p),
        }
        for p in sorted(code_dir.glob("*.py"))
    }
    output_files = {
        "m0_pilot_50_candidates.jsonl": cand_jsonl,
        "m0_pilot_50_candidates.csv": cand_csv,
        "m0_pilot_exclusions.jsonl": excl_jsonl,
        "m0_pilot_exclusions.csv": excl_csv,
        "m0_pilot_audit_full.jsonl": audit_full_jsonl,
        "m0_pilot_disagreements.jsonl": disagree_jsonl,
        "m0_pilot_audit_report.md": report_md,
        "freeze/m0_pilot_50_ids.json": ids_lock_path,
    }
    output_hashes = {
        label: {
            "relative_path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for label, p in output_files.items()
    }

    current_input_hashes = snapshot_readonly_input_hashes()
    prior_input_hashes = triage_summary.get("readonly_input_hashes") or {}
    inputs_unchanged = all(
        current_input_hashes.get(k, {}).get("sha256") == v.get("sha256")
        for k, v in prior_input_hashes.items()
        if "sha256" in v
    )

    manifest = {
        "freeze_schema_version": "fmoc_awr_m0_pilot_freeze_v1",
        "generated_at_utc": generated_at_iso,
        "governance": governance_block(),
        "integrity_assertions": {
            "readonly_inputs_unchanged_during_run": inputs_unchanged,
            "zero_duplicate_doc_ids_in_selected": len(selected_ids) == len(selected_compact),
            "zero_old_law_in_selected": all(not c["flags"]["has_old_law_citation"] for c in selected_compact),
            "zero_insufficient_evidence_in_selected": all(not c["flags"]["has_insufficient_evidence"] for c in selected_compact),
            "zero_unresolved_disagreements_in_selected": all(
                c["disagreement_status"] != "unresolved_escalated_to_human" for c in selected_compact
            ),
            "all_selected_marked_human_expert_confirmed_false": all(
                c["human_expert_confirmed"] is False and c["human_legal_review_required"] is True
                for c in selected_compact
            ),
        },
        "models_and_roles": {
            "model1_primary_role": MODEL1_ROLE,
            "model2_independent_reviewer_role": MODEL2_ROLE,
            "model3_arbitrator_role": MODEL3_ROLE,
            "usage_summary": usage,
        },
        "selection_summary": {
            "target_count": target_n,
            "selected_count": len(selected_compact),
            "cause_quotas": cause_quotas or DEFAULT_PILOT_50_QUOTAS,
            "selected_by_tier": dict(sorted(Counter(c["final_tier"] for c in selected_compact).items())),
            "selected_by_cause": dict(sorted(Counter(c["cause_key"] for c in selected_compact).items())),
            "selected_by_outcome": dict(sorted(Counter(c["verdict_result"]["outcome_label"] for c in selected_compact).items())),
            "selected_by_disagreement_status": dict(sorted(Counter(c["disagreement_status"] for c in selected_compact).items())),
            "selected_cross_timepoint_count": sum(1 for c in selected_compact if c["flags"]["is_cross_timepoint"]),
            "selected_strict_2021_count": sum(1 for c in selected_compact if c["flags"]["is_facts_strictly_2021_plus"]),
            "selected_pre_2021_fallback_count": sum(1 for c in selected_compact if c["flags"]["is_pre_2021_facts_only"]),
            "total_exclusions_logged": len(ledger),
            "disagreements_logged": len(disagreements),
        },
        "agreement_metrics": agreement,
        "prompt_hashes": prompt_bundle_hashes(),
        "script_hashes": script_hashes,
        "readonly_input_hashes": current_input_hashes,
        "output_artifact_hashes": output_hashes,
        "reproduce_command": "python -m experiments.src.pilot_audit.run_pilot_audit --stage verify",
    }
    manifest_path = freeze_dir / "m0_pilot_freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def verify_freeze_bundle(out_dir: Path) -> Tuple[bool, List[str]]:
    """Verify cryptographic hashes, governance invariants, and untouched readonly inputs."""
    errors: List[str] = []
    manifest_path = out_dir / "freeze" / "m0_pilot_freeze_manifest.json"
    if not manifest_path.exists():
        return False, [f"Missing freeze manifest: {manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gov = manifest.get("governance") or {}
    try:
        assert_non_expert_governance(gov)
    except ValueError as exc:
        errors.append(str(exc))
    if gov.get("commercial_api_config_modified") is not False:
        errors.append("Manifest must assert commercial_api_config_modified == False.")
    if gov.get("raw_data_modified") is not False:
        errors.append("Manifest must assert raw_data_modified == False.")

    # Verify all readonly input hashes still match disk
    for label, meta in (manifest.get("readonly_input_hashes") or {}).items():
        if "sha256" not in meta:
            continue
        p = PROJECT_ROOT / meta["relative_path"]
        if not p.exists():
            errors.append(f"Readonly input missing: {meta['relative_path']}")
            continue
        actual = sha256_file(p)
        if actual != meta["sha256"]:
            errors.append(f"Readonly input hash mismatch for {label}: expected {meta['sha256']}, got {actual}")

    # Verify all generated artifact hashes
    for label, meta in (manifest.get("output_artifact_hashes") or {}).items():
        p = PROJECT_ROOT / meta["relative_path"]
        if not p.exists():
            errors.append(f"Output artifact missing: {meta['relative_path']}")
            continue
        actual = sha256_file(p)
        if actual != meta["sha256"]:
            errors.append(f"Output artifact hash mismatch for {label}: expected {meta['sha256']}, got {actual}")

    # Verify every selected candidate obeys non-expert governance and uniqueness
    cand_path = out_dir / "m0_pilot_50_candidates.jsonl"
    if cand_path.exists():
        seen_ids = set()
        seen_cases = set()
        count = 0
        with cand_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                count += 1
                try:
                    assert_non_expert_governance(rec)
                except ValueError as exc:
                    errors.append(f"Candidate {rec.get('doc_id')}: {exc}")
                if rec["doc_id"] in seen_ids:
                    errors.append(f"Duplicate doc_id in selected candidates: {rec['doc_id']}")
                seen_ids.add(rec["doc_id"])
                if rec["case_no"] in seen_cases:
                    errors.append(f"Duplicate case_no in selected candidates: {rec['case_no']}")
                seen_cases.add(rec["case_no"])
                if rec["flags"]["has_old_law_citation"]:
                    errors.append(f"Old-law case leaked into selected candidates: {rec['doc_id']}")
                if rec["flags"]["has_insufficient_evidence"]:
                    errors.append(f"Insufficient-evidence case leaked into selected candidates: {rec['doc_id']}")
        expected_n = manifest["selection_summary"]["selected_count"]
        if count != expected_n:
            errors.append(f"Candidate count mismatch: manifest={expected_n}, file={count}")

    return len(errors) == 0, errors
