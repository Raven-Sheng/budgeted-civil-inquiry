"""Controlled vocabularies, governance invariants, and schema validation."""

from __future__ import annotations

from typing import Any, Dict, List

from . import AUDIT_AUTHORITY_STATUS, PIPELINE_VERSION

FACT_TIME_CATEGORIES = (
    "post_2021_strict",
    "cross_2021_continuing",
    "pre_2021_only",
    "insufficient_evidence",
)

LAW_STATUS_VALUES = (
    "current_civil_code",
    "current_special_law",
    "current_judicial_interpretation",
    "temporal_validity_interpretation",
    "repealed_old_law",
    "repealed_old_interpretation",
    "unclear",
)

EVENT_ROLES = (
    "core_substantive",
    "continuing_performance_or_breach",
    "procedural_or_litigation",
    "background_context",
)

OUTCOME_LABELS = (
    "supported",
    "partially_supported",
    "dismissed",
    "unclear",
)

PILOT_TIERS = (
    "P1_STRICT_2021_CLEAR_LAW",
    "P2_CROSS_2021_CLEAR_CURRENT_LAW",
    "P3_PRE_2021_CURRENT_LAW_FALLBACK",
    "EXCLUDED",
)

DISAGREEMENT_STATUSES = (
    "unanimous_consensus",
    "resolved_by_model3_with_evidence",
    "unresolved_escalated_to_human",
    "audit_execution_error",
)

CRITICAL_DIFF_FIELDS = (
    "judgment_date_iso",
    "fact_time_category",
    "is_cross_timepoint",
    "has_old_law_citation",
    "is_substantive_law_clear",
    "has_insufficient_evidence",
    "has_procedural_defect",
    "assigned_cause_matches_text",
    "verdict_outcome_label",
)

# Balanced 6-cause target quotas summing to 50 for the M0 pilot freeze set.
# Seen causes (4): private_lending, sales_contract, labor_dispute, lease_contract (34 slots)
# Held-out OOD causes (2): motor_vehicle_tort, suretyship_guarantee (16 slots)
DEFAULT_PILOT_50_QUOTAS: Dict[str, int] = {
    "private_lending": 9,
    "sales_contract": 8,
    "labor_dispute": 9,
    "lease_contract": 8,
    "motor_vehicle_tort": 8,
    "suretyship_guarantee": 8,
}


def governance_block() -> Dict[str, Any]:
    """Return mandatory non-expert-confirmation governance metadata."""
    return {
        "pipeline_version": PIPELINE_VERSION,
        "human_expert_confirmed": False,
        "human_legal_review_required": True,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "commercial_api_config_modified": False,
        "raw_data_modified": False,
    }


def assert_non_expert_governance(record: Dict[str, Any]) -> None:
    """Hard runtime invariant preventing AI outputs from claiming human expert signoff."""
    if record.get("human_expert_confirmed") is not False:
        raise ValueError(
            "Governance violation: AI audit output must have human_expert_confirmed == False."
        )
    if record.get("human_legal_review_required") is not True:
        raise ValueError(
            "Governance violation: AI audit output must have human_legal_review_required == True."
        )
    status = str(record.get("audit_authority_status") or "")
    if "pending_human" not in status:
        raise ValueError(
            f"Governance violation: unexpected audit_authority_status={status!r}."
        )


def normalize_model_extraction(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize and validate an LLM extraction payload without fabricating missing values."""
    if not isinstance(raw, dict):
        raise ValueError("Model extraction payload must be a JSON object.")

    jdate = raw.get("judgment_date") if isinstance(raw.get("judgment_date"), dict) else {}
    kfacts = raw.get("key_fact_dates") if isinstance(raw.get("key_fact_dates"), dict) else {}
    laws = (
        raw.get("cited_substantive_laws")
        if isinstance(raw.get("cited_substantive_laws"), dict)
        else {}
    )
    claims = raw.get("party_claims") if isinstance(raw.get("party_claims"), dict) else {}
    verdict = raw.get("verdict_result") if isinstance(raw.get("verdict_result"), dict) else {}
    flags = (
        raw.get("quality_and_risk_flags")
        if isinstance(raw.get("quality_and_risk_flags"), dict)
        else {}
    )

    fact_cat = kfacts.get("fact_time_category")
    if fact_cat not in FACT_TIME_CATEGORIES:
        fact_cat = "insufficient_evidence"

    outcome_label = verdict.get("outcome_label")
    if outcome_label not in OUTCOME_LABELS:
        outcome_label = "unclear"

    events_in = kfacts.get("events") if isinstance(kfacts.get("events"), list) else []
    events: List[Dict[str, Any]] = []
    for ev in events_in:
        if not isinstance(ev, dict):
            continue
        role = ev.get("event_role")
        if role not in EVENT_ROLES:
            role = "core_substantive"
        events.append({
            "date_text": _opt_str(ev.get("date_text")),
            "iso_start": _opt_str(ev.get("iso_start")),
            "iso_end": _opt_str(ev.get("iso_end")),
            "event_summary": _opt_str(ev.get("event_summary")),
            "event_role": role,
            "verbatim_quote": _opt_str(ev.get("verbatim_quote")),
        })

    law_items_in = laws.get("items") if isinstance(laws.get("items"), list) else []
    law_items: List[Dict[str, Any]] = []
    for item in law_items_in:
        if not isinstance(item, dict):
            continue
        lstatus = item.get("law_status")
        if lstatus not in LAW_STATUS_VALUES:
            lstatus = "unclear"
        arts = item.get("articles")
        if isinstance(arts, str):
            arts = [arts]
        elif not isinstance(arts, list):
            arts = []
        law_items.append({
            "law_name": _opt_str(item.get("law_name")),
            "articles": [str(a).strip() for a in arts if str(a).strip()],
            "law_status": lstatus,
            "verbatim_quote": _opt_str(item.get("verbatim_quote")),
        })

    issues_in = raw.get("disputed_issues") if isinstance(raw.get("disputed_issues"), list) else []
    disputed_issues: List[Dict[str, Any]] = []
    for iss in issues_in:
        if isinstance(iss, dict):
            disputed_issues.append({
                "issue": _opt_str(iss.get("issue")),
                "verbatim_quote": _opt_str(iss.get("verbatim_quote")),
            })
        elif isinstance(iss, str) and iss.strip():
            disputed_issues.append({"issue": iss.strip(), "verbatim_quote": None})

    is_cross = bool(flags.get("is_cross_timepoint")) or (fact_cat == "cross_2021_continuing")
    has_old = bool(laws.get("has_old_law_citation")) or any(
        item["law_status"] in ("repealed_old_law", "repealed_old_interpretation")
        for item in law_items
    )
    has_insuff = bool(flags.get("has_insufficient_evidence")) or (
        fact_cat == "insufficient_evidence"
    )
    insuff_reasons = _str_list(flags.get("insufficient_evidence_reasons"))
    if fact_cat == "insufficient_evidence" and not insuff_reasons:
        insuff_reasons.append("key_fact_time_insufficient_evidence")

    return {
        "judgment_date": {
            "iso_date": _opt_str(jdate.get("iso_date")),
            "raw_text": _opt_str(jdate.get("raw_text")),
            "source": _opt_str(jdate.get("source")) or "missing",
            "verbatim_quote": _opt_str(jdate.get("verbatim_quote")),
        },
        "key_fact_dates": {
            "events": events,
            "earliest_core_fact_date": _opt_str(kfacts.get("earliest_core_fact_date")),
            "latest_core_fact_date": _opt_str(kfacts.get("latest_core_fact_date")),
            "fact_time_category": fact_cat,
            "time_assessment_basis": _opt_str(kfacts.get("time_assessment_basis")),
        },
        "cited_substantive_laws": {
            "items": law_items,
            "cited_procedural_laws": _str_list(laws.get("cited_procedural_laws")),
            "has_old_law_citation": has_old,
            "has_mixed_old_and_new_law": bool(laws.get("has_mixed_old_and_new_law")),
            "has_temporal_interpretation": bool(laws.get("has_temporal_interpretation")),
            "is_substantive_law_clear": bool(laws.get("is_substantive_law_clear")),
            "law_clarity_note": _opt_str(laws.get("law_clarity_note")),
        },
        "disputed_issues": disputed_issues,
        "party_claims": {
            "plaintiff_claims_summary": _opt_str(claims.get("plaintiff_claims_summary")),
            "plaintiff_claims_list": _str_list(claims.get("plaintiff_claims_list")),
            "plaintiff_verbatim_quote": _opt_str(claims.get("plaintiff_verbatim_quote")),
            "defendant_defense_summary": _opt_str(claims.get("defendant_defense_summary")),
            "defendant_defense_points": _str_list(claims.get("defendant_defense_points")),
            "defendant_verbatim_quote": _opt_str(claims.get("defendant_verbatim_quote")),
        },
        "verdict_result": {
            "outcome_label": outcome_label,
            "holding_items": _str_list(verdict.get("holding_items")),
            "verdict_summary": _opt_str(verdict.get("verdict_summary")),
            "verbatim_quote": _opt_str(verdict.get("verbatim_quote")),
        },
        "quality_and_risk_flags": {
            "assigned_cause_matches_text": bool(flags.get("assigned_cause_matches_text", True)),
            "actual_cause_in_text": _opt_str(flags.get("actual_cause_in_text")),
            "has_procedural_defect": bool(flags.get("has_procedural_defect")),
            "procedural_defect_detail": _opt_str(flags.get("procedural_defect_detail")),
            "has_insufficient_evidence": has_insuff,
            "insufficient_evidence_reasons": insuff_reasons,
            "is_cross_timepoint": is_cross,
            "non_guessing_uncertainty_notes": _str_list(
                flags.get("non_guessing_uncertainty_notes")
            ),
        },
    }


def extract_critical_summary(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Project a normalized extraction onto the 9 critical cross-model diff fields."""
    return {
        "judgment_date_iso": parsed["judgment_date"]["iso_date"],
        "fact_time_category": parsed["key_fact_dates"]["fact_time_category"],
        "is_cross_timepoint": parsed["quality_and_risk_flags"]["is_cross_timepoint"],
        "has_old_law_citation": parsed["cited_substantive_laws"]["has_old_law_citation"],
        "is_substantive_law_clear": parsed["cited_substantive_laws"]["is_substantive_law_clear"],
        "has_insufficient_evidence": parsed["quality_and_risk_flags"]["has_insufficient_evidence"],
        "has_procedural_defect": parsed["quality_and_risk_flags"]["has_procedural_defect"],
        "assigned_cause_matches_text": parsed["quality_and_risk_flags"][
            "assigned_cause_matches_text"
        ],
        "verdict_outcome_label": parsed["verdict_result"]["outcome_label"],
    }


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("null", "none") else None


def _str_list(val: Any) -> List[str]:
    if not isinstance(val, list):
        return []
    out: List[str] = []
    for item in val:
        s = _opt_str(item)
        if s and s not in out:
            out.append(s)
    return out
