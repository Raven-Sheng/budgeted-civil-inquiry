"""Unit and governance tests for the FMOC-AWR M0 50-case pilot audit pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pilot_audit import deterministic_checks as dc  # noqa: E402
from pilot_audit import dual_model_audit as dma  # noqa: E402
from pilot_audit import freeze_builder as fb  # noqa: E402
from pilot_audit import schema as sc  # noqa: E402


def _make_extraction(
    *,
    iso_date: str | None = "2021-03-20",
    fact_cat: str = "post_2021_strict",
    is_cross: bool = False,
    has_old: bool = False,
    law_clear: bool = True,
    insuff: bool = False,
    proc_defect: bool = False,
    cause_match: bool = True,
    outcome: str = "partially_supported",
    quote_date: str = "审判员 张三 二〇二一年三月二十日",
    quote_fact: str = "2021年1月8日，被告驾驶货车与原告发生碰撞",
    quote_law: str = "依照《中华人民共和国民法典》第一千二百零八条规定",
    quote_verdict: str = "判决如下：一、被告赔偿原告10000元；二、驳回原告其他诉讼请求。",
) -> dict:
    return sc.normalize_model_extraction({
        "judgment_date": {
            "iso_date": iso_date,
            "raw_text": "二〇二一年三月二十日" if iso_date else None,
            "source": "judicial_signature" if iso_date else "missing",
            "verbatim_quote": quote_date if iso_date else None,
        },
        "key_fact_dates": {
            "events": [
                {
                    "date_text": "2021年1月8日",
                    "iso_start": "2021-01-08",
                    "iso_end": "2021-01-08",
                    "event_summary": "交通事故发生",
                    "event_role": "core_substantive",
                    "verbatim_quote": quote_fact,
                }
            ],
            "earliest_core_fact_date": "2021-01-08",
            "latest_core_fact_date": "2021-01-08",
            "fact_time_category": fact_cat,
            "time_assessment_basis": "核心侵权事实发生于2021年1月8日。",
        },
        "cited_substantive_laws": {
            "items": [
                {
                    "law_name": "中华人民共和国民法典",
                    "articles": ["第一千二百零八条"],
                    "law_status": "repealed_old_law" if has_old else "current_civil_code",
                    "verbatim_quote": quote_law,
                }
            ],
            "cited_procedural_laws": ["中华人民共和国民事诉讼法第六十四条"],
            "has_old_law_citation": has_old,
            "has_mixed_old_and_new_law": False,
            "has_temporal_interpretation": False,
            "is_substantive_law_clear": law_clear,
            "law_clarity_note": "实体法明确。",
        },
        "disputed_issues": [
            {"issue": "赔偿责任划分及损失金额", "verbatim_quote": quote_fact}
        ],
        "party_claims": {
            "plaintiff_claims_summary": "原告请求赔偿车辆损失。",
            "plaintiff_claims_list": ["赔偿损失15000元"],
            "plaintiff_verbatim_quote": "原告诉称请求赔偿车辆损失",
            "defendant_defense_summary": "被告认为赔偿金额过高。",
            "defendant_defense_points": ["金额过高"],
            "defendant_verbatim_quote": "被告辩称赔偿金额过高",
        },
        "verdict_result": {
            "outcome_label": outcome,
            "holding_items": ["赔偿10000元", "驳回其他请求"],
            "verdict_summary": "部分支持原告诉请。",
            "verbatim_quote": quote_verdict,
        },
        "quality_and_risk_flags": {
            "assigned_cause_matches_text": cause_match,
            "actual_cause_in_text": "机动车交通事故责任纠纷",
            "has_procedural_defect": proc_defect,
            "procedural_defect_detail": "缺席" if proc_defect else None,
            "has_insufficient_evidence": insuff,
            "insufficient_evidence_reasons": ["缺关键日期"] if insuff else [],
            "is_cross_timepoint": is_cross,
            "non_guessing_uncertainty_notes": [],
        },
    })


SAMPLE_FULL_TEXT = (
    "原告诉称请求赔偿车辆损失。被告辩称赔偿金额过高。"
    "经审理查明：2021年1月8日，被告驾驶货车与原告发生碰撞。"
    "本院认为，依照《中华人民共和国民法典》第一千二百零八条规定，"
    "判决如下：一、被告赔偿原告10000元；二、驳回原告其他诉讼请求。"
    "审判员 张三 二〇二一年三月二十日 书记员 李四"
)


def test_old_law_detection_distinguishes_labor_contract_law_and_catches_typos():
    labor_reason = (
        "本院认为，依照《中华人民共和国劳动合同法》第三十八条、"
        "《中华人民共和国劳动法》第五十条之规定"
    )
    info_labor = dc.inspect_reasoning_laws(labor_reason)
    assert info_labor["has_old_law_in_reasoning"] is False
    assert info_labor["has_current_substantive_law"] is True

    typo_old_reason = (
        "本院认为，依照《中华人民共和国合同法第二百一十一条，"
        "《最高人民法院关于审理民间借贷案件适用法律若干问题的规定》第二十五条"
    )
    info_typo = dc.inspect_reasoning_laws(typo_old_reason)
    assert info_typo["has_old_law_in_reasoning"] is True
    assert any("合同法" in h for h in info_typo["repealed_old_law_hits"])


def test_signature_date_iso_and_hidden_default_art144():
    sig = dc.parse_signature_judgment_date(
        "（2019）京民初1号 经审理查明 审判员 王五 二〇二一年三月九日 书记员 赵六 附：法条 二〇二二年五月一日"
    )
    assert sig["iso_date"] == "2021-03-09"
    assert sig["source"] == "judicial_signature"

    doc = {
        "doc_id": "abc123",
        "case_no": "(2021)沪民初1号",
        "cause_key": "private_lending",
        "full_text": SAMPLE_FULL_TEXT + "依照《中华人民共和国民事诉讼法》第一百四十四条规定",
        "sections": {
            "plaintiff_claims": "原告诉称请求赔偿车辆损失" * 5,
            "defendant_defense": "被告辩称赔偿金额过高" * 5,
            "court_facts": "2021年1月8日，被告驾驶货车与原告发生碰撞。" * 3,
            "court_reasoning": "本院认为，依照《中华人民共和国民法典》第一千二百零八条、《中华人民共和国民事诉讼法》第一百四十四条规定",
            "verdict": "判决如下：一、被告赔偿原告10000元；二、驳回原告其他诉讼请求。",
        },
    }
    det = dc.run_deterministic_checks(doc)
    assert det["has_hidden_default_defect"] is True


def test_verbatim_quote_grounding_rejects_fabricated_text():
    ok, mtype = dc.quote_in_source("2021年1月8日，被告驾驶货车与原告发生碰撞", SAMPLE_FULL_TEXT)
    assert ok is True and mtype == "exact_match"

    ok_bad, mtype_bad = dc.quote_in_source("2022年5月1日原告签订借款合同并支付十万元", SAMPLE_FULL_TEXT)
    assert ok_bad is False and mtype_bad == "not_found_in_source"


def test_governance_invariant_forbids_claiming_human_expert_confirmation():
    gov = sc.governance_block()
    sc.assert_non_expert_governance(gov)

    bad = dict(gov, human_expert_confirmed=True)
    with pytest.raises(ValueError):
        sc.assert_non_expert_governance(bad)

    bad2 = dict(gov, human_legal_review_required=False)
    with pytest.raises(ValueError):
        sc.assert_non_expert_governance(bad2)


def test_reconcile_unanimous_p1_and_disagreement_conservative_exclusion():
    doc = {
        "doc_id": "doc_p1",
        "case_no": "(2021)津民初10号",
        "cause_key": "motor_vehicle_tort",
        "cause_raw": "机动车交通事故责任纠纷",
        "full_text": SAMPLE_FULL_TEXT,
        "sections": {
            "plaintiff_claims": "原告诉称请求赔偿车辆损失" * 4,
            "defendant_defense": "被告辩称赔偿金额过高" * 4,
            "court_facts": "经审理查明：2021年1月8日，被告驾驶货车与原告发生碰撞。",
            "court_reasoning": "本院认为，依照《中华人民共和国民法典》第一千二百零八条规定",
            "verdict": "判决如下：一、被告赔偿原告10000元；二、驳回原告其他诉讼请求。",
        },
    }
    det = dc.run_deterministic_checks(doc)
    m1 = _make_extraction()
    m2 = _make_extraction()
    g1 = dc.verify_extraction_grounding(m1, SAMPLE_FULL_TEXT)
    g2 = dc.verify_extraction_grounding(m2, SAMPLE_FULL_TEXT)
    conflicts = dma.detect_disagreements(m1, g1, m2, g2, det)
    assert conflicts == []

    rec = dma.reconcile_extractions(doc, det, m1, g1, m2, g2, conflicts, None)
    assert rec["final_tier"] == "P1_STRICT_2021_CLEAR_LAW"
    assert rec["disagreement_status"] == "unanimous_consensus"
    assert rec["human_expert_confirmed"] is False

    # Now introduce disagreement on fact_time_category and ambiguous Model 3 response -> MUST EXCLUDE
    m2_diff = _make_extraction(fact_cat="cross_2021_continuing", is_cross=True)
    g2_diff = dc.verify_extraction_grounding(m2_diff, SAMPLE_FULL_TEXT)
    conflicts2 = dma.detect_disagreements(m1, g1, m2_diff, g2_diff, det)
    assert any(c["field"] == "fact_time_category" for c in conflicts2)

    arb_ambig = {
        "resolution_status": "unresolved_ambiguous",
        "preferred_base_model": "neither",
        "resolved_fields": {"fact_time_category": "insufficient_evidence"},
        "arbitration_rationale": "原文未明确时间边界。",
        "arbitration_verbatim_quotes": ["2021年1月8日，被告驾驶货车与原告发生碰撞"],
        "uncertainty_notes": ["需人工复核"],
    }
    rec_unres = dma.reconcile_extractions(doc, det, m1, g1, m2_diff, g2_diff, conflicts2, arb_ambig)
    assert rec_unres["disagreement_status"] == "unresolved_escalated_to_human"
    assert rec_unres["final_tier"] == "EXCLUDED"
    assert "unresolved_model_disagreement_escalated_to_human" in rec_unres["exclusion_codes"]

    # Resolved by Model 3 with grounded verbatim quote -> accepted as resolved_by_model3_with_evidence
    arb_ok = {
        "resolution_status": "resolved_by_text_evidence",
        "preferred_base_model": "model1",
        "resolved_fields": {
            "judgment_date_iso": "2021-03-20",
            "earliest_core_fact_date": "2021-01-08",
            "latest_core_fact_date": "2021-01-08",
            "fact_time_category": "post_2021_strict",
            "is_cross_timepoint": False,
            "has_old_law_citation": False,
            "has_mixed_old_and_new_law": False,
            "is_substantive_law_clear": True,
            "has_insufficient_evidence": False,
            "has_procedural_defect": False,
            "assigned_cause_matches_text": True,
            "verdict_outcome_label": "partially_supported",
        },
        "arbitration_rationale": "原文明确事故发生于2021年1月8日，无2020年事实。",
        "arbitration_verbatim_quotes": ["2021年1月8日，被告驾驶货车与原告发生碰撞"],
        "uncertainty_notes": [],
    }
    rec_res = dma.reconcile_extractions(doc, det, m1, g1, m2_diff, g2_diff, conflicts2, arb_ok)
    assert rec_res["disagreement_status"] == "resolved_by_model3_with_evidence"
    assert rec_res["final_tier"] == "P1_STRICT_2021_CLEAR_LAW"
    assert rec_res["disagreement_occurred"] is True
    assert rec_res["flags"]["human_legal_review_priority"] == "high"


def test_select_pilot_50_strict_priority_and_cohens_kappa():
    assert fb.compute_cohens_kappa([(True, True), (False, False), (True, True)]) == 1.0
    assert fb.compute_cohens_kappa([(True, False), (False, True)]) < 0

    def _stub(doc_id: str, cause: str, tier: str, status: str = "unanimous_consensus") -> dict:
        gov = sc.governance_block()
        return {
            **gov,
            "doc_id": doc_id,
            "case_no": f"(2021)民初{doc_id}号",
            "cause_key": cause,
            "full_text_sha256": "0" * 64,
            "in_pilot_120": False,
            "in_pool_1200": True,
            "exception_score": 5.0,
            "final_tier": tier,
            "disagreement_status": status,
            "disagreement_occurred": status != "unanimous_consensus",
            "conflict_fields": [],
            "exclusion_codes": [] if tier != "EXCLUDED" else ["repealed_old_law_cited"],
            "reconciled_grounding": {"grounding_rate": 1.0},
            "extracted": _make_extraction(),
            "flags": {
                "is_facts_strictly_2021_plus": tier == "P1_STRICT_2021_CLEAR_LAW",
                "is_cross_timepoint": tier == "P2_CROSS_2021_CLEAR_CURRENT_LAW",
                "is_pre_2021_facts_only": tier == "P3_PRE_2021_CURRENT_LAW_FALLBACK",
                "has_old_law_citation": tier == "EXCLUDED",
                "has_insufficient_evidence": False,
                "is_substantive_law_clear": True,
                "human_legal_review_priority": "standard",
            },
            "verbatim_evidence": {},
        }

    pool = [
        _stub("p1_a", "motor_vehicle_tort", "P1_STRICT_2021_CLEAR_LAW"),
        _stub("p2_a", "private_lending", "P2_CROSS_2021_CLEAR_CURRENT_LAW"),
        _stub("p2_b", "sales_contract", "P2_CROSS_2021_CLEAR_CURRENT_LAW"),
        _stub("p3_a", "labor_dispute", "P3_PRE_2021_CURRENT_LAW_FALLBACK"),
        _stub("ex_a", "private_lending", "EXCLUDED"),
    ]
    sel, rest = fb.select_pilot_50(pool, target_n=3)
    sel_ids = [r["doc_id"] for r in sel]
    assert sel_ids[0] == "p1_a"
    assert set(sel_ids) == {"p1_a", "p2_a", "p2_b"}
    assert all(r["doc_id"] != "ex_a" for r in sel)
    assert all(r["selected_as_pre_2021_fallback"] is False for r in sel)
    assert len(rest) == 2

    # When target_n=4, P3 fallback is admitted and explicitly flagged as fallback, while EXCLUDED stays excluded
    sel4, rest4 = fb.select_pilot_50(pool, target_n=4)
    assert [r["doc_id"] for r in sel4][-1] == "p3_a"
    assert sel4[-1]["selected_as_pre_2021_fallback"] is True
    assert [r["doc_id"] for r in rest4] == ["ex_a"]


def test_temporal_consistency_downgrades_false_p2_without_2021_substantive_event():
    gov = sc.governance_block()
    ext = _make_extraction(fact_cat="cross_2021_continuing", is_cross=True)
    ext["key_fact_dates"]["earliest_core_fact_date"] = "2018-09-16"
    ext["key_fact_dates"]["latest_core_fact_date"] = "2020-09-16"
    ext["key_fact_dates"]["events"] = [
        {
            "date_text": "2018年9月16日",
            "iso_start": "2018-09-16",
            "iso_end": "2018-09-16",
            "event_summary": "借款",
            "event_role": "core_substantive",
            "verbatim_quote": "2018年9月16日借款",
        },
        {
            "date_text": "2021年3月2日",
            "iso_start": "2021-03-02",
            "iso_end": "2021-03-02",
            "event_summary": "立案起诉",
            "event_role": "procedural_or_litigation",
            "verbatim_quote": "2021年3月2日立案",
        },
    ]
    rec = {
        **gov,
        "doc_id": "false_p2",
        "case_no": "(2021)民初1号",
        "cause_key": "private_lending",
        "final_tier": "P2_CROSS_2021_CLEAR_CURRENT_LAW",
        "extracted": ext,
        "flags": {
            "is_facts_strictly_2021_plus": False,
            "is_cross_timepoint": True,
            "is_pre_2021_facts_only": False,
            "has_old_law_citation": False,
            "has_insufficient_evidence": False,
            "is_substantive_law_clear": True,
            "requires_time_effect_human_check": True,
        },
    }
    fixed = fb.enforce_temporal_consistency(rec)
    assert fixed["final_tier"] == "P3_PRE_2021_CURRENT_LAW_FALLBACK"
    assert fixed["flags"]["is_cross_timepoint"] is False
    assert fixed["flags"]["is_pre_2021_facts_only"] is True
    assert fixed["extracted"]["key_fact_dates"]["fact_time_category"] == "pre_2021_only"
