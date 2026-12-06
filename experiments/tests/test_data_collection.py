"""Acceptance tests for the FMOC-AWR M0 data collection pipeline.

Run with:  python -m pytest experiments/tests/test_data_collection.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import build_k_norm  # noqa: E402
import filter_judgments as fj  # noqa: E402
import judgment_rules as jr  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "experiments" / "data" / "processed"


# ---------------------------------------------------------------------------
# K_norm: article splitting, romanised numbers, headings
# ---------------------------------------------------------------------------

def test_cn_to_int_handles_large_article_numbers():
    assert build_k_norm.cn_to_int("一") == 1
    assert build_k_norm.cn_to_int("十") == 10
    assert build_k_norm.cn_to_int("六百八十六") == 686
    assert build_k_norm.cn_to_int("一千零一") == 1001
    assert build_k_norm.cn_to_int("一千二百六十") == 1260


SAMPLE_MD = """<!-- INFO END -->
# 中华人民共和国民法典

# 合同编

## 第一分编 通则

### 第一章 一般规定

第四百六十三条 本编调整因合同产生的民事关系。

### 第十三章 保证合同

第六百八十六条 保证的方式包括一般保证和连带责任保证。
当事人在保证合同中对保证方式没有约定或者约定不明确的，按照一般保证承担保证责任。
"""


def test_parse_markdown_splits_articles_and_chapter_path():
    records = build_k_norm.parse_markdown(
        SAMPLE_MD,
        "中华人民共和国民法典",
        doc_type="statute",
        source_relpath="民法典/合同编.md",
        effective_info="2021-01-01",
        slug="civil_code",
    )
    assert len(records) == 2
    art = {r["article_num"]: r for r in records}[686]
    assert art["provision_id"] == "civil_code_art_0686"
    assert art["chapter_path"].endswith("第十三章 保证合同")
    assert "第二分编" not in art["chapter_path"]
    assert "一般保证" in art["text"]
    assert art["doc_type"] == "statute"


# ---------------------------------------------------------------------------
# K_norm: real artifact acceptance
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def k_norm_stats():
    path = PROCESSED / "k_norm_stats.json"
    if not path.exists():
        pytest.skip("k_norm_stats.json missing; run build_k_norm.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def test_k_norm_core_sources_and_size(k_norm_stats):
    assert 4000 <= k_norm_stats["total_provisions"] <= 10000
    assert k_norm_stats["core_sources_missing"] == []
    assert len(k_norm_stats["core_sources_covered"]) >= 18
    assert k_norm_stats["empty_provision_ids"] == []
    assert k_norm_stats["duplicate_provision_ids"] == []
    assert k_norm_stats["all_assertions_passed"] is True


def test_k_norm_sample_provisions(k_norm_stats):
    path = PROCESSED / "k_norm_provisions.jsonl"
    rows = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["provision_id"] in (
                "civil_code_art_0686",
                "private_lending_art_0025",
                "contract_general_interpretation_art_0001",
            ):
                rows[rec["provision_id"]] = rec
    assert "按照一般保证承担保证责任" in rows["civil_code_art_0686"]["text"]
    assert "贷款市场报价利率四倍" in rows["private_lending_art_0025"]["text"]
    assert rows["contract_general_interpretation_art_0001"]["text"].startswith("人民法院依据民法典")


# ---------------------------------------------------------------------------
# Judgment rules: case numbers, five sections, era, outcome
# ---------------------------------------------------------------------------

def make_valid_judgment(case_no: str = "（2022）京0105民初12345号",
                        verdict: str = "一、被告张三于本判决生效之日起十日内偿还原告李四借款本金100000元；\n"
                                       "二、驳回原告李四的其他诉讼请求。",
                        year_text: str = "") -> str:
    facts = ("经审理查明，2021年3月1日，原告李四通过银行转账向被告张三支付100000元，"
             "双方签订借款合同，约定年利率12%，逾期利息按年利率12%计算，借款期限一年。"
             "被告张三辩称该款项系合作投资款，"
             "但未提交书面协议予以证明。本院认为，根据《中华人民共和国民法典》第六百六十七条、"
             "第六百七十九条之规定，自然人之间的借款合同自贷款人提供借款时成立。原告提交的"
             "转账凭证及借款合同能够证明借贷关系成立。被告的抗辩缺乏证据支持，本院不予采信。"
             + year_text)
    facts += "本院对上述事实予以确认。" * 120  # pad above the 1500-char lower bound
    return (
        f"北京市朝阳区人民法院\n民事判决书\n{case_no}\n"
        "原告：李四，男，1980年1月1日出生。\n被告：张三，男，1979年1月1日出生。\n"
        "原告李四诉称，被告张三因资金周转需要向其借款100000元，到期后未偿还，故诉至法院，"
        "请求判令被告偿还借款本金100000元及利息。\n"
        "被告张三辩称，涉案款项系双方合作投资款，并非借款，请求驳回原告的诉讼请求。\n"
        f"{facts}\n"
        "本院认为，合法的借贷关系受法律保护。依照《中华人民共和国民法典》第六百六十七条、"
        "第六百七十九条，《中华人民共和国民事诉讼法》第六十七条之规定，判决如下：\n"
        f"{verdict}\n"
        "如果未按本判决指定的期间履行给付金钱义务，应当依照《中华人民共和国民事诉讼法》"
        "第二百六十条之规定，加倍支付迟延履行期间的债务利息。\n"
        "如不服本判决，可在判决书送达之日起十五日内向本院递交上诉状。"
    )


def test_case_number_and_first_instance_rules():
    cn = jr.extract_case_no(make_valid_judgment())
    assert cn == "(2022)京0105民初12345号"
    assert jr.is_first_instance(cn)
    assert not jr.is_first_instance("(2022)京01民终1234号")
    assert not jr.is_first_instance("(2022)京0105执1234号")
    assert not jr.is_first_instance("(2022)京0105财保1234号")


def test_five_sections_and_article_citation():
    text = jr.normalize_text(make_valid_judgment())
    sections = jr.five_sections(text)
    assert sections is not None
    assert set(sections) == {
        "header", "plaintiff_claims", "defendant_defense",
        "court_facts", "court_reasoning", "verdict",
    }
    assert "诉称" in sections["plaintiff_claims"]
    assert "辩称" in sections["defendant_defense"]
    assert "经审理查明" in sections["court_facts"]
    assert "判决如下" in sections["verdict"]
    assert jr.ARTICLE_CITE_RE.search(sections["court_reasoning"])

    # missing a defence section -> rejected
    broken = text.replace("被告张三辩称", "被告张三表示")
    assert jr.five_sections(broken) is None


def test_legal_era_tagging_never_silently_mixes():
    assert fj.tag_legal_era(2022, []) == "post_civil_code"
    assert fj.tag_legal_era(2020, ["中华人民共和国民法典"]) == "unknown"
    assert fj.tag_legal_era(2019, ["中华人民共和国合同法"]) == "pre_civil_code"
    assert fj.tag_legal_era(2019, ["中华人民共和国民事诉讼法"]) == "unknown"
    assert fj.tag_legal_era(None, ["最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释"]) \
        == "unknown"


def test_outcome_labels():
    assert jr.coarse_outcome("判决如下：驳回原告的全部诉讼请求。") == "dismissed"
    assert jr.coarse_outcome("判决如下：一、被告支付10万元；二、驳回原告的其他诉讼请求。") \
        == "partially_supported"
    assert jr.coarse_outcome("判决如下：被告于本判决生效之日起十日内支付原告10万元。") == "supported"


# ---------------------------------------------------------------------------
# Filter pipeline: hard rejections, dedupe, enrichment
# ---------------------------------------------------------------------------

def make_record(text: str, cause: str = "private_lending", year: int = 2022,
                source: str = "unit_test") -> dict:
    return {
        "doc_id": jr.make_doc_id(text),
        "case_no": jr.extract_case_no(text),
        "cause_key": cause,
        "cause_raw": "民间借贷纠纷",
        "judgment_year": year,
        "source_name": source,
        "text": text,
    }


def test_filter_rejects_absent_appeal_ruling_and_short():
    absent = make_valid_judgment().replace(
        "被告张三辩称，", "被告张三未到庭参加诉讼，亦未作答辩。")
    appeal = make_valid_judgment(case_no="（2022）京03民终9876号")
    ruling = make_valid_judgment().replace("判决如下：", "裁定如下：")
    short = "原告李四诉称被告欠款。被告张三辩称不欠。经审理查明。本院认为。判决如下：驳回。"
    records = [make_record(absent), make_record(appeal), make_record(ruling), make_record(short)]
    docs, rejects, _ = fj.filter_documents(records, verbose=False)
    assert docs == []
    assert rejects["absent_or_no_defense"] == 1
    assert rejects["not_first_instance_civil_judgment"] == 1
    assert rejects["ruling_or_mediation"] == 1
    assert rejects["bad_length"] == 1


def test_filter_accepts_valid_and_enriches():
    text = make_valid_judgment()
    docs, rejects, _ = fj.filter_documents([make_record(text)], verbose=False)
    assert len(docs) == 1, rejects
    doc = docs[0]
    assert doc["legal_era"] == "unknown"  # no judicial signature date in fixture
    assert doc["outcome_coarse"] == "partially_supported"
    assert doc["exception_hits"], "private lending exceptions should be detected"
    assert doc["exception_score"] > 1.0
    assert any("民法典" in law for law in doc["cited_laws"])
    assert doc["doc_id"] == jr.make_doc_id(text)
    assert len(doc["doc_id"]) == 16
    assert doc["sections"]["court_facts"]


def test_filter_dedupes_by_case_no_keeping_best_score():
    base = make_valid_judgment()
    rich = base.replace("经审理查明，", "经审理查明，双方约定利率超过一年期贷款市场报价利率四倍，"
                                        "存在砍头息情形，")
    poorer = base.replace("本院认为，", "本院认为，借贷关系成立。")
    recs = [make_record(poorer), make_record(rich)]
    docs, rejects, _ = fj.filter_documents(recs, verbose=False)
    assert len(docs) == 1
    assert rejects["duplicate_case_no"] == 1
    assert "砍头息" in docs[0]["exception_hits"]


def test_signature_date_not_case_number_or_appendix():
    text = "（2019）京民初1号 本院认为。审判员 张某 二〇二一年三月三十一日 书记员 李某 附：法律条文 二〇二二年一月一日"
    assert fj.extract_judgment_date(text) == (2021, "二〇二一年三月三十一日", "judicial_signature")
    assert fj.extract_judgment_date("（2021）京民初1号 2022年3月1日发生借款") == (None, None, "unverified")


def test_temporal_interpretation_does_not_prove_civil_code_applies():
    reason = "依照《中华人民共和国合同法》及《最高人民法院关于适用〈中华人民共和国民法典〉时间效力的若干规定》"
    info = fj.legal_application(reason)
    assert info["status"] == "legacy_citations_review"
    assert info["human_review_required"] is True
    assert fj.tag_legal_era(2020, ["中华人民共和国合同法", "民法典时间效力"]) == "pre_civil_code"
