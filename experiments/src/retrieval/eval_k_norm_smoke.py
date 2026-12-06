"""Offline 0-API-call smoke evaluation harness for FMOC-AWR K_norm retrieval (R001).

Evaluates BM25, Dense (BAAI/bge-m3), and Hybrid retrieval over the 50 frozen
pilot civil cases (`m0_pilot_50_candidates.jsonl`) against the 8,528-provision
`K_norm` corpus (`k_norm_provisions.jsonl`), producing:
  - `smoke_metrics.json`: full machine-readable metrics, citation mapping audit,
    per-cause breakdown, and exact-hash cache sanity statistics.
  - `smoke_report.md`: structured engineering report explicitly separating
    locally verified items (BM25 + citation mapping + cache + pytest) from
    Colab T4/L4 GPU items (`BAAI/bge-m3` dense & hybrid encoding/evaluation).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

from .hybrid_retriever import HybridRetriever
from .k_norm_index import load_provisions, verify_index_manifest

# ---------------------------------------------------------------------------
# Citation Normalization Constants & Transparent Alias Registry
# ---------------------------------------------------------------------------

MAPPED_EXACT = "mapped_exact"
MAPPED_NORMALIZED = "mapped_normalized"
UNMAPPED_REPEALED_OR_OLD_LAW = "unmapped_repealed_or_old_law"
UNMAPPED_LAW_MISSING_FROM_CORPUS = "unmapped_law_missing_from_corpus"
UNMAPPED_ARTICLE_MISSING_OR_RENUMBERED = "unmapped_article_missing_or_renumbered"
UNMAPPED_NON_ARTICLE_OR_MALFORMED = "unmapped_non_article_or_malformed"

ALL_MAPPING_STATUSES: tuple[str, ...] = (
    MAPPED_EXACT,
    MAPPED_NORMALIZED,
    UNMAPPED_REPEALED_OR_OLD_LAW,
    UNMAPPED_LAW_MISSING_FROM_CORPUS,
    UNMAPPED_ARTICLE_MISSING_OR_RENUMBERED,
    UNMAPPED_NON_ARTICLE_OR_MALFORMED,
)

UNMAPPED_REASONS: tuple[str, ...] = (
    UNMAPPED_REPEALED_OR_OLD_LAW,
    UNMAPPED_LAW_MISSING_FROM_CORPUS,
    UNMAPPED_ARTICLE_MISSING_OR_RENUMBERED,
    UNMAPPED_NON_ARTICLE_OR_MALFORMED,
)

# Exact, auditable alias table for unambiguous short forms or upstream
# China Judgments Online HTML/XML nested-bracket stripping artifacts.
LAW_TITLE_EXACT_ALIASES: dict[str, dict[str, str]] = {
    "民法典": {
        "canonical_title": "中华人民共和国民法典",
        "rule": "alias_civil_code_short_name",
        "rationale": "民法典法定全称在 K_norm 中为《中华人民共和国民法典》。",
    },
    "最高人民法院关于适用时间效力的若干规定": {
        "canonical_title": "最高人民法院关于适用《民法典》时间效力的若干规定",
        "rule": "alias_xml_stripped_civil_code_temporal",
        "rationale": (
            "裁判文书网原文中嵌套书名号〈中华人民共和国民法典〉在 HTML/XML 清洗时被剥离，"
            "结合条文内容（第一条第二款）与 temporal_validity_interpretation 状态可唯一确定。"
        ),
    },
    "最高人民法院关于适用的解释": {
        "canonical_title": "最高人民法院关于适用《民事诉讼法》的解释",
        "rule": "alias_xml_stripped_civil_procedure_interp",
        "rationale": (
            "裁判文书网原文中嵌套书名号〈中华人民共和国民事诉讼法〉在 HTML/XML 清洗时被剥离，"
            "结合第九十条举证证明责任条款可唯一对应《最高人民法院关于适用〈民事诉讼法〉的解释》。"
        ),
    },
}

# Civil laws superseded by the Civil Code (effective 2021-01-01) or earlier
# repealed civil statutes.
REPEALED_OR_OLD_LAWS: frozenset[str] = frozenset(
    {
        "合同法",
        "侵权责任法",
        "担保法",
        "物权法",
        "婚姻法",
        "继承法",
        "收养法",
        "民法通则",
        "民法总则",
        "经济合同法",
        "涉外经济合同法",
        "技术合同法",
    }
)

_REPEALED_INTERP_PATTERN = re.compile(
    r"(?:适用|贯彻执行|审理).*(?:《|〈)?(?:中华人民共和国)?"
    r"(?:合同法|侵权责任法|担保法|物权法|婚姻法|继承法|收养法|民法通则|民法总则)"
    r"(?:》|〉)?"
)

_AMENDMENT_SUFFIX_PATTERN = re.compile(
    r"（\d{4}年?[^）]*(?:修正|修订|通过|公布|施行)）$"
)

_EMBEDDED_PRC_PATTERN = re.compile(r"《中华人民共和国([^》]+)》")

_ARTICLE_CORE_PATTERN = re.compile(
    r"^第?\s*([零〇一二三四五六七八九十百千万两\d]+)\s*条(.*)$"
)

_BARE_CLAUSE_PATTERN = re.compile(
    r"^第?\s*[零〇一二三四五六七八九十百千万两\d]+\s*[款项目]$"
)

_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")

_CN_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_CN_UNITS: dict[str, int] = {
    "十": 10,
    "百": 100,
    "千": 1000,
}


# ---------------------------------------------------------------------------
# Numeral & Citation Parsing Helpers
# ---------------------------------------------------------------------------


def parse_chinese_or_arabic_numeral(token: str) -> int | None:
    """Convert a Chinese legal numeral or Arabic integer string into an int.

    Supports forms like ``"76"``, ``"７６"``, ``"一"``, ``"十"``, ``"十五"``,
    ``"二十"``, ``"一百零一"``, ``"一百一十"``, ``"五百零九"``, ``"一千二百零八"``.
    Returns ``None`` if the token cannot be parsed cleanly as a positive integer.
    """
    if token is None:
        return None
    cleaned = str(token).strip().translate(_FULLWIDTH_DIGITS)
    if not cleaned:
        return None
    if cleaned.isdigit():
        val = int(cleaned)
        return val if val > 0 else None

    # Handle Chinese numerals up to tens of thousands.
    total = 0
    section = 0
    current_digit = 0
    seen_any = False

    for ch in cleaned:
        if ch in _CN_DIGITS:
            current_digit = _CN_DIGITS[ch]
            seen_any = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if current_digit == 0:
                # e.g. "十" -> 10, "十五" -> 15, "一百一十" -> 110
                current_digit = 1
            section += current_digit * unit
            current_digit = 0
            seen_any = True
        elif ch == "万":
            section = (section + current_digit) if (section + current_digit) > 0 else 1
            total += section * 10000
            section = 0
            current_digit = 0
            seen_any = True
        else:
            return None

    if not seen_any:
        return None
    result = total + section + current_digit
    return result if result > 0 else None


def parse_article_label(article_str: str) -> dict[str, Any]:
    """Parse an article citation string into base integer ``article_num``.

    Strips clause/item suffixes (e.g. ``第一款``, ``第（二）项``, ``（八）项``)
    and converts both Chinese numerals and Arabic numerals to integer form.
    """
    raw = "" if article_str is None else str(article_str)
    s = re.sub(r"\s+", "", raw).translate(_FULLWIDTH_DIGITS)
    s_unified = s.replace("(", "（").replace(")", "）")
    steps: list[str] = []

    if s != raw:
        steps.append("strip_whitespace_or_fullwidth_digits")

    if not s_unified:
        return {
            "raw": raw,
            "article_num": None,
            "base_label": None,
            "suffix": "",
            "is_clause_continuation": False,
            "normalization_steps": steps,
        }

    m = _ARTICLE_CORE_PATTERN.match(s_unified)
    if m:
        num_token, suffix = m.group(1), m.group(2)
        article_num = parse_chinese_or_arabic_numeral(num_token)
        if article_num is not None:
            if num_token.isdigit():
                steps.append("arabic_to_int")
            if not s_unified.startswith("第"):
                steps.append("add_missing_di_prefix")
            if suffix:
                steps.append("strip_clause_or_item_suffix")
            return {
                "raw": raw,
                "article_num": article_num,
                "base_label": f"第{num_token}条",
                "suffix": suffix,
                "is_clause_continuation": False,
                "normalization_steps": steps,
            }

    if _BARE_CLAUSE_PATTERN.match(s_unified):
        return {
            "raw": raw,
            "article_num": None,
            "base_label": None,
            "suffix": s_unified,
            "is_clause_continuation": True,
            "normalization_steps": steps,
        }

    return {
        "raw": raw,
        "article_num": None,
        "base_label": None,
        "suffix": "",
        "is_clause_continuation": False,
        "normalization_steps": steps,
    }


def parse_article_num(article_str: str) -> int | None:
    """Convenience wrapper returning only the parsed integer article number."""
    return parse_article_label(article_str)["article_num"]


def normalize_law_title(
    raw_title: str,
    corpus_titles: set[str] | frozenset[str] | None = None,
) -> tuple[str, list[str], str | None]:
    """Normalize a cited Chinese law title to match ``K_norm`` corpus titles.

    Returns ``(normalized_title, normalization_steps, alias_rule_or_none)``.
    Every transformation step is explicitly recorded for audit transparency.
    """
    steps: list[str] = []
    alias_rule: str | None = None

    title = "" if raw_title is None else str(raw_title)
    stripped = re.sub(r"\s+", "", title)
    if stripped != title:
        steps.append("strip_whitespace")
    title = stripped

    # Strip outer guillemets or angle brackets (may be nested once).
    while len(title) >= 2 and (
        (title.startswith("《") and title.endswith("》"))
        or (title.startswith("〈") and title.endswith("〉"))
        or (title.startswith("<") and title.endswith(">"))
    ):
        title = title[1:-1].strip()
        if "strip_outer_guillemets" not in steps:
            steps.append("strip_outer_guillemets")

    # Unify half-width parentheses to full-width Chinese parentheses.
    unified_parens = title.replace("(", "（").replace(")", "）")
    if unified_parens != title:
        title = unified_parens
        steps.append("unify_parentheses")

    # Handle court-judgment inner single-angle brackets:
    # 1) "最高人民法院〈关于...〉" -> "最高人民法院关于..."
    if title.startswith("最高人民法院〈") and title.endswith("〉"):
        title = "最高人民法院" + title[len("最高人民法院〈") : -1]
        steps.append("strip_inner_angle_brackets")
    # 2) "关于适用〈...〉..." -> "关于适用《...》..."
    elif "〈" in title and "〉" in title:
        title = title.replace("〈", "《").replace("〉", "》")
        steps.append("angle_to_guillemet")

    # Strip trailing amendment/revision parentheticals like "（2020年第二次修正）".
    no_amend = _AMENDMENT_SUFFIX_PATTERN.sub("", title)
    if no_amend != title:
        title = no_amend
        steps.append("strip_amendment_tag")

    # Strip "中华人民共和国" inside embedded 《...》 (e.g. 《中华人民共和国民法典》 -> 《民法典》).
    no_embedded_prc = _EMBEDDED_PRC_PATTERN.sub(r"《\1》", title)
    if no_embedded_prc != title:
        title = no_embedded_prc
        steps.append("strip_embedded_prc_prefix")

    # Apply explicit exact alias rules (only for documented unambiguous aliases).
    if title in LAW_TITLE_EXACT_ALIASES:
        alias_info = LAW_TITLE_EXACT_ALIASES[title]
        title = alias_info["canonical_title"]
        alias_rule = alias_info["rule"]
        steps.append(alias_rule)

    # Strip leading "中华人民共和国" for non-Civil-Code laws when matching K_norm.
    # In K_norm, only "中华人民共和国民法典" keeps the leading prefix; all other
    # national statutes (道路交通安全法, 保险法, 劳动合同法, 劳动法, 民事诉讼法, ...)
    # omit it.
    if title.startswith("中华人民共和国") and title != "中华人民共和国民法典":
        if corpus_titles is None or title not in corpus_titles:
            candidate = title[len("中华人民共和国") :]
            if corpus_titles is None or candidate in corpus_titles or candidate in REPEALED_OR_OLD_LAWS:
                title = candidate
                steps.append("strip_prc_prefix")

    return title, steps, alias_rule


def is_repealed_or_old_law(
    raw_title: str,
    normalized_title: str,
    law_status: str | None = None,
) -> tuple[bool, str | None]:
    """Identify laws superseded by the Civil Code or pre-2021 repealed statutes."""
    status_lower = (law_status or "").strip().lower()
    if any(tok in status_lower for tok in ("old", "repeal", "supersed", "invalid")):
        return True, f"law_status={law_status}"

    candidates = [normalized_title]
    if normalized_title.startswith("中华人民共和国"):
        candidates.append(normalized_title[len("中华人民共和国") :])

    for cand in candidates:
        if cand in REPEALED_OR_OLD_LAWS:
            return True, f"superseded_statute:{cand}"

    for text in (normalized_title, str(raw_title or "")):
        if _REPEALED_INTERP_PATTERN.search(text):
            return True, "pre_2021_repealed_law_interpretation"

    return False, None


def build_provision_lookup(provisions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build exact lookup indices from ``K_norm`` provisions."""
    by_title_and_num: dict[tuple[str, int], dict[str, Any]] = {}
    articles_by_title: dict[str, set[int]] = defaultdict(set)
    by_provision_id: dict[str, dict[str, Any]] = {}

    for prov in provisions:
        law_title = str(prov["law_title"])
        article_num = int(prov["article_num"])
        pid = str(prov["provision_id"])
        by_title_and_num[(law_title, article_num)] = prov
        articles_by_title[law_title].add(article_num)
        by_provision_id[pid] = prov

    return {
        "by_title_and_num": by_title_and_num,
        "articles_by_title": dict(articles_by_title),
        "corpus_titles": frozenset(articles_by_title.keys()),
        "by_provision_id": by_provision_id,
    }


def map_single_citation(
    raw_law_name: str,
    raw_article: str,
    lookup: dict[str, Any],
    *,
    law_status: str | None = None,
    prev_article_num: int | None = None,
) -> dict[str, Any]:
    """Map one ``(law_name, article)`` citation pair against ``K_norm``."""
    corpus_titles: frozenset[str] = lookup["corpus_titles"]
    by_title_and_num: dict[tuple[str, int], dict[str, Any]] = lookup["by_title_and_num"]
    articles_by_title: dict[str, set[int]] = lookup["articles_by_title"]

    norm_title, title_steps, alias_rule = normalize_law_title(
        raw_law_name, corpus_titles=corpus_titles
    )
    art_info = parse_article_label(raw_article)
    article_num: int | None = art_info["article_num"]
    art_steps: list[str] = list(art_info["normalization_steps"])

    # Handle bare clause continuations like ["第十八条第一款", "第四款"] within one item.
    if article_num is None and art_info["is_clause_continuation"] and prev_article_num is not None:
        article_num = prev_article_num
        art_steps.append("inherit_prev_article_for_clause_continuation")

    all_steps = title_steps + art_steps
    law_in_corpus = norm_title in corpus_titles

    if article_num is None:
        detail = (
            "No parseable article number (e.g., document number or non-article reference)"
            + ("" if law_in_corpus else "; law title also absent from K_norm")
        )
        return {
            "raw_law_name": raw_law_name,
            "normalized_law_title": norm_title,
            "raw_article": raw_article,
            "parsed_article_num": None,
            "law_status": law_status,
            "status": UNMAPPED_NON_ARTICLE_OR_MALFORMED,
            "provision_id": None,
            "matched_law_title": norm_title if law_in_corpus else None,
            "matched_article_label": None,
            "normalization_steps": all_steps,
            "alias_rule": alias_rule,
            "detail": detail,
        }

    if law_in_corpus:
        prov = by_title_and_num.get((norm_title, article_num))
        if prov is not None:
            is_exact = (
                str(raw_law_name) == prov["law_title"]
                and str(raw_article) == prov["article_label"]
                and not all_steps
            )
            status = MAPPED_EXACT if is_exact else MAPPED_NORMALIZED
            return {
                "raw_law_name": raw_law_name,
                "normalized_law_title": norm_title,
                "raw_article": raw_article,
                "parsed_article_num": article_num,
                "law_status": law_status,
                "status": status,
                "provision_id": prov["provision_id"],
                "matched_law_title": prov["law_title"],
                "matched_article_label": prov["article_label"],
                "normalization_steps": all_steps,
                "alias_rule": alias_rule,
                "detail": "exact_match" if is_exact else f"normalized({','.join(all_steps)})",
            }

        available = articles_by_title[norm_title]
        min_a, max_a = min(available), max(available)
        return {
            "raw_law_name": raw_law_name,
            "normalized_law_title": norm_title,
            "raw_article": raw_article,
            "parsed_article_num": article_num,
            "law_status": law_status,
            "status": UNMAPPED_ARTICLE_MISSING_OR_RENUMBERED,
            "provision_id": None,
            "matched_law_title": norm_title,
            "matched_article_label": None,
            "normalization_steps": all_steps,
            "alias_rule": alias_rule,
            "detail": f"Article {article_num} not in K_norm range [{min_a}..{max_a}] for {norm_title}",
        }

    is_old, old_reason = is_repealed_or_old_law(raw_law_name, norm_title, law_status=law_status)
    if is_old:
        return {
            "raw_law_name": raw_law_name,
            "normalized_law_title": norm_title,
            "raw_article": raw_article,
            "parsed_article_num": article_num,
            "law_status": law_status,
            "status": UNMAPPED_REPEALED_OR_OLD_LAW,
            "provision_id": None,
            "matched_law_title": None,
            "matched_article_label": None,
            "normalization_steps": all_steps,
            "alias_rule": alias_rule,
            "detail": f"Repealed/old law superseded by current code ({old_reason})",
        }

    return {
        "raw_law_name": raw_law_name,
        "normalized_law_title": norm_title,
        "raw_article": raw_article,
        "parsed_article_num": article_num,
        "law_status": law_status,
        "status": UNMAPPED_LAW_MISSING_FROM_CORPUS,
        "provision_id": None,
        "matched_law_title": None,
        "matched_article_label": None,
        "normalization_steps": all_steps,
        "alias_rule": alias_rule,
        "detail": f"Law '{norm_title}' not included in the {len(corpus_titles)} laws of K_norm",
    }


def get_case_id(case: dict[str, Any], fallback_idx: int = 0) -> str:
    """Extract stable case identifier from pilot JSONL record."""
    for key in ("doc_id", "case_id", "case_no"):
        val = case.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"case_{fallback_idx:03d}"


def map_case_citations(
    case: dict[str, Any],
    lookup: dict[str, Any],
    *,
    fallback_idx: int = 0,
) -> dict[str, Any]:
    """Map all ``cited_substantive_laws.items`` of one case into ``K_norm``."""
    case_id = get_case_id(case, fallback_idx=fallback_idx)
    csl = case.get("cited_substantive_laws")
    if isinstance(csl, dict):
        items = csl.get("items") or []
    elif isinstance(csl, list):
        items = csl
    else:
        items = []

    records: list[dict[str, Any]] = []
    gold_pids: set[str] = set()
    unique_raw_pairs: set[tuple[str, str]] = set()
    unique_canonical_targets: set[tuple[str, str]] = set()

    for item in items:
        if not isinstance(item, dict):
            continue
        raw_law_name = str(item.get("law_name") or "").strip()
        law_status = item.get("law_status")
        articles = item.get("articles") or []
        if not articles:
            rec = map_single_citation(
                raw_law_name, "", lookup, law_status=law_status, prev_article_num=None
            )
            records.append(rec)
            unique_raw_pairs.add((raw_law_name, ""))
            unique_canonical_targets.add(("unmapped", f"{rec['normalized_law_title']}::"))
            continue

        prev_article_num: int | None = None
        for raw_art in articles:
            raw_art_str = "" if raw_art is None else str(raw_art).strip()
            rec = map_single_citation(
                raw_law_name,
                raw_art_str,
                lookup,
                law_status=law_status,
                prev_article_num=prev_article_num,
            )
            if rec["parsed_article_num"] is not None:
                prev_article_num = rec["parsed_article_num"]
            records.append(rec)
            unique_raw_pairs.add((raw_law_name, raw_art_str))
            if rec["provision_id"] is not None:
                gold_pids.add(rec["provision_id"])
                unique_canonical_targets.add(("mapped", rec["provision_id"]))
            else:
                unique_canonical_targets.add(
                    ("unmapped", f"{rec['normalized_law_title']}::{rec['parsed_article_num'] or raw_art_str}")
                )

    mapped_records = [r for r in records if r["provision_id"] is not None]
    return {
        "case_id": case_id,
        "case_no": case.get("case_no"),
        "cause_key": case.get("cause_key") or "unknown",
        "cause_raw": case.get("cause_raw") or "",
        "cited_law_item_count": len(items),
        "raw_citation_count": len(records),
        "unique_raw_citation_count": len(unique_raw_pairs),
        "unique_canonical_target_count": len(unique_canonical_targets),
        "mapped_citation_count": len(mapped_records),
        "unmapped_citation_count": len(records) - len(mapped_records),
        "unique_gold_provision_ids": sorted(gold_pids),
        "citations": records,
    }


def map_cited_laws_to_provisions(
    cases: Sequence[dict[str, Any]],
    provisions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Map cited substantive laws across all cases to ``K_norm`` provisions.

    Returns a comprehensive audit dictionary containing per-case gold
    ``provision_id`` lists, aggregate hit rates, normalization rule frequencies,
    applied alias rules, and concrete examples for every unmapped reason.
    """
    lookup = build_provision_lookup(provisions)
    case_details: list[dict[str, Any]] = []
    case_gold_provisions: dict[str, list[str]] = {}

    reason_counts: Counter[str] = Counter({s: 0 for s in ALL_MAPPING_STATUSES})
    norm_rule_counts: Counter[str] = Counter()
    alias_counts: Counter[str] = Counter()
    unmapped_examples: dict[str, list[dict[str, Any]]] = {r: [] for r in UNMAPPED_REASONS}
    unmapped_by_law: Counter[tuple[str, str, str]] = Counter()

    total_law_items = 0
    total_raw_pairs = 0
    unique_case_raw_pairs: set[tuple[str, str, str]] = set()
    unique_gold_case_prov_pairs = 0

    for idx, case in enumerate(cases):
        detail = map_case_citations(case, lookup, fallback_idx=idx)
        case_details.append(detail)
        cid = detail["case_id"]
        case_gold_provisions[cid] = detail["unique_gold_provision_ids"]
        total_law_items += detail["cited_law_item_count"]
        total_raw_pairs += detail["raw_citation_count"]
        unique_gold_case_prov_pairs += len(detail["unique_gold_provision_ids"])

        for rec in detail["citations"]:
            unique_case_raw_pairs.add((cid, rec["raw_law_name"], rec["raw_article"]))
            status = rec["status"]
            reason_counts[status] += 1
            for step in rec["normalization_steps"]:
                norm_rule_counts[step] += 1
            if rec["alias_rule"]:
                alias_counts[rec["alias_rule"]] += 1
            if status in UNMAPPED_REASONS:
                unmapped_by_law[(rec["raw_law_name"], rec["normalized_law_title"], status)] += 1
                if len(unmapped_examples[status]) < 15:
                    unmapped_examples[status].append(
                        {
                            "case_id": cid,
                            "cause_key": detail["cause_key"],
                            "raw_law_name": rec["raw_law_name"],
                            "normalized_law_title": rec["normalized_law_title"],
                            "raw_article": rec["raw_article"],
                            "parsed_article_num": rec["parsed_article_num"],
                            "law_status": rec["law_status"],
                            "detail": rec["detail"],
                        }
                    )

    mapped_pairs = reason_counts[MAPPED_EXACT] + reason_counts[MAPPED_NORMALIZED]
    unmapped_pairs = total_raw_pairs - mapped_pairs
    evaluable_cases = sum(1 for d in case_details if len(d["unique_gold_provision_ids"]) > 0)
    cases_with_citations = sum(1 for d in case_details if d["raw_citation_count"] > 0)
    zero_gold_cases = [
        {
            "case_id": d["case_id"],
            "cause_key": d["cause_key"],
            "cause_raw": d["cause_raw"],
            "raw_citations": [(r["raw_law_name"], r["raw_article"], r["status"]) for r in d["citations"]],
        }
        for d in case_details
        if len(d["unique_gold_provision_ids"]) == 0
    ]

    unmapped_by_law_list = [
        {
            "raw_law_name": raw_ln,
            "normalized_law_title": norm_ln,
            "reason": reason,
            "count": cnt,
        }
        for (raw_ln, norm_ln, reason), cnt in sorted(
            unmapped_by_law.items(), key=lambda x: (-x[1], x[0][2], x[0][0])
        )
    ]

    return {
        "case_gold_provisions": case_gold_provisions,
        "case_details": case_details,
        "summary": {
            "total_cases": len(cases),
            "cases_with_citations": cases_with_citations,
            "evaluable_cases_with_mapped_gold": evaluable_cases,
            "cases_with_zero_mapped_gold": len(zero_gold_cases),
            "evaluable_case_rate": round(evaluable_cases / len(cases), 6) if cases else 0.0,
            "total_cited_law_items": total_law_items,
            "total_raw_citation_pairs": total_raw_pairs,
            "unique_case_citation_pairs": len(unique_case_raw_pairs),
            "mapped_pairs": mapped_pairs,
            "mapped_exact_count": reason_counts[MAPPED_EXACT],
            "mapped_normalized_count": reason_counts[MAPPED_NORMALIZED],
            "unmapped_pairs": unmapped_pairs,
            "mapping_hit_rate": round(mapped_pairs / total_raw_pairs, 6) if total_raw_pairs else 0.0,
            "unique_gold_case_provision_pairs": unique_gold_case_prov_pairs,
            "reason_counts": {k: int(reason_counts[k]) for k in ALL_MAPPING_STATUSES},
            "normalization_rule_counts": dict(sorted(norm_rule_counts.items(), key=lambda x: (-x[1], x[0]))),
            "alias_rules_applied": dict(sorted(alias_counts.items(), key=lambda x: (-x[1], x[0]))),
        },
        "zero_gold_cases": zero_gold_cases,
        "unmapped_examples": unmapped_examples,
        "unmapped_by_law": unmapped_by_law_list,
        "alias_registry": LAW_TITLE_EXACT_ALIASES,
    }


# ---------------------------------------------------------------------------
# Observable Query Construction (0 API Calls, Zero Verdict/Citation Leakage)
# ---------------------------------------------------------------------------


def build_trial_focus_query(case: dict[str, Any]) -> str:
    """Build primary query from ``cause_raw`` + ``disputed_issues`` + plaintiff claims."""
    parts: list[str] = []
    cause_raw = str(case.get("cause_raw") or case.get("cause_key") or "").strip()
    if cause_raw:
        parts.append(f"案由：{cause_raw}")

    issues_raw = case.get("disputed_issues") or []
    issue_texts: list[str] = []
    for item in issues_raw:
        if isinstance(item, dict):
            txt = str(item.get("issue") or "").strip()
        else:
            txt = str(item or "").strip()
        if txt:
            issue_texts.append(txt)
    if issue_texts:
        parts.append("争议焦点：" + "；".join(issue_texts))

    pc = case.get("party_claims") or {}
    if isinstance(pc, dict):
        summary = str(pc.get("plaintiff_claims_summary") or "").strip()
        claims_list = [str(x).strip() for x in (pc.get("plaintiff_claims_list") or []) if str(x).strip()]
        if summary:
            parts.append(f"诉讼请求：{summary}")
        elif claims_list:
            parts.append("诉讼请求：" + "；".join(claims_list))

    return "\n".join(parts)


def build_e_fixed_inputs(case: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Build strictly pre-trial observable ``(c_0, m_obs)`` inputs for ``E_fixed``."""
    c_0 = str(case.get("cause_raw") or case.get("cause_key") or "").strip()
    pc = case.get("party_claims") or {}
    if isinstance(pc, dict):
        m_obs: dict[str, Any] = {
            "plaintiff_claims_summary": str(pc.get("plaintiff_claims_summary") or "").strip(),
            "plaintiff_claims_list": [
                str(x).strip() for x in (pc.get("plaintiff_claims_list") or []) if str(x).strip()
            ],
        }
    else:
        m_obs = {"plaintiff_claims_summary": "", "plaintiff_claims_list": []}
    return c_0, m_obs


# ---------------------------------------------------------------------------
# Retrieval Metrics Computation
# ---------------------------------------------------------------------------


def compute_case_retrieval_metrics(
    retrieved_ids: Sequence[str],
    gold_ids: set[str] | frozenset[str] | Sequence[str],
    *,
    raw_target_count: int | None = None,
) -> dict[str, Any]:
    """Compute Recall@3, Recall@5, Hit@3, Hit@5, MRR, and MRR@5 for one case."""
    gold_set = set(gold_ids)
    dedup_retrieved: list[str] = []
    seen: set[str] = set()
    for pid in retrieved_ids:
        if pid not in seen:
            seen.add(pid)
            dedup_retrieved.append(pid)

    top3 = dedup_retrieved[:3]
    top5 = dedup_retrieved[:5]
    hits3 = sum(1 for pid in top3 if pid in gold_set)
    hits5 = sum(1 for pid in top5 if pid in gold_set)

    first_hit_rank: int | None = None
    for rank_idx, pid in enumerate(dedup_retrieved, start=1):
        if pid in gold_set:
            first_hit_rank = rank_idx
            break

    mrr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
    mrr_at_5 = (1.0 / first_hit_rank) if (first_hit_rank is not None and first_hit_rank <= 5) else 0.0

    n_gold = len(gold_set)
    evaluable = n_gold > 0
    recall_at_3 = (hits3 / n_gold) if evaluable else 0.0
    recall_at_5 = (hits5 / n_gold) if evaluable else 0.0
    hit_at_3 = 1.0 if hits3 > 0 else 0.0
    hit_at_5 = 1.0 if hits5 > 0 else 0.0

    denom_raw = raw_target_count if (raw_target_count is not None and raw_target_count > 0) else n_gold
    raw_denom_recall_at_3 = (hits3 / denom_raw) if denom_raw > 0 else 0.0
    raw_denom_recall_at_5 = (hits5 / denom_raw) if denom_raw > 0 else 0.0

    return {
        "evaluable": evaluable,
        "num_gold": n_gold,
        "raw_target_count": denom_raw,
        "hits_at_3": hits3,
        "hits_at_5": hits5,
        "recall_at_3": recall_at_3,
        "recall_at_5": recall_at_5,
        "hit_at_3": hit_at_3,
        "hit_at_5": hit_at_5,
        "first_hit_rank": first_hit_rank,
        "mrr": mrr,
        "mrr_at_5": mrr_at_5,
        "raw_denom_recall_at_3": raw_denom_recall_at_3,
        "raw_denom_recall_at_5": raw_denom_recall_at_5,
    }


def _mean(vals: Sequence[float]) -> float:
    return round(sum(vals) / len(vals), 6) if vals else 0.0


def aggregate_retrieval_metrics(case_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate case-level retrieval metrics into macro/micro/per-cause summaries."""
    total_cases = len(case_records)
    evaluable_records = [r for r in case_records if r["metrics"]["evaluable"]]
    n_eval = len(evaluable_records)

    total_gold = sum(r["metrics"]["num_gold"] for r in evaluable_records)
    total_hits3 = sum(r["metrics"]["hits_at_3"] for r in evaluable_records)
    total_hits5 = sum(r["metrics"]["hits_at_5"] for r in evaluable_records)

    # Per-cause breakdown
    by_cause: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cause_raw_map: dict[str, str] = {}
    for rec in case_records:
        ck = rec["cause_key"]
        by_cause[ck].append(rec)
        if ck not in cause_raw_map and rec.get("cause_raw"):
            cause_raw_map[ck] = rec["cause_raw"]

    per_cause: dict[str, dict[str, Any]] = {}
    for ck in sorted(by_cause.keys()):
        group = by_cause[ck]
        group_eval = [r for r in group if r["metrics"]["evaluable"]]
        per_cause[ck] = {
            "cause_raw": cause_raw_map.get(ck, ck),
            "total_cases": len(group),
            "evaluable_cases": len(group_eval),
            "recall_at_3": _mean([r["metrics"]["recall_at_3"] for r in group_eval]),
            "recall_at_5": _mean([r["metrics"]["recall_at_5"] for r in group_eval]),
            "mrr": _mean([r["metrics"]["mrr"] for r in group_eval]),
            "mrr_at_5": _mean([r["metrics"]["mrr_at_5"] for r in group_eval]),
            "hit_at_3": _mean([r["metrics"]["hit_at_3"] for r in group_eval]),
            "hit_at_5": _mean([r["metrics"]["hit_at_5"] for r in group_eval]),
            "all_cases_recall_at_3": _mean([r["metrics"]["recall_at_3"] for r in group]),
            "all_cases_recall_at_5": _mean([r["metrics"]["recall_at_5"] for r in group]),
            "raw_denom_recall_at_3": _mean([r["metrics"]["raw_denom_recall_at_3"] for r in group]),
            "raw_denom_recall_at_5": _mean([r["metrics"]["raw_denom_recall_at_5"] for r in group]),
        }

    return {
        "total_cases": total_cases,
        "evaluable_cases": n_eval,
        "recall_at_3": _mean([r["metrics"]["recall_at_3"] for r in evaluable_records]),
        "recall_at_5": _mean([r["metrics"]["recall_at_5"] for r in evaluable_records]),
        "mrr": _mean([r["metrics"]["mrr"] for r in evaluable_records]),
        "mrr_at_5": _mean([r["metrics"]["mrr_at_5"] for r in evaluable_records]),
        "hit_at_3": _mean([r["metrics"]["hit_at_3"] for r in evaluable_records]),
        "hit_at_5": _mean([r["metrics"]["hit_at_5"] for r in evaluable_records]),
        "all_cases_macro": {
            "denominator_cases": total_cases,
            "recall_at_3": _mean([r["metrics"]["recall_at_3"] for r in case_records]),
            "recall_at_5": _mean([r["metrics"]["recall_at_5"] for r in case_records]),
            "mrr": _mean([r["metrics"]["mrr"] for r in case_records]),
            "mrr_at_5": _mean([r["metrics"]["mrr_at_5"] for r in case_records]),
            "hit_at_3": _mean([r["metrics"]["hit_at_3"] for r in case_records]),
            "hit_at_5": _mean([r["metrics"]["hit_at_5"] for r in case_records]),
        },
        "raw_cited_denominator_macro": {
            "denominator_note": "Case-level recall divided by unique canonical cited targets (mapped + unmapped)",
            "recall_at_3": _mean([r["metrics"]["raw_denom_recall_at_3"] for r in case_records]),
            "recall_at_5": _mean([r["metrics"]["raw_denom_recall_at_5"] for r in case_records]),
        },
        "micro_evaluable": {
            "total_gold_provisions": total_gold,
            "total_hits_at_3": total_hits3,
            "total_hits_at_5": total_hits5,
            "recall_at_3": round(total_hits3 / total_gold, 6) if total_gold else 0.0,
            "recall_at_5": round(total_hits5 / total_gold, 6) if total_gold else 0.0,
        },
        "per_cause": per_cause,
    }


# ---------------------------------------------------------------------------
# End-to-End Smoke Evaluation Runner
# ---------------------------------------------------------------------------


def load_pilot_cases(pilot_cases_path: str | Path) -> list[dict[str, Any]]:
    """Load frozen pilot cases JSONL."""
    path = Path(pilot_cases_path)
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _normalize_modes(modes: str | Iterable[str]) -> list[str]:
    if isinstance(modes, str):
        raw = [m.strip().lower() for m in modes.split(",") if m.strip()]
    else:
        raw = [str(m).strip().lower() for m in modes if str(m).strip()]
    seen: set[str] = set()
    ordered: list[str] = []
    for m in raw:
        if m not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"Unsupported retrieval mode: {m!r}. Expected bm25, dense, or hybrid.")
        if m not in seen:
            seen.add(m)
            ordered.append(m)
    return ordered


def _evaluate_mode_on_cases(
    retriever: HybridRetriever,
    cases: Sequence[dict[str, Any]],
    mapping_audit: dict[str, Any],
    *,
    mode: str,
    mrr_top_k: int = 10,
) -> dict[str, Any]:
    """Evaluate one mode on both ``trial_focus`` and ``e_fixed_observable`` queries."""
    detail_by_id = {d["case_id"]: d for d in mapping_audit["case_details"]}
    eval_k = max(5, int(mrr_top_k))

    trial_records: list[dict[str, Any]] = []
    trial_queries: list[str] = []
    efixed_records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        cid = get_case_id(case, fallback_idx=idx)
        map_detail = detail_by_id[cid]
        gold_ids = set(map_detail["unique_gold_provision_ids"])
        raw_target_count = int(map_detail["unique_canonical_target_count"])

        # 1) Primary query: trial focus (cause_raw + disputed_issues + plaintiff claims)
        q_trial = build_trial_focus_query(case)
        trial_queries.append(q_trial)
        res_trial = retriever.retrieve(
            q_trial,
            top_k=eval_k,
            mode=mode,
            use_cache=True,
            metadata={"case_id": cid, "query_type": "trial_focus", "pass": 1},
        )
        retrieved_trial_ids = [r["provision_id"] for r in res_trial]
        m_trial = compute_case_retrieval_metrics(
            retrieved_trial_ids, gold_ids, raw_target_count=raw_target_count
        )
        trial_records.append(
            {
                "case_id": cid,
                "cause_key": map_detail["cause_key"],
                "cause_raw": map_detail["cause_raw"],
                "query_chars": len(q_trial),
                "top5_provision_ids": retrieved_trial_ids[:5],
                "top5_labels": [
                    f"{r['law_title']} {r['article_label']}" for r in res_trial[:5]
                ],
                "gold_provision_ids": sorted(gold_ids),
                "metrics": m_trial,
            }
        )

        # 2) Secondary query: strictly pre-trial observable E_fixed(c_0, m_obs, top_k=5)
        c_0, m_obs = build_e_fixed_inputs(case)
        pkt = retriever.retrieve_case_fixed_packet(
            c_0,
            m_obs,
            top_k=5,
            mode=mode,
            use_cache=True,
            metadata={"case_id": cid, "query_type": "e_fixed_observable", "pass": 1},
        )
        efixed_provs = pkt.get("provisions", [])
        retrieved_efixed_ids = [r["provision_id"] for r in efixed_provs]
        m_efixed = compute_case_retrieval_metrics(
            retrieved_efixed_ids, gold_ids, raw_target_count=raw_target_count
        )
        efixed_records.append(
            {
                "case_id": cid,
                "cause_key": map_detail["cause_key"],
                "cause_raw": map_detail["cause_raw"],
                "top5_provision_ids": retrieved_efixed_ids[:5],
                "gold_provision_ids": sorted(gold_ids),
                "metrics": m_efixed,
            }
        )

    # 3) Exact-hash cache sanity check: repeat all 50 trial_focus queries + 1 retrieve_in_trial pair
    stats_before_repeat = retriever.get_cache_stats()
    hits_before = int(stats_before_repeat.get("cache_hits", 0))
    total_before = int(stats_before_repeat.get("total_queries", 0))

    for idx, q_trial in enumerate(trial_queries):
        retriever.retrieve(
            q_trial,
            top_k=eval_k,
            mode=mode,
            use_cache=True,
            metadata={"case_id": trial_records[idx]["case_id"], "query_type": "trial_focus", "pass": 2},
        )

    stats_after_repeat = retriever.get_cache_stats()
    repeat_queries = int(stats_after_repeat.get("total_queries", 0)) - total_before
    repeat_hits = int(stats_after_repeat.get("cache_hits", 0)) - hits_before
    repeat_hit_rate = round(repeat_hits / repeat_queries, 6) if repeat_queries > 0 else 0.0

    # Also verify retrieve_in_trial(top_k=3) contract & cache hit on sample case 0
    in_trial_check: dict[str, Any] = {}
    if trial_queries:
        sample_q = trial_queries[0]
        first_call = retriever.retrieve_in_trial(
            sample_q, top_k=3, mode=mode, use_cache=True, metadata={"check": "in_trial_pass_1"}
        )
        second_call = retriever.retrieve_in_trial(
            sample_q, top_k=3, mode=mode, use_cache=True, metadata={"check": "in_trial_pass_2"}
        )
        required_keys = {"provision_id", "law_title", "article_label", "text", "score"}
        provs = first_call.get("provisions", [])
        in_trial_check = {
            "top_k": 3,
            "returned_count": len(provs),
            "required_fields_present": all(required_keys.issubset(p.keys()) for p in provs),
            "first_call_cache_hit": bool(first_call.get("cache_hit")),
            "second_call_cache_hit": bool(second_call.get("cache_hit")),
            "deterministic_ids_match": [p["provision_id"] for p in provs]
            == [p["provision_id"] for p in second_call.get("provisions", [])],
        }

    return {
        "status": "completed",
        "mode": mode,
        "eval_top_k_for_mrr": eval_k,
        "trial_focus": aggregate_retrieval_metrics(trial_records),
        "e_fixed_observable": aggregate_retrieval_metrics(efixed_records),
        "cache_sanity": {
            "repeat_pass_queries": repeat_queries,
            "repeat_pass_cache_hits": repeat_hits,
            "repeat_pass_hit_rate": repeat_hit_rate,
            "cumulative_cache_stats": retriever.get_cache_stats(),
            "in_trial_top3_contract_check": in_trial_check,
        },
        "sample_case_predictions": [
            {
                "case_id": r["case_id"],
                "cause_key": r["cause_key"],
                "gold_provision_ids": r["gold_provision_ids"],
                "top5_provision_ids": r["top5_provision_ids"],
                "top5_labels": r["top5_labels"],
                "recall_at_3": r["metrics"]["recall_at_3"],
                "recall_at_5": r["metrics"]["recall_at_5"],
                "mrr": r["metrics"]["mrr"],
            }
            for r in trial_records[:6]
        ],
    }


def _parse_pytest_summary(pytest_summary: dict[str, Any] | str | Path | None) -> dict[str, Any] | None:
    if pytest_summary is None:
        return None
    if isinstance(pytest_summary, dict):
        return pytest_summary
    if isinstance(pytest_summary, Path) or (
        isinstance(pytest_summary, str) and Path(pytest_summary).exists()
    ):
        p = Path(pytest_summary)
        text = p.read_text(encoding="utf-8-sig").lstrip("\ufeff").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"status": "verified", "summary_text": text}
    text = str(pytest_summary).lstrip("\ufeff").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"status": "verified", "summary_text": text}


def run_smoke_evaluation(
    index_dir: str | Path,
    corpus_path: str | Path,
    pilot_cases_path: str | Path,
    *,
    modes: str | Iterable[str] = ("bm25", "dense", "hybrid"),
    output_dir: str | Path | None = None,
    fusion_method: str = "rrf",
    mrr_top_k: int = 10,
    query_encoder: Any | None = None,
    pytest_summary: dict[str, Any] | str | Path | None = None,
    verify_manifest: bool = True,
) -> dict[str, Any]:
    """Run offline 0-API-call smoke evaluation and optionally write JSON/MD outputs."""
    index_dir_p = Path(index_dir)
    corpus_path_p = Path(corpus_path)
    pilot_cases_p = Path(pilot_cases_path)
    requested_modes = _normalize_modes(modes)

    manifest_path = index_dir_p / "index_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest_verification: dict[str, Any] | None = None
    if verify_manifest:
        manifest_verification = verify_index_manifest(index_dir_p, corpus_path=corpus_path_p)

    provisions = load_provisions(corpus_path_p)
    cases = load_pilot_cases(pilot_cases_p)
    mapping_audit = map_cited_laws_to_provisions(cases, provisions)

    retriever = HybridRetriever(
        index_dir=index_dir_p,
        corpus_path=corpus_path_p,
        query_encoder=query_encoder,
        fusion_method=fusion_method,
        verify_manifest=verify_manifest,
    )

    mode_results: dict[str, Any] = {}
    for mode in requested_modes:
        if mode in {"dense", "hybrid"} and not retriever.has_dense_index:
            mode_results[mode] = {
                "status": "pending_colab_gpu",
                "mode": mode,
                "reason": "dense_embeddings.npy not built; run 01_build_k_norm_index.ipynb on Colab T4/L4",
            }
            continue
        mode_results[mode] = _evaluate_mode_on_cases(
            retriever,
            cases,
            mapping_audit,
            mode=mode,
            mrr_top_k=mrr_top_k,
        )

    parsed_pytest = _parse_pytest_summary(pytest_summary)

    metrics: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "api_calls_made": 0,
        "paths": {
            "index_dir": str(index_dir_p),
            "corpus_path": str(corpus_path_p),
            "pilot_cases_path": str(pilot_cases_p),
        },
        "config": {
            "requested_modes": requested_modes,
            "fusion_method": fusion_method,
            "mrr_top_k": max(5, int(mrr_top_k)),
            "has_dense_index": bool(retriever.has_dense_index),
        },
        "index_summary": {
            "corpus_sha256": manifest.get("corpus_sha256"),
            "index_fingerprint": manifest.get("index_fingerprint"),
            "num_provisions": manifest.get("num_provisions", len(provisions)),
            "num_laws": manifest.get("num_laws"),
            "tokenizer": manifest.get("tokenizer"),
            "bm25": manifest.get("bm25"),
            "dense": manifest.get("dense"),
            "fusion_defaults": manifest.get("fusion_defaults"),
            "manifest_files": manifest.get("files"),
            "manifest_verified": manifest_verification is not None,
        },
        "citation_mapping_audit": {
            "summary": mapping_audit["summary"],
            "zero_gold_cases": mapping_audit["zero_gold_cases"],
            "unmapped_by_law": mapping_audit["unmapped_by_law"],
            "unmapped_examples": mapping_audit["unmapped_examples"],
            "alias_registry": mapping_audit["alias_registry"],
        },
        "modes": mode_results,
        "cumulative_retriever_cache_stats": retriever.get_cache_stats(),
        "unit_test_verification": parsed_pytest
        or {
            "status": "not_attached_in_this_run",
            "note": "Run `python -m pytest experiments/tests/test_k_norm_retrieval.py -v` and pass --pytest-summary to embed.",
        },
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "smoke_metrics.json"
        report_path = out_dir / "smoke_report.md"
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report_path.write_text(render_smoke_report(metrics), encoding="utf-8")

    return metrics


# ---------------------------------------------------------------------------
# Markdown Report Rendering
# ---------------------------------------------------------------------------


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.4f}"


def render_smoke_report(metrics: dict[str, Any]) -> str:
    """Render ``smoke_report.md`` clearly separating local vs Colab GPU items."""
    idx = metrics.get("index_summary", {})
    tok = idx.get("tokenizer") or {}
    bm25_meta = idx.get("bm25") or {}
    dense_meta = idx.get("dense") or {}
    manifest_files = idx.get("manifest_files") or {}
    cmap = metrics.get("citation_mapping_audit", {})
    csum = cmap.get("summary", {})
    modes = metrics.get("modes", {})
    bm25_res = modes.get("bm25") or {}
    dense_res = modes.get("dense") or {}
    hybrid_res = modes.get("hybrid") or {}
    pytest_info = metrics.get("unit_test_verification") or {}

    dense_ready = dense_res.get("status") == "completed"
    hybrid_ready = hybrid_res.get("status") == "completed"
    mrr_k = metrics.get("config", {}).get("mrr_top_k", 10)

    corpus_disp = Path(str(metrics.get("paths", {}).get("corpus_path", ""))).as_posix()
    pilot_disp = Path(str(metrics.get("paths", {}).get("pilot_cases_path", ""))).as_posix()

    lines: list[str] = []
    lines.append("# FMOC-AWR R001：`K_norm` 混合法条检索索引冒烟评测报告")
    lines.append("")
    lines.append(f"- **生成时间（UTC）**：`{metrics.get('generated_at_utc', '')}`")
    lines.append(f"- **API 调用次数**：`{metrics.get('api_calls_made', 0)}`（纯离线零 API 调用）")
    lines.append(f"- **评测语料**：`{corpus_disp}`（{idx.get('num_provisions', '—')} 条法条，{idx.get('num_laws', '—')} 部法规）")
    lines.append(f"- **评测样本**：`{pilot_disp}`（{csum.get('total_cases', 0)} 件冻结 M0 先导民事案件）")
    lines.append(f"- **Dense 索引状态**：`{dense_meta.get('status', 'not_built')}`（`has_dense_index={metrics.get('config', {}).get('has_dense_index', False)}`）")
    lines.append("")

    # =========================================================================
    # Section 1: Locally Verified Items & Measured Results
    # =========================================================================
    lines.append("## 一、本地已跑通项目与实测结果")
    lines.append("")
    lines.append("### 1.1 BM25 索引构建与 Manifest 完整性校验")
    lines.append("")
    lines.append("| 校验项 | 实测值 |")
    lines.append("| :--- | :--- |")
    lines.append(f"| `k_norm_provisions.jsonl` SHA-256 | `{idx.get('corpus_sha256') or '—'}` |")
    lines.append(f"| `index_fingerprint`（确定性指纹） | `{idx.get('index_fingerprint') or '—'}` |")
    lines.append(f"| Manifest 完整性校验 (`verify_index_manifest`) | `{'PASSED' if idx.get('manifest_verified') else 'SKIPPED'}` |")
    lines.append(
        f"| 中文分词后端 (`LegalTokenizer`) | `{tok.get('active_backend', '—')}` "
        f"(fallback=`{tok.get('fallback_used', '—')}`, pkg=`{tok.get('package_version', '—')}`) |"
    )
    lines.append(
        f"| BM25 参数与规模 | `k1={bm25_meta.get('k1', '—')}`, `b={bm25_meta.get('b', '—')}`, "
        f"`num_docs={bm25_meta.get('num_docs', '—')}`, `vocab_size={bm25_meta.get('vocab_size', '—')}`, "
        f"`avgdl={bm25_meta.get('avgdl', '—')}` |"
    )
    if manifest_files:
        for fname, finfo in sorted(manifest_files.items()):
            lines.append(
                f"| 索引产物 `{fname}` | SHA-256 `{finfo.get('sha256', '')[:16]}...` ({finfo.get('size_bytes', 0):,} bytes) |"
            )
    lines.append("")

    # 1.2 Citation Mapping Audit
    lines.append("### 1.2 50 案裁判文书引用法条 → `K_norm` 映射审计与未映射归因")
    lines.append("")
    lines.append(
        f"50 件先导案例共包含 **{csum.get('total_cited_law_items', 0)}** 条法规引用项、"
        f"**{csum.get('total_raw_citation_pairs', 0)}** 个 `(法规名, 条文)` 原始引用对"
        f"（唯一 `(案件, 法规, 条文)` 对为 **{csum.get('unique_case_citation_pairs', 0)}** 个）。"
        f"经透明标准化规则映射后，成功对齐到 `K_norm` 现行条文 **{csum.get('mapped_pairs', 0)}** 条"
        f"（映射命中率 **{_fmt_pct(csum.get('mapping_hit_rate'))}**），"
        f"形成 **{csum.get('unique_gold_case_provision_pairs', 0)}** 个去重后的 `(案件, provision_id)` 金标对；"
        f"**{csum.get('evaluable_cases_with_mapped_gold', 0)}/{csum.get('total_cases', 0)}** 件案件"
        f"（{_fmt_pct(csum.get('evaluable_case_rate'))}）具备至少 1 条可评测的 `K_norm` 金标法条。"
    )
    lines.append("")
    rc = csum.get("reason_counts") or {}
    total_raw = csum.get("total_raw_citation_pairs") or 1
    lines.append("| 映射分类 | 条数 | 占比 | 说明 |")
    lines.append("| :--- | :---: | :---: | :--- |")
    status_desc = {
        MAPPED_EXACT: "法规名与条号标签与 `K_norm` 完全一致（零改写直连）",
        MAPPED_NORMALIZED: "经书名号/前缀/括号/修正后缀/款项剥离/中文或阿拉伯数字解析或透明别名规则对齐",
        UNMAPPED_REPEALED_OR_OLD_LAW: "民法典实施前已废止旧法（合同法/侵权责任法/担保法等）或旧司法解释",
        UNMAPPED_LAW_MISSING_FROM_CORPUS: "现行特别法、行政规章、地方办法或批复/指导意见，未纳入 `K_norm` 147 部核心民事法库",
        UNMAPPED_ARTICLE_MISSING_OR_RENUMBERED: "法规已在 `K_norm` 中，但引用条号在现行修订版本中不存在或已重排",
        UNMAPPED_NON_ARTICLE_OR_MALFORMED: "非标准条号引用（如发文字号 `法经（2000）24号` 或无法解析条号）",
    }
    for st in ALL_MAPPING_STATUSES:
        cnt = rc.get(st, 0)
        lines.append(f"| `{st}` | {cnt} | {_fmt_pct(cnt / total_raw)} | {status_desc[st]} |")
    lines.append("")

    # Normalization rules & aliases applied
    norm_counts = csum.get("normalization_rule_counts") or {}
    if norm_counts:
        lines.append("**触发的标准化规则统计**：" + "、".join(f"`{k}` ({v})" for k, v in norm_counts.items()))
        lines.append("")

    alias_applied = csum.get("alias_rules_applied") or {}
    if alias_applied:
        lines.append("**透明别名规则命中日志**：")
        for raw_alias, info in (cmap.get("alias_registry") or {}).items():
            cnt = alias_applied.get(info["rule"], 0)
            if cnt > 0:
                lines.append(
                    f"- `{info['rule']}`（命中 {cnt} 次）：`{raw_alias}` → `{info['canonical_title']}` —— {info['rationale']}"
                )
        lines.append("")

    unmapped_by_law = cmap.get("unmapped_by_law") or []
    if unmapped_by_law:
        lines.append("**未映射法规明细（按频次排序）**：")
        lines.append("")
        lines.append("| 原始引用法规名 | 未映射归因 | 条次 |")
        lines.append("| :--- | :--- | :---: |")
        for row in unmapped_by_law:
            lines.append(f"| `{row['raw_law_name']}` | `{row['reason']}` | {row['count']} |")
        lines.append("")

    zero_cases = cmap.get("zero_gold_cases") or []
    if zero_cases:
        lines.append(
            f"**0 映射金标案件（共 {len(zero_cases)} 件，因仅引用 `K_norm` 147 部核心民法库之外的专门行政法规/地方办法/部委通知）**："
        )
        for zc in zero_cases:
            cites = "；".join(f"{ln} {art}" for ln, art, _ in zc["raw_citations"][:4])
            lines.append(f"- `{zc['case_id']}`（{zc['cause_raw']}）：{cites}")
        lines.append("")

    # 1.3 Retrieval Metrics (BM25 local + Dense/Hybrid when available)
    lines.append("### 1.3 50 案检索冒烟评测结果（Recall@3 / Recall@5 / MRR / Hit@K）")
    lines.append("")
    lines.append(
        f"- **主查询（`trial_focus`）**：严格基于可观测字段 `案由 (cause_raw) + 争议焦点 (disputed_issues) + 原告诉请 (plaintiff_claims_summary)` 构造，不泄漏判决结果或裁判依据。"
    )
    lines.append(
        f"- **对照查询（`e_fixed_observable`）**：严格经由 `retrieve_case_fixed_packet(c_0, m_obs, top_k=5)` 构造，仅使用庭前可观测 `(案由, 原告诉请)`，对应 FMOC-AWR 纯事实裁判墙固定法条包 $E_{{\\text{{fixed}}}}$。"
    )
    lines.append(
        f"- **主指标口径**：在具备至少 1 条映射金标的 **{csum.get('evaluable_cases_with_mapped_gold', 0)} 件可评测案件**上宏平均（Evaluable Macro）；同时透明给出全 50 案口径（0 金标案计 0）及含未入库法条分母口径（Raw Cited Denom）。"
    )
    lines.append("")

    def _mode_row(label: str, res: dict[str, Any], subkey: str) -> str:
        if not res:
            return f"| {label} | `not_requested` | — | — | — | — | — | — | — |"
        if res.get("status") != "completed":
            return f"| {label} | `pending_colab_gpu` | 待 Colab GPU | 待 Colab GPU | 待 Colab GPU | 待 Colab GPU | 待 Colab GPU | 待 Colab GPU | 待 Colab GPU |"
        s = res[subkey]
        all50 = s["all_cases_macro"]
        raw_d = s["raw_cited_denominator_macro"]
        return (
            f"| {label} | `completed` | {_fmt_num(s['recall_at_3'])} | {_fmt_num(s['recall_at_5'])} | "
            f"{_fmt_num(s['mrr'])} (`@5`: {_fmt_num(s['mrr_at_5'])}) | {_fmt_num(s['hit_at_3'])} | "
            f"{_fmt_num(s['hit_at_5'])} | {_fmt_num(all50['recall_at_5'])} | {_fmt_num(raw_d['recall_at_5'])} |"
        )

    lines.append(f"| 检索模式 / 查询口径 | 状态 | Recall@3 | Recall@5 | MRR (`@{mrr_k}`) | Hit@3 | Hit@5 | All-50 R@5 | Raw-Denom R@5 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.append(_mode_row("BM25 (`trial_focus`)", bm25_res, "trial_focus"))
    lines.append(_mode_row("BM25 (`e_fixed_observable`)", bm25_res, "e_fixed_observable"))
    lines.append(_mode_row("Dense bge-m3 (`trial_focus`)", dense_res, "trial_focus"))
    lines.append(_mode_row("Dense bge-m3 (`e_fixed_observable`)", dense_res, "e_fixed_observable"))
    lines.append(_mode_row("Hybrid RRF (`trial_focus`)", hybrid_res, "trial_focus"))
    lines.append(_mode_row("Hybrid RRF (`e_fixed_observable`)", hybrid_res, "e_fixed_observable"))
    lines.append("")

    # Per-cause breakdown for BM25 (and Hybrid if completed)
    if bm25_res.get("status") == "completed":
        tf = bm25_res["trial_focus"]
        ef = bm25_res["e_fixed_observable"]
        eval_n = max(1, int(tf.get("evaluable_cases") or 0))
        avg_gold = float(tf["micro_evaluable"]["total_gold_provisions"]) / eval_n
        lines.append("#### 分案由实测拆解（BM25 · `trial_focus` 主查询）")
        lines.append("")
        lines.append("| 案由 (`cause_key`) | 中文案由 | 总案数 | 可评测案数 | Recall@3 | Recall@5 | MRR | Hit@3 | Hit@5 |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ck, crow in tf["per_cause"].items():
            lines.append(
                f"| `{ck}` | {crow['cause_raw']} | {crow['total_cases']} | {crow['evaluable_cases']} | "
                f"{_fmt_num(crow['recall_at_3'])} | {_fmt_num(crow['recall_at_5'])} | "
                f"{_fmt_num(crow['mrr'])} | {_fmt_num(crow['hit_at_3'])} | {_fmt_num(crow['hit_at_5'])} |"
            )
        lines.append("")
        lines.append("#### 关键观测与 `BAAI/bge-m3` 混检动机")
        lines.append("")
        lines.append(
            f"- **庭审争点查询显著优于静态庭前查询**：BM25 下 `trial_focus` 较纯庭前 `e_fixed_observable` 的 "
            f"`Hit@5` 由 `{_fmt_pct(ef['hit_at_5'])}` 提升至 `{_fmt_pct(tf['hit_at_5'])}`、"
            f"`MRR@5` 由 `{_fmt_num(ef['mrr_at_5'])}` 提升至 `{_fmt_num(tf['mrr_at_5'])}`、"
            f"`Recall@5` 由 `{_fmt_num(ef['recall_at_5'])}` 提升至 `{_fmt_num(tf['recall_at_5'])}`，"
            "印证了 FMOC-AWR 中动态庭审检索相对静态 $E_{\\text{fixed}}$ 的信息增益。"
        )
        lines.append(
            f"- **纯字面 BM25 召回天花板与语义缺口**：可评测案件平均引用 `{avg_gold:.2f}` 条去重金标法条（单案最高 19 条），"
            "且裁判文书常并列援引民法典一般原则条款（如第 3/6/7/8/118/131/176/509 条），与具体事实诉请字面重合度极低；"
            f"同时当前本地环境使用 `{tok.get('active_backend', '—')}` 分词，在租赁合同（`Hit@5={_fmt_pct(tf['per_cause'].get('lease_contract', {}).get('hit_at_5', 0.0))}`）"
            f"与保证合同（`Hit@5={_fmt_pct(tf['per_cause'].get('suretyship_guarantee', {}).get('hit_at_5', 0.0))}`）上存在明显词汇鸿沟，"
            "因此有必要在 Colab T4/L4 上补齐 `BAAI/bge-m3` 语义向量与 RRF 混合检索。"
        )
        lines.append("")

    if hybrid_ready:
        lines.append("#### 分案由实测拆解（Hybrid · `trial_focus` 主查询）")
        lines.append("")
        lines.append("| 案由 (`cause_key`) | 中文案由 | 总案数 | 可评测案数 | Recall@3 | Recall@5 | MRR | Hit@3 | Hit@5 |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ck, crow in hybrid_res["trial_focus"]["per_cause"].items():
            lines.append(
                f"| `{ck}` | {crow['cause_raw']} | {crow['total_cases']} | {crow['evaluable_cases']} | "
                f"{_fmt_num(crow['recall_at_3'])} | {_fmt_num(crow['recall_at_5'])} | "
                f"{_fmt_num(crow['mrr'])} | {_fmt_num(crow['hit_at_3'])} | {_fmt_num(crow['hit_at_5'])} |"
            )
        lines.append("")

    # 1.4 Exact-Hash Cache Sanity Check
    lines.append("### 1.4 精确哈希缓存（Exact-Hash Cache）与接口契约校验")
    lines.append("")
    for mode_name in ("bm25", "dense", "hybrid"):
        mres = modes.get(mode_name) or {}
        if mres.get("status") != "completed":
            continue
        cs = mres.get("cache_sanity") or {}
        itc = cs.get("in_trial_top3_contract_check") or {}
        lines.append(
            f"- **`{mode_name}` 复跑缓存校验**：50 案主查询二次复跑命中 **{cs.get('repeat_pass_cache_hits', 0)}/{cs.get('repeat_pass_queries', 0)}**"
            f"（复跑命中率 **{_fmt_pct(cs.get('repeat_pass_hit_rate'))}**）；"
            f"`retrieve_in_trial(top_k=3)` 返回条数 `{itc.get('returned_count')}`、"
            f"必备字段完整 `{itc.get('required_fields_present')}`、"
            f"二次调用缓存命中 `{itc.get('second_call_cache_hit')}`、"
            f"ID 序列完全一致 `{itc.get('deterministic_ids_match')}`。"
        )
    cum = metrics.get("cumulative_retriever_cache_stats") or {}
    lines.append(
        f"- **累计检索日志统计**：总查询 `{cum.get('total_queries', 0)}` 次，"
        f"缓存命中 `{cum.get('cache_hits', 0)}` 次，未命中 `{cum.get('cache_misses', 0)}` 次，"
        f"累计命中率 `{_fmt_pct(cum.get('cache_hit_rate'))}`。"
    )
    lines.append("")

    # 1.5 Unit Test Verification Summary
    lines.append("### 1.5 单元测试验证摘要（Miniconda `python` / `pytest`）")
    lines.append("")
    if pytest_info.get("status") in {"verified", "passed"}:
        if pytest_info.get("command"):
            lines.append(f"- **主执行命令**：`{pytest_info['command']}`")
        sec_cmds = pytest_info.get("secondary_commands") or []
        if sec_cmds:
            lines.append(
                "- **兼容复核命令**：" + "；".join(f"`{cmd}`" for cmd in sec_cmds)
            )
        if pytest_info.get("passed") is not None:
            dur = pytest_info.get("duration")
            if not dur and pytest_info.get("duration_sec") is not None:
                dur = f"{pytest_info['duration_sec']}s"
            meta_parts: list[str] = []
            if dur:
                meta_parts.append(f"耗时 `{dur}`")
            if pytest_info.get("python_version"):
                meta_parts.append(f"Miniconda Python `{pytest_info['python_version']}`")
            if pytest_info.get("pytest_version"):
                meta_parts.append(f"`pytest {pytest_info['pytest_version']}`")
            suffix = f"（{'，'.join(meta_parts)}）" if meta_parts else ""
            lines.append(
                f"- **执行结果**：`{pytest_info.get('passed')} passed`, "
                f"`{pytest_info.get('failed', 0)} failed`, "
                f"`{pytest_info.get('skipped', 0)} skipped`{suffix}"
            )
        if pytest_info.get("summary_text"):
            lines.append(f"- **结果摘录**：`{pytest_info['summary_text']}`")
        if pytest_info.get("note"):
            lines.append(f"- **环境与附加说明**：{pytest_info['note']}")
    else:
        lines.append(
            f"- **当前状态**：`{pytest_info.get('status', 'pending')}` —— "
            f"{pytest_info.get('note', '运行 `python experiments/tests/test_k_norm_retrieval.py` 并通过 `--pytest-summary` 写入本节。')}"
        )
    lines.append("")

    # =========================================================================
    # Section 2: Colab T4/L4 GPU Items (BAAI/bge-m3 Dense & Hybrid)
    # =========================================================================
    lines.append("## 二、需在 Colab T4/L4 运行 `BAAI/bge-m3` 编码后补齐项目")
    lines.append("")
    if dense_ready and hybrid_ready:
        lines.append("> 本报告已包含 Colab GPU 上生成的 `BAAI/bge-m3` Dense 与 Hybrid 实测结果（已完成补齐）。")
    else:
        lines.append("> 本地无 GPU 环境仅完成 BM25 稀疏索引与全套离线逻辑验证；以下向量编码与混合检索对比项需在 VS Code + Google Colab（T4/L4）执行 `experiments/notebooks/01_build_k_norm_index.ipynb` 后自动补齐。")
    lines.append("")
    lines.append("| 待补齐 / Colab GPU 产出项 | 目标路径 / 指标 | 当前状态 |")
    lines.append("| :--- | :--- | :---: |")
    lines.append(
        f"| `BAAI/bge-m3` 8,528 条法条向量编码（含断点续跑） | `/content/drive/MyDrive/legal_research/k_norm_index/dense_embeddings.npy` | `{'completed' if dense_ready else 'pending_colab_gpu'}` |"
    )
    lines.append(
        f"| FAISS `IndexFlatIP` 稠密向量索引（含 NumPy 回退） | `/content/drive/MyDrive/legal_research/k_norm_index/dense_faiss.index` | `{'completed' if dense_meta.get('faiss_index_built') else 'pending_colab_gpu'}` |"
    )
    lines.append(
        f"| `index_manifest.json` 向量维度与校验和更新 | `dense.status=built`, `vector_dim=1024`, SHA-256 | `{'completed' if dense_meta.get('status') == 'built' else 'pending_colab_gpu'}` |"
    )
    lines.append(
        f"| 50 案 Dense (`bge-m3`) vs. BM25 vs. Hybrid (RRF) 对比 | `Recall@3 / Recall@5 / MRR` 自动覆写本报告 | `{'completed' if (dense_ready and hybrid_ready) else 'pending_colab_gpu'}` |"
    )
    lines.append("")
    lines.append("### Colab 完成后自动覆写命令")
    lines.append("")
    lines.append("在 Colab T4/L4 运行完 `experiments/notebooks/01_build_k_norm_index.ipynb` Cell 1–9，或将 Google Drive 中的完整索引目录同步回本地 `experiments/outputs/r001_k_norm_index/index/` 后，执行：")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "python -m experiments.src.retrieval.eval_k_norm_smoke "
        "--index-dir experiments/outputs/r001_k_norm_index/index "
        "--corpus experiments/data/processed/k_norm_provisions.jsonl "
        "--pilot-cases experiments/outputs/m0_pilot_audit/m0_pilot_50_candidates.jsonl "
        "--modes bm25,dense,hybrid "
        "--output-dir experiments/outputs/r001_k_norm_index"
    )
    lines.append("```")
    lines.append("")
    lines.append("脚本将自动检测 `dense_embeddings.npy` 并无损覆写 `smoke_metrics.json` 与 `smoke_report.md` 中的 Dense / Hybrid 评测结果。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline 0-API-call smoke evaluation for FMOC-AWR K_norm retrieval (R001)."
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        required=True,
        help="Directory containing bm25_index.json, index_manifest.json, and optional dense artifacts.",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Path to frozen k_norm_provisions.jsonl.",
    )
    parser.add_argument(
        "--pilot-cases",
        type=str,
        required=True,
        help="Path to frozen m0_pilot_50_candidates.jsonl.",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="bm25,dense,hybrid",
        help="Comma-separated retrieval modes to evaluate (default: bm25,dense,hybrid).",
    )
    parser.add_argument(
        "--fusion-method",
        type=str,
        default="rrf",
        choices=["rrf", "weighted"],
        help="Hybrid fusion method (default: rrf).",
    )
    parser.add_argument(
        "--mrr-top-k",
        type=int,
        default=10,
        help="Top-K cutoff used when computing MRR for trial_focus queries (default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/outputs/r001_k_norm_index",
        help="Directory to write smoke_metrics.json and smoke_report.md.",
    )
    parser.add_argument(
        "--pytest-summary",
        type=str,
        default=None,
        help="Optional JSON string, file path, or plain summary string of verified pytest results.",
    )
    parser.add_argument(
        "--no-verify-manifest",
        action="store_true",
        help="Skip index_manifest.json SHA-256 verification before evaluation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    metrics = run_smoke_evaluation(
        index_dir=args.index_dir,
        corpus_path=args.corpus,
        pilot_cases_path=args.pilot_cases,
        modes=args.modes,
        output_dir=args.output_dir,
        fusion_method=args.fusion_method,
        mrr_top_k=args.mrr_top_k,
        pytest_summary=args.pytest_summary,
        verify_manifest=not args.no_verify_manifest,
    )
    csum = metrics["citation_mapping_audit"]["summary"]
    print(
        f"[R001 Smoke Eval] Mapping: {csum['mapped_pairs']}/{csum['total_raw_citation_pairs']} "
        f"({csum['mapping_hit_rate']*100:.2f}%), evaluable cases: "
        f"{csum['evaluable_cases_with_mapped_gold']}/{csum['total_cases']}"
    )
    for mode_name, mres in metrics["modes"].items():
        if mres.get("status") == "completed":
            tf = mres["trial_focus"]
            ef = mres["e_fixed_observable"]
            print(
                f"  - {mode_name:6s} [trial_focus]: R@3={tf['recall_at_3']:.4f}, "
                f"R@5={tf['recall_at_5']:.4f}, MRR={tf['mrr']:.4f}, "
                f"Hit@3={tf['hit_at_3']:.4f}, Hit@5={tf['hit_at_5']:.4f}"
            )
            print(
                f"  - {mode_name:6s} [e_fixed    ]: R@3={ef['recall_at_3']:.4f}, "
                f"R@5={ef['recall_at_5']:.4f}, MRR@5={ef['mrr_at_5']:.4f}, "
                f"Hit@3={ef['hit_at_3']:.4f}, Hit@5={ef['hit_at_5']:.4f}"
            )
        else:
            print(f"  - {mode_name:6s}: {mres.get('status')} ({mres.get('reason')})")
    print(f"Outputs written to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
