"""Deterministic legal-text inspection and verbatim-evidence grounding verification.

All checks in this module are pure, deterministic, and zero-network. They never
guess missing information and serve as hard guardrails alongside dual-model review.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Date parsing (judicial signature + court_facts inventory)
# ---------------------------------------------------------------------------

_ZH_DIGIT = {"零": 0, "〇": 0, "O": 0, "o": 0, "一": 1, "二": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_YEAR_TRANS = str.maketrans("二〇零一三四五六七八九Oo", "2001345678900")

SIGNATURE_DATE_RE = re.compile(
    r"([二〇零一二三四五六七八九Oo0-9]{4})年\s*([一二三四五六七八九十0-9]{1,3})月\s*([一二三四五六七八九十0-9]{1,3})日"
)
SIGNATURE_ROLE_RE = re.compile(r"审\s*判\s*(?:长|员)|人民陪审员|法\s*官")
APPENDIX_SPLIT_RE = re.compile(r"附[：:]?(?:相关)?(?:法律|法条|法律条文|法律法规)")

FACT_DATE_RE = re.compile(
    r"(?<!\d)(19\d{2}|20[0-2]\d)年(?:\s*(\d{1,2})月)?(?:\s*(\d{1,2})日)?"
)

# Background/meta date contexts excluded from raw fact-year heuristic buckets
BACKGROUND_DATE_HINTS = (
    "出生", "生于", "身份证", "施行", "修正", "修订", "颁布", "印发", "法释",
    "注册成立", "登记成立", "营业执照", "核准日期", "公布", "实施",
)

# Procedural 2021 mentions (filing, trial, hearing, preservation, etc.)
PROCEDURAL_2021_HINTS = (
    "起诉", "诉至", "诉称", "立案", "受理", "开庭", "审理", "送达", "庭审",
    "法庭辩论", "反诉状", "财产保全", "诉前保全", "裁定书", "民事裁定",
    "申请仲裁", "仲裁申请", "撤诉", "举证期限", "起诉状", "传票",
)

# Substantive 2021 event hints (contracting, performance, breach, accident, termination, payment)
SUBSTANTIVE_2021_HINTS = (
    "发生", "碰撞", "相撞", "交通事故", "受伤", "住院", "治疗", "伤残", "停工留薪",
    "借款", "出借", "转账", "偿还", "还款", "欠款", "逾期", "到期", "代偿", "提前到期",
    "签订", "订立", "协议", "购买", "供货", "送货", "交付", "退货", "对账", "结算",
    "解除", "离职", "辞退", "辞职", "入职", "工伤", "发放工资", "工资", "劳动关系",
    "承租", "出租", "退租", "搬离", "腾退", "暂停营业", "违约", "租金", "占有使用", "过户",
)

# ---------------------------------------------------------------------------
# Substantive / repealed / procedural law patterns
# ---------------------------------------------------------------------------

# Carefully excludes 劳动合同法 via (?<!劳动)合同法 and handles missing closing 》 OCR typos.
REPEALED_OLD_LAW_RE = re.compile(
    r"(?:《)?(?:中华人民共和国)?("
    r"(?<!劳动)合同法|"
    r"担保法|"
    r"侵权责任法|"
    r"物权法|"
    r"民法通则|"
    r"民法总则|"
    r"婚姻法|"
    r"继承法"
    r")(?:》|第[一二三四五六七八九十百千零〇两0-9]+条|若干|解释|司法解释|实施)"
)

REPEALED_OLD_INTERP_RE = re.compile(
    r"适用《?(?:中华人民共和国)?(?:(?<!劳动)合同法|担保法|侵权责任法|物权法|民法通则|婚姻法)》?"
    r"[^。\n]{0,30}(?:解释|规定|意见)"
)

CIVIL_CODE_RE = re.compile(r"《?中华人民共和国民法典(?:法)?》?")
TEMPORAL_INTERP_RE = re.compile(r"时间效力")

CURRENT_SPECIAL_SUBSTANTIVE_RE = re.compile(
    r"《?(?:中华人民共和国)?(?:"
    r"劳动合同法实施条例|劳动合同法|劳动法|道路交通安全法|保险法|"
    r"工伤保险条例|机动车交通事故责任强制保险条例|"
    r"最高人民法院关于审理民间借贷案件适用法律若干问题的规定|"
    r"最高人民法院关于审理买卖合同纠纷案件适用法律问题的解释|"
    r"最高人民法院关于审理劳动争议案件适用法律问题的解释|"
    r"最高人民法院关于审理城镇房屋租赁合同纠纷案件具体应用法律若干问题的解释|"
    r"最高人民法院关于审理道路交通事故损害赔偿案件适用法律若干问题的解释|"
    r"最高人民法院关于审理人身损害赔偿案件适用法律若干问题的解释|"
    r"最高人民法院关于适用[《〈]?中华人民共和国民法典[》〉]?有关担保制度的解释|"
    r"最高人民法院关于新民间借贷司法解释适用范围问题的批复"
    r")》?"
)

PROCEDURAL_LAW_RE = re.compile(
    r"民事诉讼法|民事诉讼诉讼法|诉讼费用|民事诉讼证据|人民陪审员法|简易程序|"
    r"最高人民法院关于适用[《〈]?中华人民共和国民事诉讼法[》〉]?的解释|"
    r"最高人民法院关于适用的解释"
)

HIDDEN_DEFAULT_RE = re.compile(
    r"民事诉讼法(?:》)?[^。\n]{0,100}第一百四十四条|"
    r"经本院合法传唤[^。\n]{0,30}无正当理由拒不到庭|"
    r"未到庭参加诉讼|未到庭应诉|缺席判决|缺席审理"
)

ARTICLE_CITE_FULL_RE = re.compile(
    r"《([^》\n]{2,80})》\s*(第[一二三四五六七八九十百千零〇两0-9]+条"
    r"(?:第[一二三四五六七八九十0-9]+款)?(?:第[一二三四五六七八九十0-9]+项)?"
    r"(?:[、，,]\s*第[一二三四五六七八九十百千零〇两0-9]+条"
    r"(?:第[一二三四五六七八九十0-9]+款)?(?:第[一二三四五六七八九十0-9]+项)?)*)"
)


def parse_zh_int_small(token: str) -> Optional[int]:
    token = token.strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if token == "十":
        return 10
    if "十" in token:
        parts = token.split("十", 1)
        tens = _ZH_DIGIT.get(parts[0], 1) if parts[0] else 1
        ones = _ZH_DIGIT.get(parts[1], 0) if parts[1] else 0
        return tens * 10 + ones
    digits = []
    for ch in token:
        if ch not in _ZH_DIGIT:
            return None
        digits.append(str(_ZH_DIGIT[ch]))
    return int("".join(digits)) if digits else None


def parse_signature_judgment_date(full_text: str) -> Dict[str, Optional[str]]:
    """Extract exact ISO YYYY-MM-DD judgment date strictly near judicial signature."""
    body = APPENDIX_SPLIT_RE.split(full_text, maxsplit=1)[0]
    for match in reversed(list(SIGNATURE_DATE_RE.finditer(body))):
        ctx_before = body[max(0, match.start() - 160): match.start()]
        if not SIGNATURE_ROLE_RE.search(ctx_before):
            continue
        year_s = match.group(1).translate(_ZH_YEAR_TRANS)
        month = parse_zh_int_small(match.group(2))
        day = parse_zh_int_small(match.group(3))
        if (
            len(year_s) == 4
            and year_s.isdigit()
            and month is not None
            and 1 <= month <= 12
            and day is not None
            and 1 <= day <= 31
        ):
            year = int(year_s)
            if 1949 <= year <= 2026:
                snippet = body[max(0, match.start() - 50): min(len(body), match.end() + 30)]
                return {
                    "iso_date": f"{year:04d}-{month:02d}-{day:02d}",
                    "raw_text": match.group(0),
                    "source": "judicial_signature",
                    "verbatim_quote": snippet.strip(),
                }
    return {
        "iso_date": None,
        "raw_text": None,
        "source": "unverified",
        "verbatim_quote": None,
    }


def inspect_reasoning_laws(reasoning: str) -> Dict[str, Any]:
    """Deterministically inspect statutes cited inside `本院认为`."""
    old_matches: List[str] = []
    for m in REPEALED_OLD_LAW_RE.finditer(reasoning):
        hit = m.group(0).strip()
        if hit not in old_matches:
            old_matches.append(hit)
    for m in REPEALED_OLD_INTERP_RE.finditer(reasoning):
        hit = m.group(0).strip()
        if hit not in old_matches:
            old_matches.append(hit)

    has_civil_code = bool(CIVIL_CODE_RE.search(reasoning))
    has_temporal_interp = bool(TEMPORAL_INTERP_RE.search(reasoning))
    special_matches = sorted({m.group(0).strip("《》") for m in CURRENT_SPECIAL_SUBSTANTIVE_RE.finditer(reasoning)})

    article_citations: List[Dict[str, str]] = []
    substantive_titles: List[str] = []
    procedural_titles: List[str] = []
    for m in ARTICLE_CITE_FULL_RE.finditer(reasoning):
        law_title = m.group(1).strip()
        articles = m.group(2).strip()
        article_citations.append({
            "law_name": law_title,
            "articles": articles,
            "verbatim_quote": m.group(0).strip(),
        })
        if PROCEDURAL_LAW_RE.search(law_title):
            if law_title not in procedural_titles:
                procedural_titles.append(law_title)
        else:
            if law_title not in substantive_titles:
                substantive_titles.append(law_title)

    has_current_substantive = bool(
        (has_civil_code or special_matches or substantive_titles) and not old_matches
    )
    # Exclude cases whose ONLY non-procedural citation is the temporal interpretation itself
    non_temporal_subst = [t for t in substantive_titles if "时间效力" not in t]
    if not non_temporal_subst and not has_civil_code and not special_matches:
        has_current_substantive = False

    return {
        "repealed_old_law_hits": old_matches,
        "has_old_law_in_reasoning": bool(old_matches),
        "has_civil_code_in_reasoning": has_civil_code,
        "has_temporal_interpretation_in_reasoning": has_temporal_interp,
        "current_special_laws_in_reasoning": special_matches,
        "substantive_titles_with_articles": non_temporal_subst,
        "procedural_titles_with_articles": procedural_titles,
        "article_citations": article_citations,
        "has_current_substantive_law": has_current_substantive,
        "is_procedural_only_reasoning": not non_temporal_subst and not old_matches and not has_civil_code and not special_matches,
    }


def inspect_court_facts_dates(court_facts: str) -> Dict[str, Any]:
    """Deterministically inventory date mentions in `court_facts`."""
    all_mentions: List[Dict[str, Any]] = []
    non_bg_years: List[int] = []
    substantive_2021_mentions: List[Dict[str, Any]] = []
    procedural_2021_mentions: List[Dict[str, Any]] = []

    for m in FACT_DATE_RE.finditer(court_facts):
        year = int(m.group(1))
        ctx = court_facts[max(0, m.start() - 20): min(len(court_facts), m.end() + 30)].replace("\n", " ")
        is_bg = any(h in ctx for h in BACKGROUND_DATE_HINTS)
        item = {
            "year": year,
            "date_text": m.group(0),
            "context": ctx.strip(),
            "is_background_hint": is_bg,
        }
        all_mentions.append(item)
        if not is_bg:
            non_bg_years.append(year)
            if year >= 2021:
                has_subst = any(h in ctx for h in SUBSTANTIVE_2021_HINTS)
                has_proc = any(h in ctx for h in PROCEDURAL_2021_HINTS)
                if has_subst and not (has_proc and not has_subst):
                    substantive_2021_mentions.append(item)
                elif has_proc:
                    procedural_2021_mentions.append(item)
                else:
                    substantive_2021_mentions.append(item)

    if not non_bg_years:
        rough_bucket = "no_fact_year"
    elif min(non_bg_years) >= 2021:
        rough_bucket = "strict_2021_plus_years"
    elif max(non_bg_years) >= 2021:
        rough_bucket = "cross_2021_years"
    else:
        rough_bucket = "pre_2021_years_only"

    return {
        "non_background_min_year": min(non_bg_years) if non_bg_years else None,
        "non_background_max_year": max(non_bg_years) if non_bg_years else None,
        "rough_year_bucket": rough_bucket,
        "substantive_2021_count": len(substantive_2021_mentions),
        "procedural_2021_count": len(procedural_2021_mentions),
        "substantive_2021_samples": substantive_2021_mentions[:5],
        "procedural_2021_samples": procedural_2021_mentions[:3],
        "total_date_mentions": len(all_mentions),
    }


def run_deterministic_checks(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Run all deterministic checks on a qualified judgment document."""
    full_text = str(doc.get("full_text") or "")
    sections = doc.get("sections") or {}
    reasoning = str(sections.get("court_reasoning") or "")
    facts = str(sections.get("court_facts") or "")
    defense = str(sections.get("defendant_defense") or "")
    verdict = str(sections.get("verdict") or "")

    sig_date = parse_signature_judgment_date(full_text)
    law_info = inspect_reasoning_laws(reasoning)
    fact_dates = inspect_court_facts_dates(facts)

    default_hits: List[str] = []
    for m in HIDDEN_DEFAULT_RE.finditer(full_text):
        hit = m.group(0).strip()
        if hit not in default_hits:
            default_hits.append(hit)
    has_hidden_default = bool(default_hits)

    # Check truncation / very short core sections
    short_sections = [
        k for k in ("plaintiff_claims", "defendant_defense", "court_facts", "court_reasoning", "verdict")
        if len(str(sections.get(k) or "").strip()) < 30
    ]

    return {
        "doc_id": doc["doc_id"],
        "case_no": doc.get("case_no"),
        "cause_key": doc.get("cause_key"),
        "full_text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "char_len": len(full_text),
        "signature_date": sig_date,
        "reasoning_laws": law_info,
        "court_facts_dates": fact_dates,
        "has_hidden_default_defect": has_hidden_default,
        "hidden_default_hits": default_hits[:5],
        "short_sections": short_sections,
        "defense_char_len": len(defense.strip()),
        "verdict_char_len": len(verdict.strip()),
    }


# ---------------------------------------------------------------------------
# Verbatim evidence grounding verification (anti-hallucination guardrail)
# ---------------------------------------------------------------------------

_PUNCT_NORM_MAP = str.maketrans({
    "，": ",", "。": ".", "；": ";", "：": ":", "（": "(", "）": ")",
    "“": '"', "”": '"', "‘": "'", "’": "'", "、": ",",
})


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _loose_compact(text: str) -> str:
    s = _compact(text).translate(_PUNCT_NORM_MAP)
    return s


def quote_in_source(quote: Optional[str], full_text: str) -> Tuple[bool, str]:
    """Verify whether an LLM-supplied verbatim quote truly occurs in `full_text`."""
    if not quote or len(quote.strip()) < 4:
        return False, "empty_or_too_short"
    q_clean = quote.strip().strip("“”\"'「」『』")
    if q_clean in full_text:
        return True, "exact_match"
    if _compact(q_clean) in _compact(full_text):
        return True, "whitespace_normalized_match"
    if _loose_compact(q_clean) in _loose_compact(full_text):
        return True, "punctuation_normalized_match"
    # Handle explicit ellipsis segments ("..." or "……") only if all segments >= 6 chars exist in order
    if "..." in q_clean or "……" in q_clean:
        segs = [s.strip() for s in re.split(r"\.{3,}|…+", q_clean) if len(s.strip()) >= 6]
        if segs:
            hay = _loose_compact(full_text)
            pos = 0
            ok = True
            for seg in segs:
                idx = hay.find(_loose_compact(seg), pos)
                if idx == -1:
                    ok = False
                    break
                pos = idx + len(_loose_compact(seg))
            if ok:
                return True, "ellipsis_segments_in_order_match"
    return False, "not_found_in_source"


def verify_extraction_grounding(parsed: Dict[str, Any], full_text: str) -> Dict[str, Any]:
    """Verify every verbatim quote in a normalized extraction payload against `full_text`."""
    checks: List[Dict[str, Any]] = []

    def _check(field_name: str, quote: Optional[str], critical: bool) -> None:
        if quote is None:
            checks.append({
                "field": field_name,
                "critical": critical,
                "matched": False,
                "match_type": "missing_quote",
                "quote_preview": None,
            })
            return
        ok, mtype = quote_in_source(quote, full_text)
        checks.append({
            "field": field_name,
            "critical": critical,
            "matched": ok,
            "match_type": mtype,
            "quote_preview": quote[:80],
        })

    if parsed["judgment_date"]["iso_date"]:
        _check("judgment_date", parsed["judgment_date"]["verbatim_quote"], critical=True)

    for idx, ev in enumerate(parsed["key_fact_dates"]["events"][:8]):
        _check(f"key_fact_dates.events[{idx}]", ev.get("verbatim_quote"), critical=(idx == 0))

    for idx, law in enumerate(parsed["cited_substantive_laws"]["items"][:8]):
        _check(f"cited_substantive_laws.items[{idx}]", law.get("verbatim_quote"), critical=(idx == 0))

    for idx, iss in enumerate(parsed["disputed_issues"][:6]):
        _check(f"disputed_issues[{idx}]", iss.get("verbatim_quote"), critical=False)

    _check("party_claims.plaintiff", parsed["party_claims"]["plaintiff_verbatim_quote"], critical=False)
    if parsed["party_claims"]["defendant_defense_summary"]:
        _check("party_claims.defendant", parsed["party_claims"]["defendant_verbatim_quote"], critical=False)
    _check("verdict_result", parsed["verdict_result"]["verbatim_quote"], critical=True)

    total = len(checks)
    matched = sum(1 for c in checks if c["matched"])
    critical_checks = [c for c in checks if c["critical"]]
    critical_failed = [c for c in critical_checks if not c["matched"]]
    ungrounded = [c for c in checks if not c["matched"]]

    return {
        "total_quotes_checked": total,
        "matched_quotes": matched,
        "grounding_rate": round(matched / total, 4) if total else 0.0,
        "critical_quotes_all_matched": len(critical_failed) == 0 and len(critical_checks) > 0,
        "critical_failed_fields": [c["field"] for c in critical_failed],
        "ungrounded_details": ungrounded,
    }


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
