"""Filter, enrich and rank collected civil judgments.

Unified pipeline for remote (MNBVC) and local-inbox documents:

hard filters -> five-section slicing -> legal era -> cited laws ->
outcome -> exception keywords -> exception_score -> per-cause ranking.

Outputs
-------
experiments/data/processed/judgments_pilot_candidates.jsonl  (target 120, <=20/cause)
experiments/data/raw/judgments_pool_candidates.jsonl         (<=1200, <=200/cause)
experiments/data/processed/judgments_stats.json              (all counters)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from judgment_rules import (  # noqa: E402
    CAUSE_KEYS,
    coarse_outcome,
    extract_cited_laws,
    extract_case_no,
    five_sections,
    has_absent_defendant,
    is_first_instance,
    make_doc_id,
    normalize_text,
    ARTICLE_CITE_RE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "experiments" / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "experiments" / "data" / "processed"
REMOTE_IN = RAW_DIR / "judgments_remote_candidates.jsonl"
INBOX_IN = RAW_DIR / "judgments_inbox_candidates.jsonl"
POOL_OUT = RAW_DIR / "judgments_pool_candidates.jsonl"
PILOT_OUT = PROCESSED_DIR / "judgments_pilot_candidates.jsonl"
STATS_OUT = PROCESSED_DIR / "judgments_stats.json"

MIN_CHARS, MAX_CHARS = 1500, 15000
PILOT_PER_CAUSE = 20
POOL_PER_CAUSE = 200
SUPPORTED_CAP_RATIO = 0.70

# ---------------------------------------------------------------------------
# legal era
# ---------------------------------------------------------------------------

POST_LAW_MARKERS = (
    "民法典",
    "合同编通则",
    "担保制度",
    "时间效力",
    "民间借贷案件适用法律",
    "买卖合同纠纷案件适用法律",
    "劳动争议案件适用法律问题的解释（一）",
    "城镇房屋租赁合同",
    "道路交通事故损害赔偿",
    "人身损害赔偿",
    "民事诉讼证据",
)
OLD_LAW_MARKERS = (
    "合同法",
    "担保法",
    "物权法",
    "侵权责任法",
    "民法通则",
    "民法总则",
    "婚姻法",
    "继承法",
)


def tag_legal_era(year: Optional[int], cited: List[str]) -> str:
    # Temporal labels only describe the date, never the applicable substantive law.
    if year is None:
        return "unknown"
    if year >= 2021:
        return "post_civil_code"
    legacy = {"合同法", "担保法", "物权法", "侵权责任法", "民法通则", "婚姻法", "继承法"}
    if any(title.removeprefix("中华人民共和国") in legacy for title in cited):
        return "pre_civil_code"
    return "unknown"


def extract_judgment_date(text: str):
    """Only accept dates near a judicial signature, before any appended statutes."""
    body = re.split(r"附[：:]?(?:相关)?(?:法律|法条|法律条文|法律法规)", text, maxsplit=1)[0]
    pattern = r"([二〇零一二三四五六七八九0-9]{4})年\s*([一二三四五六七八九十0-9]{1,3})月\s*([一二三四五六七八九十0-9]{1,3})日"
    trans = str.maketrans("二〇零一三四五六七八九", "20013456789")
    for match in reversed(list(re.finditer(pattern, body))):
        context = body[max(0,match.start()-150):match.start()]
        if not re.search(r"审\s*判\s*(?:长|员)|人民陪审员|法\s*官", context):
            continue
        year = match.group(1).translate(trans)
        if len(year) == 4 and year.isdigit() and 1949 <= int(year) <= 2026:
            return int(year), match.group(0), "judicial_signature"
    return None, None, "unverified"


def legal_application(reasoning: str):
    # Citation in court reasoning is evidence to review, not an adjudicated legal conclusion.
    old_titles = ("中华人民共和国合同法", "中华人民共和国担保法", "中华人民共和国侵权责任法", "中华人民共和国物权法", "中华人民共和国民法通则")
    old = [name for name in old_titles if f"《{name}》" in reasoning]
    civil = bool(re.search(r"《中华人民共和国民法典》", reasoning))
    temporal = "时间效力" in reasoning
    if old and civil: status = "mixed_citations_review"
    elif old: status = "legacy_citations_review"
    elif civil: status = "civil_code_cited_review"
    else: status = "other_or_unresolved_review"
    return {"status": status, "legacy_laws_in_reasoning": old,
            "civil_code_in_reasoning": civil, "temporal_interpretation_mentioned": temporal,
            "human_review_required": True}

# ---------------------------------------------------------------------------
# exception keyword enrichment
# ---------------------------------------------------------------------------

EXCEPTION_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "private_lending": (
        "LPR", "贷款市场报价利率", "利率上限", "四倍", "转贷", "职业放贷", "砍头息",
        "高利贷", "逾期利息", "违约金", "诉讼时效", "虚假诉讼", "保证", "担保",
        "夫妻共同债务", "砍头息",
    ),
    "sales_contract": (
        "检验期", "质量异议", "所有权保留", "违约金调整", "过分高于", "定金",
        "合同解除", "逾期付款", "对账单", "送货单", "增值税专用发票", "质量瑕疵",
        "减价", "退货",
    ),
    "labor_dispute": (
        "二倍工资", "双倍工资", "仲裁时效", "竞业限制", "违法解除", "经济补偿",
        "赔偿金", "加班费", "未签订书面劳动合同", "工伤", "社会保险", "年休假",
        "调岗", "规章制度",
    ),
    "lease_contract": (
        "装饰装修", "残值", "转租", "占有使用费", "优先购买权", "押金",
        "违约金", "合同解除", "腾退", "租金", "免租期", "房屋返还",
    ),
    "motor_vehicle_tort": (
        "交强险", "商业三者险", "免责条款", "提示说明义务", "挂靠", "好意同乘",
        "追偿", "责任比例", "鉴定意见", "误工费", "护理费", "伤残赔偿金",
        "精神损害", "车辆贬值",
    ),
    "suretyship_guarantee": (
        "一般保证", "连带责任保证", "先诉抗辩权", "保证期间", "诉讼时效",
        "主合同变更", "公司决议", "对外担保", "追偿权", "保证责任", "担保物权",
        "最高额保证", "保证合同无效",
    ),
}

INTERP_HINT = re.compile(r"(解释|规定|批复|纪要|意见)")


def exception_hits(cause: str, text: str) -> List[str]:
    hits = []
    for kw in EXCEPTION_KEYWORDS.get(cause, ()):
        if kw in text and kw not in hits:
            hits.append(kw)
    return hits


def score_exception(cause: str, text: str, cited: List[str], era: str,
                    sections: Dict[str, str]) -> Tuple[float, List[str]]:
    hits = exception_hits(cause, text)
    score = 1.0
    score += min(len(hits), 6) * 1.0
    if any(INTERP_HINT.search(c) for c in cited):
        score += 1.5
    if era == "post_civil_code":
        score += 1.0
    if all(len(sections.get(k, "")) >= 100
           for k in ("plaintiff_claims", "defendant_defense", "court_facts",
                     "court_reasoning", "verdict")):
        score += 0.5
    return round(score, 2), hits


# ---------------------------------------------------------------------------
# parsing / filtering
# ---------------------------------------------------------------------------

def iter_records(paths: List[Path]):
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def filter_documents(records, verbose: bool = True):
    rejects = Counter()
    passed: List[Dict] = []
    per_cause_input = Counter()

    for rec in records:
        text = normalize_text(str(rec.get("text") or ""))
        case_no = extract_case_no(text, fallback=str(rec.get("case_no") or ""))
        cause = rec.get("cause_key")
        per_cause_input[cause] += 1

        if not (MIN_CHARS <= len(text) <= MAX_CHARS):
            rejects["bad_length"] += 1
            continue
        if not is_first_instance(case_no):
            rejects["not_first_instance_civil_judgment"] += 1
            continue
        head = text[:400]
        compact = re.sub(r"\s+", "", text[:800])
        if ("民事裁定书" in compact or "民事调解书" in compact
                or "裁定如下" in text[:2000]):
            rejects["ruling_or_mediation"] += 1
            continue
        if has_absent_defendant(text):
            rejects["absent_or_no_defense"] += 1
            continue
        if cause not in CAUSE_KEYS:
            rejects["cause_not_target"] += 1
            continue

        sections = five_sections(text)
        if sections is None:
            rejects["five_sections_or_article_citation_missing"] += 1
            continue

        cited = extract_cited_laws(text)
        year, judgment_date_text, date_source = extract_judgment_date(text)
        era = tag_legal_era(year, cited) if year is not None else "unknown"
        application = legal_application(sections["court_reasoning"])
        score, hits = score_exception(cause, text, cited, era, sections)
        outcome = coarse_outcome(sections["verdict"])

        passed.append({
            "doc_id": make_doc_id(text),
            "case_no": case_no,
            "cause_key": cause,
            "cause_raw": rec.get("cause_raw") or cause,
            "judgment_year": year,
            "judgment_date_text": judgment_date_text,
            "judgment_date_source": date_source,
            "legal_application": application,
            "legal_era": era,
            "source_name": rec.get("source_name") or "unknown",
            "outcome_coarse": outcome,
            "cited_laws": cited,
            "exception_hits": hits,
            "exception_score": score,
            "sections": sections,
            "full_text": text,
        })

    # dedupe: exact text first, then normalized case number keeping best score
    passed.sort(key=lambda d: (d["exception_score"], d["judgment_year"] or 0), reverse=True)
    seen_text = set()
    seen_case = set()
    unique: List[Dict] = []
    for doc in passed:
        if doc["doc_id"] in seen_text:
            rejects["duplicate_text"] += 1
            continue
        if doc["case_no"] in seen_case:
            rejects["duplicate_case_no"] += 1
            continue
        seen_text.add(doc["doc_id"])
        seen_case.add(doc["case_no"])
        unique.append(doc)

    if verbose:
        print(f"[filter] input={sum(per_cause_input.values())} passed={len(unique)} "
              f"rejects={dict(rejects)}")
    return unique, rejects, per_cause_input


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

def select_pilot(pool: List[Dict], per_cause: int = PILOT_PER_CAUSE) -> List[Dict]:
    by_cause: Dict[str, List[Dict]] = defaultdict(list)
    for doc in pool:
        by_cause[doc["cause_key"]].append(doc)

    selected: List[Dict] = []
    for cause, docs in by_cause.items():
        docs.sort(key=lambda d: (d["legal_era"] == "post_civil_code", d["exception_score"], d["judgment_year"] or 0,
                                 len(d["full_text"])), reverse=True)
        cap = int(per_cause * SUPPORTED_CAP_RATIO)
        chosen: List[Dict] = []
        supported = 0
        for doc in docs:
            if len(chosen) >= per_cause:
                break
            if doc["outcome_coarse"] == "supported" and supported >= cap:
                continue
            chosen.append(doc)
            if doc["outcome_coarse"] == "supported":
                supported += 1
        # top up if the cap left us short
        if len(chosen) < per_cause:
            chosen_ids = {d["doc_id"] for d in chosen}
            for doc in docs:
                if len(chosen) >= per_cause:
                    break
                if doc["doc_id"] not in chosen_ids:
                    chosen.append(doc)
        selected.extend(chosen)
    return selected


def select_pool(all_docs: List[Dict], per_cause: int = POOL_PER_CAUSE) -> List[Dict]:
    by_cause: Dict[str, List[Dict]] = defaultdict(list)
    for doc in all_docs:
        by_cause[doc["cause_key"]].append(doc)
    out: List[Dict] = []
    for cause, docs in by_cause.items():
        docs.sort(key=lambda d: (d["legal_era"] == "post_civil_code", d["exception_score"], d["judgment_year"] or 0),
                  reverse=True)
        out.extend(docs[:per_cause])
    return out


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_stats(all_docs: List[Dict], pool: List[Dict], pilot: List[Dict],
                rejects: Counter, per_cause_input: Counter) -> Dict:
    per_cause: Dict[str, Dict] = {}
    for cause in CAUSE_KEYS:
        docs = [d for d in all_docs if d["cause_key"] == cause]
        era = Counter(d["legal_era"] for d in docs)
        outcome = Counter(d["outcome_coarse"] for d in docs)
        years = Counter(d["judgment_year"] for d in docs if d["judgment_year"])
        per_cause[cause] = {
            "input": per_cause_input.get(cause, 0),
            "qualified": len(docs),
            "pilot": sum(1 for d in pilot if d["cause_key"] == cause),
            "pool": sum(1 for d in pool if d["cause_key"] == cause),
            "post_civil_code": era.get("post_civil_code", 0),
            "pre_civil_code": era.get("pre_civil_code", 0),
            "unknown_era": era.get("unknown", 0),
            "supported": outcome.get("supported", 0),
            "partially_supported": outcome.get("partially_supported", 0),
            "dismissed": outcome.get("dismissed", 0),
            "unknown_outcome": outcome.get("unknown", 0),
            "top_years": dict(sorted(years.items(), reverse=True)[:8]),
            "mean_exception_score": round(
                sum(d["exception_score"] for d in docs) / len(docs), 2) if docs else 0,
        }

    gaps = {
        cause: max(0, 20 - info["post_civil_code"])
        for cause, info in per_cause.items()
    }
    return {
        "generated_at": __import__("datetime").date.today().isoformat(),
        "legal_application_pilot": dict(Counter(d["legal_application"]["status"] for d in pilot)),
        "judgment_date_source_pilot": dict(Counter(d["judgment_date_source"] for d in pilot)),
        "human_legal_review_required": True,
        "total_input": sum(per_cause_input.values()),
        "total_qualified": len(all_docs),
        "pool_size": len(pool),
        "pilot_size": len(pilot),
        "rejections": dict(rejects),
        "per_cause": per_cause,
        "post_civil_code_gap_to_20": gaps,
        "sources": dict(Counter(d["source_name"] for d in all_docs)),
        "supported_share_pilot": round(
            sum(1 for d in pilot if d["outcome_coarse"] == "supported") / len(pilot), 3
        ) if pilot else 0,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Filter and rank civil judgments")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    records = list(iter_records([REMOTE_IN, INBOX_IN]))
    print(f"[filter] loaded {len(records)} raw candidates "
          f"({REMOTE_IN.name} + {INBOX_IN.name})")
    all_docs, rejects, per_cause_input = filter_documents(records, verbose=not args.quiet)

    pool = select_pool(all_docs)
    pilot = select_pilot(pool)
    write_jsonl(POOL_OUT, pool)
    write_jsonl(PILOT_OUT, pilot)
    stats = build_stats(all_docs, pool, pilot, rejects, per_cause_input)
    STATS_OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[filter] pool {len(pool)} -> {POOL_OUT}")
    print(f"[filter] pilot {len(pilot)} -> {PILOT_OUT}")
    for cause, info in stats["per_cause"].items():
        print(f"  {cause:22s} q={info['qualified']:4d} pilot={info['pilot']:2d} "
              f"post={info['post_civil_code']:3d} pre={info['pre_civil_code']:3d} "
              f"sup/part/dis={info['supported']}/{info['partially_supported']}/{info['dismissed']}")
    print("[filter] rejection counts:", stats["rejections"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
