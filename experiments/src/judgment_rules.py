"""Shared rules for Chinese civil first-instance judgment collection / filtering.

Only public, openly licensed data is used.  This module performs *no* network
access and *no* text generation: every function is a deterministic parser.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Cause classification (the six fixed keys of the FMOC-AWR experiment)
# ---------------------------------------------------------------------------

# Order matters: the first matching pattern wins.  More specific causes are
# listed before broader ones so that e.g. 房屋租赁 never falls into 租赁.
CAUSE_PATTERNS: List[Tuple[str, str, Tuple[str, ...]]] = [
    (
        "suretyship_guarantee",
        "保证合同纠纷/追偿权纠纷",
        (
            r"保证合同纠纷",
            r"保证担保",
            r"保证责任纠纷",
            r"追偿权纠纷",
            r"担保追偿权",
        ),
    ),
    (
        "motor_vehicle_tort",
        "机动车交通事故责任纠纷",
        (r"机动车交通事故责任纠纷", r"道路交通事故人身损害", r"交通事故责任纠纷"),
    ),
    (
        "lease_contract",
        "租赁合同纠纷/房屋租赁合同纠纷",
        (r"房屋租赁合同纠纷", r"租赁合同纠纷", r"房屋租赁纠纷", r"租赁纠纷"),
    ),
    (
        "labor_dispute",
        "劳动争议/劳动合同纠纷",
        (
            r"劳动争议",
            r"劳动合同纠纷",
            r"追索劳动报酬",
            r"确认劳动关系",
            r"经济补偿金纠纷",
            r"竞业限制纠纷",
            r"工伤保险待遇",
        ),
    ),
    (
        "sales_contract",
        "买卖合同纠纷",
        (r"买卖合同纠纷", r"买卖合同", r"货款纠纷"),
    ),
    (
        "private_lending",
        "民间借贷纠纷",
        (r"民间借贷纠纷", r"民间借贷", r"借款合同纠纷"),
    ),
]

CAUSE_KEYS = [c[0] for c in CAUSE_PATTERNS]

# Terms that disqualify a document for a cause (never used to add).
CAUSE_EXCLUDE = {
    "lease_contract": ("融资租赁",),
    "sales_contract": ("房屋买卖", "商品房买卖", "商品房预售"),
    "labor_dispute": ("劳务合同", "劳务纠纷", "承揽"),
}

# ---------------------------------------------------------------------------
# Case number parsing
# ---------------------------------------------------------------------------

CASE_NO_RE = re.compile(
    r"[（(]\s*(\d{4})\s*[）)]\s*[\u4e00-\u9fa5]{0,8}\d{0,6}[\u4e00-\u9fa5]{0,6}民初\s*\d+\s*号"
)

# Any of these in the case number means it is not a first-instance civil
# judgment (appeal / retrial / enforcement / preservation / criminal ...).
NON_FIRST_INSTANCE = ("民终", "民再", "民申", "民抗", "执", "财保", "刑初", "行初", "刑终", "破申", "民特")

ABSENT_PATTERNS = (
    "缺席判决",
    "未到庭参加诉讼",
    "未到庭应诉",
    "无正当理由拒不到庭",
    "拒不到庭",
    "未作答辩",
)

# ---------------------------------------------------------------------------
# Five-section segmentation
# ---------------------------------------------------------------------------

CLAIM_MARKERS = re.compile(
    r"(?:原告[^。\n]{0,40}(?:诉称|起诉称|向本院提出诉讼请求|诉请)|"
    r"[\u4e00-\u9fa5]{2,12}(?:向本院提出(?:如下)?诉讼请求|诉称|起诉称|诉请)|"
    r"诉讼请求[:：])"
)
DEFENSE_MARKERS = re.compile(
    r"(?:被告[^。\n]{0,40}(?:辩称|答辩称|答辩)|"
    r"[\u4e00-\u9fa5]{2,12}(?:辩称|答辩称|答辩意见)|"
    r"(?:被告|被申请人)[^。\n]{0,20}(?:提交了?书面)?答辩(?:意见|状)?[:：])"
)
FACTS_MARKERS = re.compile(
    r"(?:经审理查明|本院经审理认定事实如下|本院经审理查明|"
    r"本院认定事实如下|本院查明|经审理认定事实如下|"
    r"本院认定如下事实|本院经审理认定如下事实|经审理认定如下事实)"
)
REASONING_MARKERS = re.compile(r"本院认为")
VERDICT_MARKERS = re.compile(r"判决如下")

ARTICLE_CITE_RE = re.compile(r"《[^》\n]{2,80}》\s*第[一二三四五六七八九十百千零〇两]+条")
LAW_NAME_RE = re.compile(r"《([^》\n]{2,80})》")
LAW_NAME_OK = re.compile(r"(法|典|解释|规定|条例|办法|决定|批复|细则|通知|规则)$")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def normalize_case_no(case_no: str) -> str:
    s = re.sub(r"\s+", "", case_no or "")
    s = s.replace("（", "(").replace("）", ")").replace("〔", "(").replace("〕", ")")
    return s


def extract_case_no(text: str, fallback: str = "") -> str:
    m = CASE_NO_RE.search(text[:4000])
    if m:
        return normalize_case_no(m.group(0))
    m = CASE_NO_RE.search(fallback or "")
    return normalize_case_no(m.group(0)) if m else ""


def case_no_year(case_no: str) -> Optional[int]:
    m = re.match(r"[（(](\d{4})[）)]", normalize_case_no(case_no))
    return int(m.group(1)) if m else None


def is_first_instance(case_no: str) -> bool:
    n = normalize_case_no(case_no)
    if "民初" not in n:
        return False
    return not any(tok in n for tok in NON_FIRST_INSTANCE)


def has_absent_defendant(text: str) -> bool:
    return any(p in text for p in ABSENT_PATTERNS)


def classify_cause(text: str) -> Optional[Tuple[str, str]]:
    head = text[:6000]
    for key, raw, pats in CAUSE_PATTERNS:
        if any(re.search(p, head) for p in pats):
            if any(x in head for x in CAUSE_EXCLUDE.get(key, ())):
                # e.g. 融资租赁 is not 租赁合同; keep looking.
                continue
            return key, raw
    return None


def five_sections(text: str) -> Optional[Dict[str, str]]:
    """Slice the five mandatory sections; return None if any is missing."""
    m_claim = CLAIM_MARKERS.search(text)
    if not m_claim:
        return None
    m_def = DEFENSE_MARKERS.search(text, m_claim.end())
    if not m_def:
        return None
    m_facts = FACTS_MARKERS.search(text, m_def.end())
    if not m_facts:
        return None
    m_reason = REASONING_MARKERS.search(text, m_facts.end())
    if not m_reason:
        return None
    m_verdict = VERDICT_MARKERS.search(text, m_reason.end())
    if not m_verdict:
        return None

    sections = {
        "header": text[: m_claim.start()].strip(),
        "plaintiff_claims": text[m_claim.start(): m_def.start()].strip(),
        "defendant_defense": text[m_def.start(): m_facts.start()].strip(),
        "court_facts": text[m_facts.start(): m_reason.start()].strip(),
        "court_reasoning": text[m_reason.start(): m_verdict.start()].strip(),
        "verdict": text[m_verdict.start():].strip(),
    }
    if not sections["court_reasoning"] or not ARTICLE_CITE_RE.search(sections["court_reasoning"]):
        return None
    for key in ("plaintiff_claims", "defendant_defense", "court_facts", "verdict"):
        if len(sections[key]) < 20:
            return None
    return sections


def extract_cited_laws(text: str) -> List[str]:
    out: List[str] = []
    seen = set()
    for name in LAW_NAME_RE.findall(text):
        name = name.strip()
        if name in seen or not LAW_NAME_OK.search(name):
            continue
        if len(name) < 3 or len(name) > 60:
            continue
        seen.add(name)
        out.append(name)
    return out


def coarse_outcome(verdict: str) -> str:
    v = re.sub(r"\s+", "", verdict or "")
    if not v:
        return "unknown"
    if re.search(r"驳回(?:原告|申请人)?(?:的)?(?:其他|其余)(?:诉讼请求|请求)", v):
        return "partially_supported"
    if re.search(r"驳回(?:原告|申请人)(?:的)?(?:全部)?(?:诉讼请求|请求)", v):
        return "dismissed"
    if re.search(r"驳回", v) and not re.search(r"驳回(?:被告|被申请人)", v):
        # 驳回起诉 / 驳回部分诉请 without explicit wording: be conservative
        return "partially_supported"
    return "supported"


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_doc_id(text: str) -> str:
    return sha256_hex(text)[:16]
