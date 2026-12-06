"""Deterministic Provenance-Violation Filter & Auditor for FMOC-AWR (R002).

Strictly implements the four provenance cleanliness and structural validity gates
from `refine-logs/FINAL_PROPOSAL.md` §3:
  1. Court conclusion / post-trial phrasing leak scan in `c0_text`;
  2. Statutory / judicial-interpretation citation leak scan in `c0_text`;
  3. Hidden-fact entailment leak check (canonical 4-tuple overlap with `f0`
     plus distinctive hidden-fact phrase / normalized-value leak in `c0_text`);
  4. Structural completeness & verbatim-quote grounding against raw judgment text.

Also provides `scrub_minor_c0_leaks(c0_text)` for safe, deterministic removal
of trivial trailing statutory/verdict boilerplate without fabricating facts.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

VALID_CLAIM_OUTCOMES = ("supported", "partially_supported", "dismissed")
VALID_POLARITIES = ("affirmed", "denied", "disputed", "unknown")

# ---------------------------------------------------------------------------
# Gate 1: Court conclusion / post-trial phrasing leak patterns
# ---------------------------------------------------------------------------

COURT_CONCLUSION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("court_holds", re.compile(r"本院认为")),
    ("trial_finding", re.compile(r"(?:经(?:本院|开庭|依法)?审理查明|审理查明|经查明|查明事实如下)")),
    ("court_determination", re.compile(r"(?:本院经审理认定|本院认定|法院认定|一审法院认定|法院查明)")),
    ("judgment_pronouncement", re.compile(r"(?:判决如下|裁判如下|判处如下)")),
    ("court_discretion", re.compile(r"(?:酌定|酌情认定|酌情支持|酌情判令|酌予支持)")),
    ("claim_disposition_grant", re.compile(r"(?:予以支持|不予支持|应予支持|部分支持|依法支持)")),
    ("claim_disposition_dismiss", re.compile(r"(?:予以驳回|驳回原告|驳回(?:其|全部|其他)?诉讼请求)")),
    ("liability_determination", re.compile(r"(?:应(?:当)?承担[^。；\n]{0,14}责任|构成违约|构成侵权|构成缔约过失|构成根本违约)")),
    ("court_confirmation", re.compile(r"(?:本院予以确认|本院不予采信|本院予以采信|本院不予认可|本院予以认可|本院不予支持|本院予以支持)")),
    ("judgment_stage", re.compile(r"(?:一审判决|终审判决|二审判决|本判决|本案现已审理终结|现已审理终结|审理终结)")),
    ("fee_allocation_holding", re.compile(r"(?:案件受理费[^。；\n]{0,30}(?:负担|承担)|减半收取(?:为)?[0-9一二三四五六七八九十百千万]+元)")),
)

# ---------------------------------------------------------------------------
# Gate 2: Statutory / judicial-interpretation citation leak patterns
# ---------------------------------------------------------------------------

STATUTORY_LEAK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "statute_book_title",
        re.compile(r"《[^》\n]{1,70}(?:民法典|法|解释|规定|条例|批复|办法|意见|纪要)》"),
    ),
    (
        "article_citation",
        re.compile(
            r"第[一二三四五六七八九十百千零〇两0-9]+条"
            r"(?:第[一二三四五六七八九十0-9]+款)?(?:第[一二三四五六七八九十0-9]+项)?"
        ),
    ),
    (
        "judicial_interp_docno",
        re.compile(r"法释[〔\[（(][^〕\]）)\n]{2,20}[〕\]）)]"),
    ),
    (
        "statutory_invocation",
        re.compile(r"(?:依照[^。；\n]{0,40}规定|(?:依据|根据)[^。；\n]{0,36}(?:法律规定|司法解释|民法典|相关法律|法定))"),
    ),
    (
        "named_prc_statute",
        re.compile(
            r"(?:中华人民共和国民法典|中华人民共和国劳动合同法|中华人民共和国道路交通安全法|"
            r"中华人民共和国保险法|中华人民共和国劳动法|中华人民共和国民事诉讼法|"
            r"最高人民法院关于(?:审理|适用)[^。；\n]{2,40}(?:解释|规定|批复))"
        ),
    ),
)

# ---------------------------------------------------------------------------
# Normalization & loose-matching helpers (zero-network, deterministic)
# ---------------------------------------------------------------------------

_PUNCT_NORM_MAP = str.maketrans({
    "，": ",", "。": ".", "；": ";", "：": ":", "（": "(", "）": ")",
    "“": '"', "”": '"', "‘": "'", "’": "'", "、": ",", "【": "[", "】": "]",
})

_TRIVIAL_NORM_VALUES = frozenset({
    "", "bool:true", "bool:false", "true", "false", "unknown", "none", "null", "n/a",
})

_NON_FACT_PREFIXES = ("DATE:", "RMB:", "PCT:", "DAYS:", "MONTHS:", "YEARS:", "FAULT:", "MODE:")


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or "")))


def _loose_compact(text: str) -> str:
    return _compact(text).translate(_PUNCT_NORM_MAP).lower()


def _resolve_canonical_helpers() -> Tuple[
    Optional[Callable[..., Dict[str, Any]]],
    Optional[Callable[[Mapping[str, Any]], Tuple[str, str, str, str]]],
    Optional[Callable[..., bool]],
]:
    """Load canonical 4-tuple helpers lazily so both import paths work cleanly."""
    for mod_name in ("canonical.schema", "experiments.src.canonical.schema"):
        try:
            mod = __import__(mod_name, fromlist=["normalize_proposition", "proposition_key", "match_fact_against_set"])
            return (
                getattr(mod, "normalize_proposition", None),
                getattr(mod, "proposition_key", None),
                getattr(mod, "match_fact_against_set", None),
            )
        except Exception:
            continue
    return None, None, None


def _fallback_normalize_prop(raw: Mapping[str, Any]) -> Dict[str, str]:
    """Minimal fallback canonicalizer if canonical.schema is unavailable."""
    return {
        "party_role": str(raw.get("party_role") or "").strip().lower(),
        "fact_attribute": str(raw.get("fact_attribute") or "").strip().lower(),
        "normalized_value": str(raw.get("normalized_value") or "").strip(),
        "polarity": str(raw.get("polarity") or "").strip().lower(),
    }


def _normalize_prop(raw: Mapping[str, Any], cause_key: Optional[str] = None) -> Dict[str, str]:
    norm_fn, _, _ = _resolve_canonical_helpers()
    if norm_fn is not None:
        try:
            res = norm_fn(dict(raw), cause_key=cause_key)
            return {
                "party_role": str(res.get("party_role") or ""),
                "fact_attribute": str(res.get("fact_attribute") or ""),
                "normalized_value": str(res.get("normalized_value") or ""),
                "polarity": str(res.get("polarity") or ""),
            }
        except Exception:
            pass
    return _fallback_normalize_prop(raw)


def _prop_key(prop: Mapping[str, Any]) -> Tuple[str, str, str, str]:
    _, key_fn, _ = _resolve_canonical_helpers()
    if key_fn is not None:
        try:
            return tuple(key_fn(dict(prop)))  # type: ignore[return-value]
        except Exception:
            pass
    return (
        str(prop.get("party_role") or "").strip().lower(),
        str(prop.get("fact_attribute") or "").strip().lower(),
        str(prop.get("normalized_value") or "").strip().lower(),
        str(prop.get("polarity") or "").strip().lower(),
    )


def _quote_grounded_in_source(quote: str, raw_judgment_text: str) -> Tuple[bool, str]:
    """Verify whether `quote` appears verbatim (whitespace/punct tolerant) in `raw_judgment_text`."""
    if not quote or len(quote.strip()) < 4:
        return False, "empty_or_too_short"
    # Reuse pilot_audit.deterministic_checks.quote_in_source if importable
    for mod_name in ("pilot_audit.deterministic_checks", "experiments.src.pilot_audit.deterministic_checks"):
        try:
            mod = __import__(mod_name, fromlist=["quote_in_source"])
            fn = getattr(mod, "quote_in_source", None)
            if fn is not None:
                return fn(quote, raw_judgment_text)
        except Exception:
            continue
    q_clean = quote.strip().strip("“”\"'「」『』")
    if q_clean in raw_judgment_text:
        return True, "exact_match"
    if _compact(q_clean) in _compact(raw_judgment_text):
        return True, "whitespace_normalized_match"
    if _loose_compact(q_clean) in _loose_compact(raw_judgment_text):
        return True, "punctuation_normalized_match"
    if "..." in q_clean or "……" in q_clean:
        segs = [s.strip() for s in re.split(r"\.{3,}|…+", q_clean) if len(s.strip()) >= 6]
        if segs:
            hay = _loose_compact(raw_judgment_text)
            pos = 0
            for seg in segs:
                needle = _loose_compact(seg)
                idx = hay.find(needle, pos)
                if idx == -1:
                    return False, "not_found_in_source"
                pos = idx + len(needle)
            return True, "ellipsis_segments_in_order_match"
    return False, "not_found_in_source"


def _surface_forms_for_normalized_value(norm_val: str) -> List[str]:
    """Generate distinctive surface strings for a non-trivial normalized value."""
    val = str(norm_val or "").strip()
    if not val or val.lower() in _TRIVIAL_NORM_VALUES:
        return []

    forms: List[str] = []
    if val.startswith("DATE:"):
        body = val[5:].strip()
        m_full = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", body)
        m_ym = re.fullmatch(r"(\d{4})-(\d{2})", body)
        if m_full:
            y, mo, d = m_full.group(1), int(m_full.group(2)), int(m_full.group(3))
            forms.extend([
                f"{y}年{mo}月{d}日",
                f"{y}年{mo:02d}月{d:02d}日",
                f"{y}-{mo:02d}-{d:02d}",
                f"{y}-{mo}-{d}",
                f"{y}.{mo:02d}.{d:02d}",
                f"{y}.{mo}.{d}",
                f"{y}/{mo:02d}/{d:02d}",
                f"{y}/{mo}/{d}",
            ])
        elif m_ym:
            y, mo = m_ym.group(1), int(m_ym.group(2))
            forms.extend([f"{y}年{mo}月", f"{y}年{mo:02d}月", f"{y}-{mo:02d}", f"{y}.{mo:02d}"])
        # Avoid matching bare 4-digit year alone (too common in pre-trial background)
        return forms

    if val.startswith("RMB:"):
        num_str = val[4:].strip()
        try:
            num = float(num_str)
        except ValueError:
            return []
        if num <= 0:
            return []
        int_part = int(num) if num.is_integer() else None
        if int_part is not None:
            forms.extend([
                f"{int_part}元",
                f"{int_part:,}元",
                f"{int_part}.00元",
                f"{int_part:,}.00元",
            ])
            if int_part >= 10000 and int_part % 100 == 0:
                wan = int_part / 10000.0
                wan_str = f"{wan:g}"
                forms.append(f"{wan_str}万元")
        else:
            s_clean = f"{num:.2f}".rstrip("0").rstrip(".")
            forms.extend([f"{s_clean}元", f"{num:,.2f}元", f"{num:.2f}元"])
        return forms

    if val.startswith("PCT:"):
        num_str = val[4:].strip()
        if num_str:
            forms.extend([f"{num_str}%", f"百分之{num_str}"])
        return forms

    if val.startswith("DAYS:"):
        n = val[5:].strip()
        if n and n != "0":
            forms.extend([f"{n}天", f"{n}日"])
        return forms

    if val.startswith("MONTHS:"):
        n = val[7:].strip()
        if n and n != "0":
            forms.extend([f"{n}个月", f"{n}月"])
        return forms

    if val.startswith("YEARS:"):
        n = val[6:].strip()
        if n and n != "0":
            forms.append(f"{n}年")
        return forms

    if val.startswith(("FAULT:", "MODE:")):
        # Structured enums like FAULT:major / MODE:general_guarantee are checked
        # primarily via leak_guard_phrases + canonical F0 overlap to avoid noisy tokens.
        return []

    # Plain normalized string: only check if sufficiently distinctive (>= 4 non-space chars)
    compact_val = _compact(val)
    if len(compact_val) >= 4:
        forms.append(compact_val)
    return forms


def _extract_hf_prop(hf: Mapping[str, Any]) -> Dict[str, Any]:
    """Support either nested `hf['proposition']` or flat 4-tuple dict."""
    if isinstance(hf.get("proposition"), Mapping):
        return dict(hf["proposition"])
    return {
        "party_role": hf.get("party_role", ""),
        "fact_attribute": hf.get("fact_attribute", ""),
        "normalized_value": hf.get("normalized_value", ""),
        "polarity": hf.get("polarity", ""),
    }


def _is_valid_4tuple(prop: Mapping[str, Any]) -> bool:
    for field in ("party_role", "fact_attribute", "normalized_value", "polarity"):
        val = str(prop.get(field) or "").strip()
        if not val:
            return False
    if str(prop.get("polarity") or "").strip().lower() not in VALID_POLARITIES:
        return False
    return True


# ---------------------------------------------------------------------------
# Public API: audit_provenance_cleanliness & scrub_minor_c0_leaks
# ---------------------------------------------------------------------------

def audit_provenance_cleanliness(
    c0_text: str,
    f0: Sequence[Mapping[str, Any]],
    hidden_facts: Sequence[Mapping[str, Any]],
    claim_verdicts: Sequence[Mapping[str, Any]],
    raw_judgment_text: Optional[str] = None,
    *,
    cause_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit a constructed R002 case across all 4 provenance & structural gates.

    Returns:
        {
            "clean": bool,
            "violations": list[dict],
            "leak_counts": dict,
            "grounding_rate": float,
            "hidden_fact_count": int,
        }
    """
    c0 = str(c0_text or "")
    c0_loose = _loose_compact(c0)
    violations: List[Dict[str, Any]] = []

    court_leaks = 0
    statutory_leaks = 0
    f0_overlap_leaks = 0
    phrase_value_leaks = 0
    structural_errors = 0

    # ------------------------------------------------------------------
    # Gate 1: Court conclusion / post-trial phrasing leak in c0_text
    # ------------------------------------------------------------------
    for code, pattern in COURT_CONCLUSION_PATTERNS:
        for match in pattern.finditer(c0):
            court_leaks += 1
            violations.append({
                "gate": "gate1_court_conclusion_leak",
                "code": code,
                "span": match.group(0),
                "detail": f"Post-trial or court-conclusion phrasing detected in c0_brief: {match.group(0)!r}",
            })

    # ------------------------------------------------------------------
    # Gate 2: Statutory / judicial-interpretation leak in c0_text
    # ------------------------------------------------------------------
    for code, pattern in STATUTORY_LEAK_PATTERNS:
        for match in pattern.finditer(c0):
            statutory_leaks += 1
            violations.append({
                "gate": "gate2_statutory_leak",
                "code": code,
                "span": match.group(0),
                "detail": f"Statutory or judicial-interpretation leak detected in c0_brief: {match.group(0)!r}",
            })

    # ------------------------------------------------------------------
    # Gate 3: Hidden-fact entailment leak (F0 overlap + c0 phrase/value)
    # ------------------------------------------------------------------
    norm_f0: List[Dict[str, str]] = [_normalize_prop(item, cause_key=cause_key) for item in (f0 or []) if isinstance(item, Mapping)]
    f0_keys = {_prop_key(item) for item in norm_f0}
    f0_norm_values = {str(item.get("normalized_value") or "").strip().lower() for item in norm_f0 if item.get("normalized_value")}
    _, _, match_fn = _resolve_canonical_helpers()

    seen_hf_ids: set[str] = set()
    seen_hf_keys: set[Tuple[str, str, str, str]] = set()
    grounded_count = 0

    hf_list = list(hidden_facts or [])
    if len(c0.strip()) < 10:
        structural_errors += 1
        violations.append({
            "gate": "gate4_structural_completeness",
            "code": "c0_too_short",
            "span": c0[:40],
            "detail": f"c0_brief is too short ({len(c0.strip())} chars; expected >= 10).",
        })

    for idx, f0_prop in enumerate(norm_f0):
        if not _is_valid_4tuple(f0_prop):
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "invalid_f0_4tuple",
                "span": f"f0[{idx}]",
                "detail": f"f0[{idx}] has invalid canonical 4-tuple: {f0_prop}",
            })

    if not (2 <= len(hf_list) <= 6):
        structural_errors += 1
        violations.append({
            "gate": "gate4_structural_completeness",
            "code": "hidden_fact_count_out_of_bounds",
            "span": str(len(hf_list)),
            "detail": f"hidden_facts count must be in [2, 6], got {len(hf_list)}.",
        })

    for idx, hf in enumerate(hf_list):
        if not isinstance(hf, Mapping):
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "invalid_hidden_fact_entry",
                "span": f"hidden_facts[{idx}]",
                "detail": "Hidden fact entry must be a dict.",
            })
            continue

        fact_id = str(hf.get("fact_id") or "").strip()
        desc = str(hf.get("description") or "").strip()
        trigger = str(hf.get("doctrine_trigger") or "").strip()
        vquote = str(hf.get("verbatim_quote") or "").strip()
        raw_prop = _extract_hf_prop(hf)
        norm_prop = _normalize_prop(raw_prop, cause_key=cause_key)
        pkey = _prop_key(norm_prop)

        # Gate 4 per-fact structural checks
        if not fact_id:
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "missing_fact_id",
                "span": f"hidden_facts[{idx}]",
                "detail": f"hidden_facts[{idx}] missing non-empty fact_id.",
            })
        elif fact_id in seen_hf_ids:
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "duplicate_fact_id",
                "span": fact_id,
                "detail": f"Duplicate fact_id {fact_id!r} in hidden_facts.",
            })
        else:
            seen_hf_ids.add(fact_id)

        label = fact_id or f"hidden_facts[{idx}]"
        if not desc:
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "missing_description",
                "span": label,
                "detail": f"{label} missing non-empty description.",
            })
        if not trigger:
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "missing_doctrine_trigger",
                "span": label,
                "detail": f"{label} missing non-empty doctrine_trigger.",
            })
        if not _is_valid_4tuple(norm_prop):
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "invalid_canonical_4tuple",
                "span": label,
                "detail": f"{label} has invalid canonical 4-tuple: {norm_prop}",
            })
        elif pkey in seen_hf_keys:
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "duplicate_hidden_proposition",
                "span": label,
                "detail": f"{label} duplicates another hidden_facts canonical 4-tuple {pkey}.",
            })
        else:
            seen_hf_keys.add(pkey)

        # Verbatim quote grounding check
        if not vquote:
            structural_errors += 1
            violations.append({
                "gate": "gate4_structural_completeness",
                "code": "missing_verbatim_quote",
                "span": label,
                "detail": f"{label} missing non-empty verbatim_quote.",
            })
        elif raw_judgment_text is not None:
            ok_ground, match_type = _quote_grounded_in_source(vquote, raw_judgment_text)
            if ok_ground:
                grounded_count += 1
            else:
                structural_errors += 1
                violations.append({
                    "gate": "gate4_structural_completeness",
                    "code": "verbatim_quote_ungrounded",
                    "span": label,
                    "detail": f"{label} verbatim_quote not found in raw judgment ({match_type}): {vquote[:80]!r}",
                })
        else:
            grounded_count += 1

        # Gate 3a: F0 vs F* canonical overlap check
        overlaps_f0 = pkey in f0_keys
        if not overlaps_f0 and match_fn is not None and norm_f0:
            try:
                overlaps_f0 = bool(match_fn(norm_prop, norm_f0, cause_key=cause_key))
            except Exception:
                overlaps_f0 = False
        if overlaps_f0:
            f0_overlap_leaks += 1
            violations.append({
                "gate": "gate3_hidden_fact_leak",
                "code": "f0_hidden_overlap",
                "span": label,
                "detail": f"{label} proposition {pkey} overlaps initial fact set F_0.",
            })

        # Gate 3b: leak_guard_phrases verbatim presence inside c0_text
        guard_phrases = hf.get("leak_guard_phrases") or []
        if isinstance(guard_phrases, str):
            guard_phrases = [guard_phrases]
        matched_guard_spans: set[str] = set()
        for phrase in guard_phrases:
            p_str = str(phrase or "").strip()
            p_loose = _loose_compact(p_str)
            if len(p_loose) < 2:
                continue
            if p_loose in c0_loose and p_loose not in matched_guard_spans:
                matched_guard_spans.add(p_loose)
                phrase_value_leaks += 1
                violations.append({
                    "gate": "gate3_hidden_fact_leak",
                    "code": "leak_guard_phrase_in_c0",
                    "span": f"{label}:{p_str}",
                    "detail": f"Hidden fact {label} leak-guard phrase {p_str!r} appears verbatim in c0_brief.",
                })

        # Gate 3c: distinctive non-trivial normalized_value surface form leak in c0_text
        # (Skip values already legitimately belonging to F0, e.g., plaintiff's claimed amount.)
        nv = str(norm_prop.get("normalized_value") or "").strip()
        if nv and nv.lower() not in _TRIVIAL_NORM_VALUES and nv.lower() not in f0_norm_values:
            for sform in _surface_forms_for_normalized_value(nv):
                s_loose = _loose_compact(sform)
                if len(s_loose) >= 3 and s_loose in c0_loose and s_loose not in matched_guard_spans:
                    matched_guard_spans.add(s_loose)
                    phrase_value_leaks += 1
                    violations.append({
                        "gate": "gate3_hidden_fact_leak",
                        "code": "hidden_value_in_c0",
                        "span": f"{label}:{sform}",
                        "detail": f"Hidden fact {label} distinctive value {nv!r} (surface {sform!r}) appears in c0_brief.",
                    })
                    break

    # ------------------------------------------------------------------
    # Gate 4 (cont.): claim_verdicts validity
    # ------------------------------------------------------------------
    cv_list = list(claim_verdicts or [])
    if not cv_list:
        structural_errors += 1
        violations.append({
            "gate": "gate4_structural_completeness",
            "code": "empty_claim_verdicts",
            "span": "claim_verdicts",
            "detail": "claim_verdicts must be non-empty.",
        })
    else:
        for idx, cv in enumerate(cv_list):
            if not isinstance(cv, Mapping):
                structural_errors += 1
                violations.append({
                    "gate": "gate4_structural_completeness",
                    "code": "invalid_claim_verdict_entry",
                    "span": f"claim_verdicts[{idx}]",
                    "detail": "Each claim_verdict item must be a dict.",
                })
                continue
            outcome = str(cv.get("outcome") or "").strip().lower()
            ctext = str(cv.get("claim_text") or "").strip()
            if outcome not in VALID_CLAIM_OUTCOMES:
                structural_errors += 1
                violations.append({
                    "gate": "gate4_structural_completeness",
                    "code": "invalid_claim_outcome",
                    "span": f"claim_verdicts[{idx}]:{outcome}",
                    "detail": f"Invalid claim outcome {outcome!r}; expected one of {VALID_CLAIM_OUTCOMES}.",
                })
            if not ctext:
                structural_errors += 1
                violations.append({
                    "gate": "gate4_structural_completeness",
                    "code": "empty_claim_text",
                    "span": f"claim_verdicts[{idx}]",
                    "detail": f"claim_verdicts[{idx}] has empty claim_text.",
                })

    grounding_rate = (grounded_count / len(hf_list)) if hf_list else 0.0

    return {
        "clean": len(violations) == 0,
        "violations": violations,
        "leak_counts": {
            "court_conclusion_leaks": court_leaks,
            "statutory_leaks": statutory_leaks,
            "f0_hidden_overlap_leaks": f0_overlap_leaks,
            "hidden_phrase_or_value_leaks": phrase_value_leaks,
            "structural_or_grounding_errors": structural_errors,
            "total_violations": len(violations),
        },
        "grounding_rate": round(grounding_rate, 4),
        "hidden_fact_count": len(hf_list),
    }


# ---------------------------------------------------------------------------
# Deterministic minor boilerplate scrubber (never fabricates facts)
# ---------------------------------------------------------------------------

_TRAILING_BOILERPLATE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"[，,；;。]?\s*(?:本案)?现已审理终结[。！!]*$"),
    re.compile(r"[，,；;。]?\s*判决如下[：:][\s\S]*$"),
    re.compile(r"[，,；;。]?\s*本院认为[：:，,][\s\S]*$"),
    re.compile(r"[，,；;。]?\s*(?:一审|二审|终审)判决[\s\S]*$"),
    re.compile(r"[，,；;。]?\s*案件受理费[^。\n]*负担[。]?$"),
    re.compile(r"[，,；;。]?\s*(?:依照|依据|根据)《[^》\n]+》[^。\n]{0,80}(?:之)?规定[^。\n]*[。]?$"),
)

_INLINE_STATUTE_PAREN_RE = re.compile(
    r"[（(]\s*(?:见|详见|依照|依据|根据)?\s*(?:《[^》\n]{1,60}(?:民法典|法|解释|规定|条例)》|法释[〔\[（(][^〕\]）)\n]{2,20}[〕\]）)]|第[一二三四五六七八九十百千0-9]+条)[^）)\n]{0,60}[）)]"
)

_INLINE_ARTICLE_ONLY_CLAUSE_RE = re.compile(
    r"(?:依照|依据|根据)\s*《[^》\n]{1,60}(?:民法典|法|解释|规定|条例|批复|办法|意见|纪要)》"
    r"(?:[^，,。；;\n]{0,40}规定)?[，,]?"
)


def scrub_minor_c0_leaks(c0_text: str) -> str:
    """Safely strip trivial trailing statutory/verdict boilerplate from `c0_text`.

    Strictly subtractive and deterministic: never invents or rewrites facts.
    """
    text = str(c0_text or "").strip()
    if not text:
        return ""

    # Remove inline parenthetical statutory references
    text = _INLINE_STATUTE_PAREN_RE.sub("", text)
    # Remove explicit inline "依照《...》第X条规定，" invocation prefixes
    text = _INLINE_ARTICLE_ONLY_CLAUSE_RE.sub("", text)

    # Iteratively strip trailing post-trial / verdict / statutory boilerplate
    changed = True
    while changed:
        changed = False
        for pat in _TRAILING_BOILERPLATE_PATTERNS:
            new_text = pat.sub("", text).strip()
            if new_text != text:
                text = new_text
                changed = True

    # Clean up minor punctuation artifacts left by stripping
    text = re.sub(r"[，,；;]{2,}", "，", text)
    text = re.sub(r"。{2,}", "。", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = text.strip(" ，,；;")
    if text and text[-1] not in "。！？.!?":
        text += "。"
    return text
