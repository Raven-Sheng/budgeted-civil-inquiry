"""Deterministic corpus-wide census and prioritized deep-audit queue builder.

Reads existing FMOC-AWR judgment files strictly in read-only mode:
- `experiments/data/raw/judgments_remote_candidates.jsonl`
- `experiments/data/raw/judgments_inbox_candidates.jsonl`
- `experiments/data/raw/judgments_pool_candidates.jsonl` (lineage tagging only)
- `experiments/data/processed/judgments_pilot_candidates.jsonl` (lineage tagging only)

Never modifies any original data file.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import filter_judgments as fj  # noqa: E402
from judgment_rules import CAUSE_KEYS  # noqa: E402

from .deterministic_checks import run_deterministic_checks, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "experiments" / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "experiments" / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"

REMOTE_CANDIDATES = RAW_DIR / "judgments_remote_candidates.jsonl"
INBOX_CANDIDATES = RAW_DIR / "judgments_inbox_candidates.jsonl"
POOL_CANDIDATES = RAW_DIR / "judgments_pool_candidates.jsonl"
PILOT_CANDIDATES = PROCESSED_DIR / "judgments_pilot_candidates.jsonl"
STATS_FILE = PROCESSED_DIR / "judgments_stats.json"
K_NORM_FILE = PROCESSED_DIR / "k_norm_provisions.jsonl"
COMMERCIAL_API_CONFIG = CONFIG_DIR / "commercial_api.json"

# Per-cause deep-audit queue targets for T2 (cross-2021 substantive-law) candidates.
# Every T1 strict-2021 candidate is included unconditionally (100% recall).
DEFAULT_T2_AUDIT_QUOTAS: Dict[str, int] = {
    "sales_contract": 13,        # all available T2 sales candidates
    "suretyship_guarantee": 16,
    "private_lending": 16,
    "motor_vehicle_tort": 14,
    "lease_contract": 14,
    "labor_dispute": 14,
}

# Small T3 reserve (pre-2021 unchanged/current substantive law, e.g. Labor Contract Law / Civil Code)
# + sentinel calibration cases from existing PILOT_120 (old law, art144 default, missing dates)
DEFAULT_T3_AUDIT_PER_CAUSE = 2   # 12 cases (preferring existing PILOT_120)
DEFAULT_SENTINEL_COUNTS = {
    "X_old_law_in_reasoning": 4,
    "X_hidden_default_art144": 2,
    "X_no_clear_current_substantive_law": 2,
    "X_no_fact_year": 2,
}


def load_doc_id_set(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["doc_id"])
            except Exception:
                continue
    return ids


def snapshot_readonly_input_hashes() -> Dict[str, Dict[str, Any]]:
    """Record SHA-256 hashes & byte sizes of all protected input/config files."""
    files = {
        "judgments_remote_candidates.jsonl": REMOTE_CANDIDATES,
        "judgments_inbox_candidates.jsonl": INBOX_CANDIDATES,
        "judgments_pool_candidates.jsonl": POOL_CANDIDATES,
        "judgments_pilot_candidates.jsonl": PILOT_CANDIDATES,
        "judgments_stats.json": STATS_FILE,
        "k_norm_provisions.jsonl": K_NORM_FILE,
        "commercial_api.json": COMMERCIAL_API_CONFIG,
    }
    out: Dict[str, Dict[str, Any]] = {}
    for label, path in files.items():
        if path.exists():
            out[label] = {
                "relative_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        else:
            out[label] = {
                "relative_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "exists": False,
            }
    return out


def classify_deterministic_bucket(det: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Assign transparent deterministic pre-audit triage bucket and reason codes."""
    reasons: List[str] = []
    sig_iso = det["signature_date"]["iso_date"]
    law_info = det["reasoning_laws"]
    finfo = det["court_facts_dates"]

    if not sig_iso:
        reasons.append("judgment_date_unverified")
    elif sig_iso < "2021-01-01":
        reasons.append("judgment_date_before_2021")

    if det["has_hidden_default_defect"]:
        reasons.append("hidden_default_judgment_or_absent_party")
    if det["short_sections"]:
        reasons.append("short_or_truncated_section")
    if law_info["has_old_law_in_reasoning"]:
        reasons.append("repealed_old_law_cited_in_reasoning")
    elif law_info["is_procedural_only_reasoning"]:
        reasons.append("procedural_law_only_no_substantive_law")
    elif not law_info["has_current_substantive_law"]:
        reasons.append("no_clear_current_substantive_law")

    if finfo["rough_year_bucket"] == "no_fact_year":
        reasons.append("no_verifiable_fact_year_in_court_facts")

    # Bucket assignment (strict priority order)
    if not sig_iso or sig_iso < "2021-01-01":
        return "X_judgment_pre_2021_or_unverified", reasons
    if det["has_hidden_default_defect"]:
        return "X_hidden_default_art144", reasons
    if law_info["has_old_law_in_reasoning"]:
        return "X_old_law_in_reasoning", reasons
    if not law_info["has_current_substantive_law"]:
        return "X_no_clear_current_substantive_law", reasons
    if finfo["rough_year_bucket"] == "no_fact_year":
        return "X_no_fact_year", reasons
    if finfo["rough_year_bucket"] == "strict_2021_plus_years":
        return "T1_strict_2021_facts", reasons
    if finfo["rough_year_bucket"] == "cross_2021_years":
        return "T2_cross_2021_facts", reasons
    return "T3_pre_2021_facts_current_law", reasons


def load_all_qualified_documents() -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, int]]:
    """Re-derive all 2,380 qualified judgments strictly read-only from existing raw files."""
    records = list(fj.iter_records([REMOTE_CANDIDATES, INBOX_CANDIDATES]))
    all_docs, rejects, per_cause_input = fj.filter_documents(records, verbose=False)
    return all_docs, dict(rejects), dict(per_cause_input)


def build_corpus_triage(
    out_dir: Path,
    t2_quotas: Dict[str, int] | None = None,
    t3_per_cause: int = DEFAULT_T3_AUDIT_PER_CAUSE,
    sentinel_counts: Dict[str, int] | None = None,
) -> Dict[str, Any]:
    """Run deterministic triage across all qualified candidates and select deep-audit queue."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t2_quotas = dict(t2_quotas or DEFAULT_T2_AUDIT_QUOTAS)
    sentinel_counts = dict(sentinel_counts or DEFAULT_SENTINEL_COUNTS)

    input_hashes = snapshot_readonly_input_hashes()
    pilot_ids = load_doc_id_set(PILOT_CANDIDATES)
    pool_ids = load_doc_id_set(POOL_CANDIDATES)
    all_docs, raw_rejects, per_cause_input = load_all_qualified_documents()

    docs_by_id: Dict[str, Dict[str, Any]] = {}
    triage_rows: List[Dict[str, Any]] = []
    bucket_counts = Counter()
    bucket_by_cause: Dict[str, Counter] = defaultdict(Counter)
    pilot120_buckets = Counter()
    pool1200_buckets = Counter()
    date_min: str | None = None
    date_max: str | None = None

    for doc in all_docs:
        doc_id = doc["doc_id"]
        docs_by_id[doc_id] = doc
        det = run_deterministic_checks(doc)
        bucket, reasons = classify_deterministic_bucket(det)
        in_pilot = doc_id in pilot_ids
        in_pool = doc_id in pool_ids

        sig_iso = det["signature_date"]["iso_date"]
        if sig_iso:
            if date_min is None or sig_iso < date_min:
                date_min = sig_iso
            if date_max is None or sig_iso > date_max:
                date_max = sig_iso

        row = {
            "doc_id": doc_id,
            "case_no": doc["case_no"],
            "cause_key": doc["cause_key"],
            "cause_raw": doc.get("cause_raw"),
            "in_pilot_120": in_pilot,
            "in_pool_1200": in_pool,
            "exception_score": doc.get("exception_score", 0.0),
            "outcome_coarse": doc.get("outcome_coarse"),
            "deterministic_bucket": bucket,
            "deterministic_reason_codes": reasons,
            "deterministic_checks": det,
        }
        triage_rows.append(row)
        bucket_counts[bucket] += 1
        bucket_by_cause[bucket][doc["cause_key"]] += 1
        if in_pilot:
            pilot120_buckets[bucket] += 1
        if in_pool:
            pool1200_buckets[bucket] += 1

    # Deterministic priority sorting within each bucket
    def _sort_key(r: Dict[str, Any]) -> Tuple:
        det = r["deterministic_checks"]
        finfo = det["court_facts_dates"]
        linfo = det["reasoning_laws"]
        return (
            1 if finfo["substantive_2021_count"] > 0 else 0,
            finfo["substantive_2021_count"],
            1 if linfo["has_civil_code_in_reasoning"] else 0,
            1 if r["in_pilot_120"] else 0,
            1 if r["in_pool_1200"] else 0,
            float(r["exception_score"] or 0.0),
            det["signature_date"]["iso_date"] or "",
            r["doc_id"],  # deterministic tie-breaker
        )

    queue: List[Dict[str, Any]] = []
    queued_ids: set[str] = set()

    def _enqueue(candidates: List[Dict[str, Any]], queue_reason: str, limit: int | None = None) -> int:
        added = 0
        for row in sorted(candidates, key=_sort_key, reverse=True):
            if limit is not None and added >= limit:
                break
            if row["doc_id"] in queued_ids:
                continue
            queued_ids.add(row["doc_id"])
            queue.append({
                "queue_order": len(queue) + 1,
                "queue_reason": queue_reason,
                **row,
            })
            added += 1
        return added

    # 1. ALL T1 strict-2021 candidates unconditionally
    t1_all = [r for r in triage_rows if r["deterministic_bucket"] == "T1_strict_2021_facts"]
    _enqueue(t1_all, "P1_strict_2021_all", limit=None)

    # 2. Balanced T2 cross-2021 current-substantive-law candidates across all 6 causes
    for cause in CAUSE_KEYS:
        t2_cause = [
            r for r in triage_rows
            if r["deterministic_bucket"] == "T2_cross_2021_facts" and r["cause_key"] == cause
        ]
        _enqueue(t2_cause, f"P2_cross_2021_{cause}", limit=t2_quotas.get(cause, 14))

    # 3. Small T3 current-substantive-law reserve (preferring existing PILOT_120)
    for cause in CAUSE_KEYS:
        t3_cause = [
            r for r in triage_rows
            if r["deterministic_bucket"] == "T3_pre_2021_facts_current_law" and r["cause_key"] == cause
        ]
        _enqueue(t3_cause, f"P3_reserve_pre2021_current_law_{cause}", limit=t3_per_cause)

    # 4. Sentinel / calibration cases (old law, hidden default Art. 144, no clear substantive law, no fact year)
    for bucket_name, count in sentinel_counts.items():
        sent_cands = [r for r in triage_rows if r["deterministic_bucket"] == bucket_name]
        _enqueue(sent_cands, f"SENTINEL_{bucket_name}", limit=count)

    # Persist triage outputs (without raw full_text to keep metadata clean & compact)
    triage_path = out_dir / "corpus_triage_2380.jsonl"
    with triage_path.open("w", encoding="utf-8") as fh:
        for row in sorted(triage_rows, key=lambda x: (x["deterministic_bucket"], x["cause_key"], x["doc_id"])):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    queue_path = out_dir / "deep_audit_queue.jsonl"
    with queue_path.open("w", encoding="utf-8") as fh:
        for row in queue:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_raw_candidates": sum(per_cause_input.values()),
        "raw_filter_rejects": raw_rejects,
        "total_qualified": len(all_docs),
        "qualified_judgment_date_min": date_min,
        "qualified_judgment_date_max": date_max,
        "bucket_counts_all_2380": dict(sorted(bucket_counts.items())),
        "bucket_by_cause_all_2380": {
            b: dict(sorted(c.items())) for b, c in sorted(bucket_by_cause.items())
        },
        "bucket_counts_pilot_120": dict(sorted(pilot120_buckets.items())),
        "bucket_counts_pool_1200": dict(sorted(pool1200_buckets.items())),
        "deep_audit_queue_size": len(queue),
        "deep_audit_queue_by_bucket": dict(
            sorted(Counter(r["deterministic_bucket"] for r in queue).items())
        ),
        "deep_audit_queue_by_cause": dict(
            sorted(Counter(r["cause_key"] for r in queue).items())
        ),
        "deep_audit_queue_in_pilot_120": sum(1 for r in queue if r["in_pilot_120"]),
        "deep_audit_queue_in_pool_1200": sum(1 for r in queue if r["in_pool_1200"]),
        "readonly_input_hashes": input_hashes,
    }
    summary_path = out_dir / "corpus_triage_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
