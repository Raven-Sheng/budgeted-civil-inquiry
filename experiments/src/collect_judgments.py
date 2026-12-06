"""Collect public Chinese civil first-instance judgments (streaming, resumable).

Sources
-------
1. HuggingFace ``wormtooth/MNBVC-judgment`` (MIT licence) mirrored through
   ``hf-mirror.com``.  Each shard ``data/NNN.jsonl.gz`` is read as a *stream*:
   we never download the full 124 GB corpus and stop as soon as per-cause raw
   quotas are met.
2. The local manual inbox ``experiments/data/raw/judgments_inbox/``
   (``.txt/.json/.jsonl/.docx/.csv/.xlsx``) so that human-supplied 2021+
   judgments go through exactly the same downstream parser.

No captcha / anti-bot bypass, no wenshu.court.gov.cn access, no generation of
synthetic judgments.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from judgment_rules import (  # noqa: E402
    CAUSE_KEYS,
    case_no_year,
    classify_cause,
    extract_case_no,
    has_absent_defendant,
    is_first_instance,
    make_doc_id,
    normalize_text,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "experiments" / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "experiments" / "data" / "processed"
INBOX_DIR = RAW_DIR / "judgments_inbox"
REMOTE_OUT = RAW_DIR / "judgments_remote_candidates.jsonl"
INBOX_OUT = RAW_DIR / "judgments_inbox_candidates.jsonl"
STATE_PATH = RAW_DIR / "judgments_collect_state.json"

HF_URL = (
    "https://hf-mirror.com/datasets/wormtooth/MNBVC-judgment/resolve/main/data/{:03d}.jsonl.gz"
)
SOURCE_NAME = "mnbvc_law_judgement"

MIN_CHARS = 1500
MAX_CHARS = 15000


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_state(path: Path) -> Dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_seen_ids(path: Path) -> set:
    seen = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    seen.add(json.loads(line)["doc_id"])
                except Exception:
                    continue
    return seen


def read_text_any(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def looks_usable(text: str, case_no: str) -> bool:
    """Cheap pre-filter shared by remote and inbox ingestion."""
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return False
    if not case_no or not is_first_instance(case_no):
        return False
    if has_absent_defendant(text):
        return False
    if classify_cause(text) is None:
        return False
    return True


def build_candidate(text: str, case_no: str, year: Optional[int], source: str,
                    shard: Optional[int] = None) -> Optional[Dict]:
    text = normalize_text(text)
    cause = classify_cause(text)
    if cause is None:
        return None
    key, raw = cause
    return {
        "doc_id": make_doc_id(text),
        "case_no": case_no,
        "cause_key": key,
        "cause_raw": raw,
        "judgment_year": year,
        "source_name": source,
        "source_shard": shard,
        "text": text,
    }


# ---------------------------------------------------------------------------
# source 1: HuggingFace streaming shards
# ---------------------------------------------------------------------------

def doc_from_mnbvc(rec: Dict) -> Tuple[str, str, Optional[int]]:
    case_no = extract_case_no(str(rec.get("文件名") or ""), fallback=str(rec.get("文件名") or ""))
    paragraphs = rec.get("段落") or []
    parts = []
    for p in paragraphs:
        if isinstance(p, dict):
            parts.append(str(p.get("内容") or ""))
        elif isinstance(p, str):
            parts.append(p)
    text = "\n".join(parts)
    stamp = str(rec.get("时间") or "")
    year = int(stamp[:4]) if stamp[:4].isdigit() else None
    if year is not None and not (1949 <= year <= 2026):
        year = None
    return text, case_no, year


def iter_shard(shard: int, max_docs: int) -> Iterator[Dict]:
    url = HF_URL.format(shard)
    headers = {"User-Agent": "FMOC-AWR-research/1.0 (public academic dataset)"}
    with requests.get(url, stream=True, timeout=(30, 180), headers=headers) as resp:
        resp.raise_for_status()
        with gzip.GzipFile(fileobj=resp.raw) as gz:
            for idx, raw_line in enumerate(gz):
                if max_docs and idx >= max_docs:
                    break
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    yield json.loads(raw_line.decode("utf-8"))
                except Exception:
                    continue


def collect_remote(shards: List[int], max_docs_per_shard: int, target_per_cause: int,
                   force: bool = False, verbose: bool = True) -> Dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REMOTE_OUT.parent.mkdir(parents=True, exist_ok=True)
    state = load_state(STATE_PATH)
    shard_state = {} if force else dict(state.get("shards") or {})
    seen = set() if force else load_seen_ids(REMOTE_OUT)
    written = 0 if force else int(state.get("written") or len(seen))
    mode = "w" if force else "a"
    per_cause = Counter()
    if not force and REMOTE_OUT.exists():
        # Recompute quotas from what is already on disk.
        with REMOTE_OUT.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    per_cause[json.loads(line)["cause_key"]] += 1
                except Exception:
                    pass
    started = time.time()
    done_shards = []

    with REMOTE_OUT.open(mode, encoding="utf-8") as out:
        for shard in shards:
            if per_cause and all(per_cause[k] >= target_per_cause for k in CAUSE_KEYS):
                if verbose:
                    print("[collect] all per-cause quotas met; stopping early")
                break
            st = shard_state.get(str(shard)) or {}
            if st.get("done") and not force:
                if verbose:
                    print(f"[collect] shard {shard:03d} already done ({st.get('matched')} matches) — skip")
                continue
            t0 = time.time()
            scanned = 0
            matched = 0
            batch: List[Dict] = []
            try:
                for rec in iter_shard(shard, max_docs_per_shard):
                    scanned += 1
                    text, case_no, year = doc_from_mnbvc(rec)
                    if not looks_usable(text, case_no):
                        continue
                    cand = build_candidate(text, case_no, year, SOURCE_NAME, shard=shard)
                    if cand is None or cand["doc_id"] in seen:
                        continue
                    if per_cause[cand["cause_key"]] >= target_per_cause:
                        continue
                    seen.add(cand["doc_id"])
                    per_cause[cand["cause_key"]] += 1
                    matched += 1
                    batch.append(cand)
                    if len(batch) >= 200:
                        for c in batch:
                            out.write(json.dumps(c, ensure_ascii=False) + "\n")
                        out.flush()
                        written += len(batch)
                        batch = []
                    if scanned % 5000 == 0 and verbose:
                        print(f"[collect] shard {shard:03d}: {scanned} scanned, {matched} matched, "
                              f"quotas={dict(per_cause)}")
                for c in batch:
                    out.write(json.dumps(c, ensure_ascii=False) + "\n")
                out.flush()
                written += len(batch)
                shard_state[str(shard)] = {
                    "done": True,
                    "scanned": scanned,
                    "matched": matched,
                    "seconds": round(time.time() - t0, 1),
                }
                done_shards.append({
                    "shard": shard,
                    "scanned": scanned,
                    "matched": matched,
                    "seconds": round(time.time() - t0, 1),
                })
                save_json(STATE_PATH, {"shards": shard_state, "written": written})
                if verbose:
                    print(f"[collect] shard {shard:03d} done in {time.time()-t0:.1f}s: "
                          f"{scanned} docs, {matched} candidates")
            except Exception as exc:  # keep going with other shards
                shard_state[str(shard)] = {
                    "done": False,
                    "scanned": scanned,
                    "matched": matched,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                save_json(STATE_PATH, {"shards": shard_state, "written": written})
                print(f"[collect] shard {shard:03d} FAILED after {scanned} docs: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)

    stats = {
        "source_name": SOURCE_NAME,
        "shards_requested": shards,
        "shards": done_shards,
        "output": str(REMOTE_OUT),
        "documents_written": written,
        "per_cause_raw": dict(per_cause),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    save_json(RAW_DIR / "judgments_remote_stats.json", stats)
    return stats


# ---------------------------------------------------------------------------
# source 2: local manual inbox
# ---------------------------------------------------------------------------

def iter_inbox_texts() -> Iterator[Tuple[str, str, str]]:
    """Yield (text, case_no_hint, source_path)."""
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(INBOX_DIR.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt":
                text = read_text_any(path)
                yield text, "", path.name
            elif suffix == ".docx":
                import docx  # type: ignore

                d = docx.Document(str(path))
                text = "\n".join(p.text for p in d.paragraphs)
                yield text, "", path.name
            elif suffix == ".json":
                obj = json.loads(read_text_any(path))
                for text, hint in _iter_json_objects(obj):
                    yield text, hint, path.name
            elif suffix == ".jsonl":
                for line in read_text_any(path).splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    for text, hint in _iter_json_objects(obj):
                        yield text, hint, path.name
            elif suffix in (".csv", ".xlsx"):
                yield from _iter_table(path, suffix)
        except Exception as exc:
            print(f"[inbox] skip {path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)


def _iter_json_objects(obj) -> Iterator[Tuple[str, str]]:
    if isinstance(obj, list):
        for item in obj:
            yield from _iter_json_objects(item)
        return
    if not isinstance(obj, dict):
        return
    text = ""
    for key in ("text", "full_text", "content", "详情", "正文", "全文", "judgment"):
        val = obj.get(key)
        if isinstance(val, str) and len(val) > 200:
            text = val
            break
    if not text:
        # MNBVC-style paragraph list
        paragraphs = obj.get("段落")
        if isinstance(paragraphs, list):
            text = "\n".join(
                str(p.get("内容") or "") if isinstance(p, dict) else str(p) for p in paragraphs
            )
    hint = str(obj.get("case_no") or obj.get("文件名") or obj.get("案号") or "")
    if text:
        yield text, hint


def _iter_table(path: Path, suffix: str) -> Iterator[Tuple[str, str]]:
    import pandas as pd  # type: ignore

    if suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        df = pd.read_excel(path, dtype=str)
    text_cols = [c for c in df.columns if str(c).lower() in
                 ("text", "content", "full_text", "正文", "全文", "详情", "判决书")]
    case_cols = [c for c in df.columns if str(c) in ("case_no", "案号", "文件名")]
    for _, row in df.iterrows():
        if text_cols:
            text = "\n".join(str(row[c]) for c in text_cols if str(row[c]).strip())
        else:
            text = "\n".join(str(v) for v in row.values if isinstance(v, str) and len(str(v)) > 20)
        hint = str(row[case_cols[0]]) if case_cols else ""
        if text.strip():
            yield text, hint


def collect_inbox(verbose: bool = True) -> Dict:
    stats = Counter()
    written = 0
    seen = set()
    INBOX_OUT.parent.mkdir(parents=True, exist_ok=True)
    files = 0
    with INBOX_OUT.open("w", encoding="utf-8") as out:
        for text, hint, name in iter_inbox_texts():
            files += 1
            stats["raw_documents"] += 1
            text = normalize_text(text)
            case_no = extract_case_no(text, fallback=hint)
            if not looks_usable(text, case_no):
                stats["rejected_prefilter"] += 1
                continue
            cand = build_candidate(text, case_no, None, "local_inbox")
            if cand is None or cand["doc_id"] in seen:
                stats["duplicate"] += 1
                continue
            seen.add(cand["doc_id"])
            cand["inbox_file"] = name
            out.write(json.dumps(cand, ensure_ascii=False) + "\n")
            written += 1
            stats["accepted"] += 1
    result = {
        "inbox_dir": str(INBOX_DIR),
        "inbox_files": files,
        "documents_written": written,
        "counters": dict(stats),
        "output": str(INBOX_OUT),
        "note": "Empty inbox is expected on first run; export 2021+ cases here manually.",
    }
    save_json(RAW_DIR / "judgments_inbox_stats.json", result)
    if verbose:
        print(f"[inbox] {files} file(s), {written} candidate(s) -> {INBOX_OUT}")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Collect public civil first-instance judgments")
    ap.add_argument("--shards", default="270,280,320,400",
                    help="comma separated MNBVC shard numbers")
    ap.add_argument("--max-docs-per-shard", type=int, default=0,
                    help="0 = no limit (stream until quotas met)")
    ap.add_argument("--target-per-cause", type=int, default=400,
                    help="raw candidates kept per cause before filtering")
    ap.add_argument("--force", action="store_true", help="ignore resume state")
    ap.add_argument("--inbox-only", action="store_true", help="only scan local inbox")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[collect] inbox ready: {INBOX_DIR}")

    if not args.inbox_only:
        shards = [int(s) for s in args.shards.split(",") if s.strip()]
        stats = collect_remote(
            shards,
            max_docs_per_shard=args.max_docs_per_shard,
            target_per_cause=args.target_per_cause,
            force=args.force,
            verbose=not args.quiet,
        )
        print(f"[collect] remote: {stats['documents_written']} docs in "
              f"{stats['elapsed_seconds']}s, per cause {stats['per_cause_raw']}")

    inbox_stats = collect_inbox(verbose=not args.quiet)
    print(f"[collect] inbox: {inbox_stats['documents_written']} docs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
