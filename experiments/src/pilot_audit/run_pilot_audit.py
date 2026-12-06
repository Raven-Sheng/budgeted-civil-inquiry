"""CLI entrypoint for the FMOC-AWR M0 50-case pilot audit & freeze pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .corpus_triage import (
    PROJECT_ROOT,
    build_corpus_triage,
    load_all_qualified_documents,
)
from .dual_model_audit import run_batch_dual_model_audit
from .freeze_builder import build_freeze_artifacts, verify_freeze_bundle

DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "outputs" / "m0_pilot_audit"


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="FMOC-AWR M0 50-case pilot dual-model audit and reproducible freeze workflow."
    )
    parser.add_argument(
        "--stage",
        choices=("triage", "audit", "freeze", "verify", "all"),
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for audit and freeze artifacts.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Concurrent case workers during dual-model LLM audit.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on queued cases for smoke testing (0 = full queue).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checkpoint file and re-run LLM audit from scratch.",
    )
    parser.add_argument(
        "--target-n",
        type=int,
        default=50,
        help="Target number of M0 pilot cases to freeze (default 50).",
    )
    args = parser.parse_args(argv)
    out_dir: Path = args.out_dir

    if args.stage in ("triage", "all"):
        summary = build_corpus_triage(out_dir)
        print(
            f"[triage] qualified={summary['total_qualified']} "
            f"date_range={summary['qualified_judgment_date_min']}..{summary['qualified_judgment_date_max']} "
            f"queue={summary['deep_audit_queue_size']} "
            f"by_bucket={summary['deep_audit_queue_by_bucket']}"
        )

    if args.stage in ("audit", "all"):
        queue_path = out_dir / "deep_audit_queue.jsonl"
        if not queue_path.exists():
            print(f"[audit] ERROR: missing {queue_path}; run --stage triage first.", file=sys.stderr)
            return 1
        queue_rows = _read_jsonl(queue_path)
        if args.limit and args.limit > 0:
            queue_rows = queue_rows[: args.limit]
        all_docs, _, _ = load_all_qualified_documents()
        docs_by_id = {d["doc_id"]: d for d in all_docs}
        ckpt_path = out_dir / "audit_checkpoint.jsonl"

        def _on_progress(done: int, total: int, rec: dict) -> None:
            print(
                f"[audit] {done:3d}/{total:3d} {rec['doc_id']} ({rec['cause_key']}) "
                f"tier={rec['final_tier']} status={rec['disagreement_status']} "
                f"conflicts={rec.get('conflict_fields') or []} ({rec.get('elapsed_seconds')}s)",
                flush=True,
            )

        audited = run_batch_dual_model_audit(
            queue_rows,
            docs_by_id,
            ckpt_path,
            workers=args.workers,
            resume=not args.no_resume,
            progress_cb=_on_progress,
        )
        print(f"[audit] completed {len(audited)} cases -> {ckpt_path}")

    if args.stage in ("freeze", "all"):
        summary_path = out_dir / "corpus_triage_summary.json"
        triage_path = out_dir / "corpus_triage_2380.jsonl"
        ckpt_path = out_dir / "audit_checkpoint.jsonl"
        for req in (summary_path, triage_path, ckpt_path):
            if not req.exists():
                print(f"[freeze] ERROR: missing {req}.", file=sys.stderr)
                return 1
        triage_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        triage_rows = _read_jsonl(triage_path)
        audited = _read_jsonl(ckpt_path)
        manifest = build_freeze_artifacts(
            out_dir,
            triage_summary,
            triage_rows,
            audited,
            target_n=args.target_n,
        )
        print(
            f"[freeze] selected={manifest['selection_summary']['selected_count']}/{args.target_n} "
            f"tiers={manifest['selection_summary']['selected_by_tier']} "
            f"causes={manifest['selection_summary']['selected_by_cause']} "
            f"assertions={manifest['integrity_assertions']}"
        )

    if args.stage in ("verify", "all"):
        ok, errors = verify_freeze_bundle(out_dir)
        if ok:
            print(f"[verify] PASS: all hashes, governance invariants, and readonly input checks verified in {out_dir}")
            return 0
        print(f"[verify] FAIL ({len(errors)} errors):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
