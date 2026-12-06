"""Run the frozen zero-inquiry blind diagnostic on an ALREADY-BUILT R002 case file.

Why this exists
---------------
`build_r002_pilot50.py` can only run the blind diagnostic as part of the full
construction pipeline (or via ``--rerun-blind``, which requires a locally built
dense index and rebuilds ``E_fixed``).  The hybrid RRF ``E_fixed`` packets were
built on Colab T4 and only the *cases* were copied back, so the local checkout
has no dense index and must not rebuild anything.

This entry point is therefore a strict read-only consumer of
``pilot50_cases.jsonl``:

* zero construction / repair / fixture LLM calls,
* zero ``E_fixed`` retrieval calls,
* zero case rejection (all N cases are scored, errors included),
* a fresh exact-hash cache + checkpoint + ledger namespace so this run's API
  call count is attributable on its own.

Outputs (all under ``--out-dir``)::

    r002_blind_diagnostic.json     # same schema as the full pipeline's blind output
    r002_blind_manifest.json       # inputs, protocol, prompt hashes, ledger summary
    r002_blind_report.md           # short human-readable run report
    api_ledger.jsonl               # one row per LLM attempt (cache hits included)
    checkpoints/r002_blind_ckpt.jsonl
    checkpoints/r002_llm_cache.jsonl

Usage::

    python -m pilot_dataset.run_r002_blind_only \
        --cases experiments/outputs/r002_pilot50/hybrid_r001/pilot50_cases.jsonl \
        --out-dir experiments/outputs/r002_pilot50/hybrid_r001/blind
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:  # noqa: E402
    from .build_r002_pilot50 import (
        AUDIT_AUTHORITY_STATUS,
        PIPELINE_VERSION,
        _summarize_api_ledger,
        run_blind_diagnostic,
    )
except ImportError:  # pragma: no cover - direct script / `python -m` from src
    from pilot_dataset.build_r002_pilot50 import (  # type: ignore[no-redef]  # noqa: E402
        AUDIT_AUTHORITY_STATUS,
        PIPELINE_VERSION,
        _summarize_api_ledger,
        run_blind_diagnostic,
    )

try:  # noqa: E402
    from canonical.mediation import (
        CommercialLLMClient,
        ExactHashCache,
        FrozenAdjudicator,
        prompt_hashes as canonical_prompt_hashes,
    )
    from canonical.schema import CANONICAL_SCHEMA_VERSION
except ImportError:  # pragma: no cover
    from experiments.src.canonical.mediation import (  # type: ignore[no-redef]  # noqa: E402
        CommercialLLMClient,
        ExactHashCache,
        FrozenAdjudicator,
        prompt_hashes as canonical_prompt_hashes,
    )
    from experiments.src.canonical.schema import CANONICAL_SCHEMA_VERSION  # type: ignore[no-redef]  # noqa: E402


# Retrieval fields are allowed to differ between BM25 and hybrid runs; every
# other field is part of the frozen case definition and must be byte-identical.
RETRIEVAL_FIELDS = frozenset(
    {
        "e_fixed_packet",
        "e_fixed_status",
        "e_fixed_mode",
        "r001_index_fingerprint",
    }
)
TOP_K = 5


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def load_cases(path: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return cases


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

REQUIRED_CASE_FIELDS = (
    "doc_id",
    "case_no",
    "cause_key",
    "final_tier",
    "c0_brief",
    "m_obs",
    "f0_initial_facts",
    "gold_verdict",
    "e_fixed_packet",
)


def preflight(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not cases:
        raise ValueError("No cases loaded.")

    errors: List[str] = []
    doc_ids = [str(c.get("doc_id") or "") for c in cases]
    if any(not d for d in doc_ids):
        errors.append("empty doc_id present")
    if len(set(doc_ids)) != len(doc_ids):
        errors.append(f"duplicate doc_ids: {len(doc_ids) - len(set(doc_ids))}")

    for idx, case in enumerate(cases, start=1):
        missing = [k for k in REQUIRED_CASE_FIELDS if k not in case]
        if missing:
            errors.append(f"case #{idx} {case.get('doc_id')!r} missing fields {missing}")
            continue
        provisions = (case.get("e_fixed_packet") or {}).get("provisions") or []
        if len(provisions) != TOP_K:
            errors.append(f"case #{idx} {case.get('doc_id')!r} has {len(provisions)} provisions (expected {TOP_K})")
        if not case.get("f0_initial_facts"):
            errors.append(f"case #{idx} {case.get('doc_id')!r} has empty f0_initial_facts")
        gold = case.get("gold_verdict") or {}
        if str(gold.get("overall_outcome") or "") not in {"supported", "partially_supported", "dismissed"}:
            errors.append(f"case #{idx} {case.get('doc_id')!r} has invalid gold overall_outcome")

    statuses = {str(c.get("e_fixed_status") or "") for c in cases}
    modes = {str(c.get("e_fixed_mode") or "") for c in cases}
    fingerprints = {str(c.get("r001_index_fingerprint") or "") for c in cases}
    if len(statuses) != 1:
        errors.append(f"mixed e_fixed_status values: {sorted(statuses)}")
    if len(modes) != 1:
        errors.append(f"mixed e_fixed_mode values: {sorted(modes)}")
    if len(fingerprints) != 1:
        errors.append(f"mixed r001_index_fingerprint values: {sorted(fingerprints)}")

    if errors:
        raise ValueError("R002 blind-only preflight failed:\n- " + "\n- ".join(errors))

    return {
        "num_cases": len(cases),
        "doc_ids": doc_ids,
        "doc_id_order_sha256": _hash_payload(doc_ids),
        "e_fixed_status": next(iter(statuses)),
        "e_fixed_mode": next(iter(modes)),
        "r001_index_fingerprint": next(iter(fingerprints)),
        "top_k": TOP_K,
        "provisions_per_case": sorted({len((c.get("e_fixed_packet") or {}).get("provisions") or []) for c in cases}),
    }


def hash_non_retrieval_fields(cases: Sequence[Mapping[str, Any]]) -> str:
    stripped = [
        {k: v for k, v in case.items() if k not in RETRIEVAL_FIELDS}
        for case in cases
    ]
    return _hash_payload(stripped)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(
    *,
    cases_path: Path,
    out_dir: Path,
    workers: int = 4,
    limit: Optional[int] = None,
    role: str = "judge",
    fallback_role: Optional[str] = "simulator_heldout",
    max_output_tokens: int = 1000,
    max_parse_retries: int = 2,
) -> Dict[str, Any]:
    cases_path = Path(cases_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_cases = load_cases(cases_path)
    meta = preflight(all_cases)

    sliced = False
    cases: List[Dict[str, Any]] = all_cases
    if limit is not None and limit > 0 and limit < len(all_cases):
        cases = all_cases[:limit]
        sliced = True
        preflight(cases)  # re-validate the actual slice

    cached = ExactHashCache(ckpt_dir / "r002_llm_cache.jsonl")
    ledger_path = out_dir / "api_ledger.jsonl"
    client = CommercialLLMClient(ledger_path=ledger_path)
    adjudicator = FrozenAdjudicator(
        client=client,
        role=role,
        fallback_role=fallback_role,
        cache=cached,
        max_output_tokens=max_output_tokens,
        max_parse_retries=max_parse_retries,
    )

    blind = run_blind_diagnostic(
        cases=cases,
        adjudicator=adjudicator,
        workers=workers,
        checkpoint_path=ckpt_dir / "r002_blind_ckpt.jsonl",
    )
    if not ledger_path.exists():
        ledger_path.write_text("", encoding="utf-8")

    # ---- post-run consistency checks -------------------------------------
    per_case = blind.get("per_case") or []
    got_ids = [str(r.get("doc_id")) for r in per_case]
    expected_ids = [str(c["doc_id"]) for c in cases]
    if len(per_case) != len(cases):
        raise RuntimeError(f"blind output has {len(per_case)} rows, expected {len(cases)}")
    if got_ids != expected_ids:
        raise RuntimeError("blind output doc_id order does not match the frozen case order")
    if int(blind.get("cases_rejected_for_blind_correctness") or 0) != 0:
        raise RuntimeError("blind diagnostic unexpectedly rejected cases")

    error_cases = [r for r in per_case if r.get("error")]
    ledger_summary = _summarize_api_ledger(ledger_path)
    total_logged = int(ledger_summary.get("total_logged_calls") or 0)
    cache_hits = sum(int(b.get("cache_hits") or 0) for b in (ledger_summary.get("by_role") or {}).values())
    network_calls = max(0, total_logged - cache_hits)

    # ---- write blind output ---------------------------------------------
    blind_path = out_dir / "r002_blind_diagnostic.json"
    _write_json_atomic(blind_path, blind)

    outputs = {}
    for name, path in (
        ("r002_blind_diagnostic.json", blind_path),
        ("api_ledger.jsonl", ledger_path),
        ("checkpoints/r002_blind_ckpt.jsonl", ckpt_dir / "r002_blind_ckpt.jsonl"),
        ("checkpoints/r002_llm_cache.jsonl", ckpt_dir / "r002_llm_cache.jsonl"),
    ):
        if path.is_file():
            outputs[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}

    manifest: Dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "human_expert_confirmed": False,
        "human_legal_review_required": True,
        "audit_authority_status": AUDIT_AUTHORITY_STATUS,
        "mode": "blind_only_reuse_frozen_e_fixed",
        "diagnostic_policy": "zero_inquiry_blind_diagnostic_only_zero_case_rejection",
        "num_cases": len(cases),
        "num_cases_in_input_file": len(all_cases),
        "sample_slice": {"applied": sliced, "limit": limit} if sliced else None,
        "cases_rejected_for_blind_correctness": 0,
        "input_cases": {
            "path": _rel(cases_path),
            "sha256": sha256_file(cases_path),
            "size_bytes": cases_path.stat().st_size,
            "num_cases": len(all_cases),
            "doc_id_order_sha256": meta["doc_id_order_sha256"],
            "non_retrieval_fields_sha256": hash_non_retrieval_fields(all_cases),
            "e_fixed_status": meta["e_fixed_status"],
            "e_fixed_mode": meta["e_fixed_mode"],
            "r001_index_fingerprint": meta["r001_index_fingerprint"],
            "top_k": meta["top_k"],
            "provisions_per_case": meta["provisions_per_case"],
        },
        "protocol": {
            "entry_point": "pilot_dataset.run_r002_blind_only.run",
            "runner": "pilot_dataset.build_r002_pilot50.run_blind_diagnostic",
            "inquiry_turns": 0,
            "uses_fact_extractor": False,
            "adjudicator_inputs": ["m_obs", "f0", "f_new=[]", "e_fixed"],
            "scoring": "gold overall_outcome + claim_verdicts, strict exact match",
            "case_rejection": "none (errors retained and scored)",
        },
        "adjudicator_config": {
            "primary_role": role,
            "fallback_role": fallback_role,
            "max_output_tokens": max_output_tokens,
            "max_parse_retries": max_parse_retries,
            "prompt_hashes": canonical_prompt_hashes(),
        },
        "execution": {
            "workers": workers,
            "ledger_path": _rel(ledger_path),
            "checkpoint_path": _rel(ckpt_dir / "r002_blind_ckpt.jsonl"),
            "cache_path": _rel(ckpt_dir / "r002_llm_cache.jsonl"),
        },
        "api_ledger_summary": ledger_summary,
        "api_call_counts": {
            "logical_calls_logged": total_logged,
            "cache_hits": cache_hits,
            "network_calls": network_calls,
            "cases": len(cases),
            "cases_with_error": len(error_cases),
            "effective_cases": len(cases) - len(error_cases),
        },
        "results": {
            "e_fixed_status": blind.get("e_fixed_status"),
            "e_fixed_mode": blind.get("e_fixed_mode"),
            "adjudicator_config": blind.get("adjudicator_config"),
            "overall_metrics": blind.get("overall_metrics"),
            "claim_level_metrics": blind.get("claim_level_metrics"),
            "by_cause": blind.get("by_cause"),
            "by_tier": blind.get("by_tier"),
            "error_doc_ids": [r["doc_id"] for r in error_cases],
        },
        "outputs": outputs,
    }
    manifest_path = out_dir / "r002_blind_manifest.json"
    _write_json_atomic(manifest_path, manifest)

    report_path = out_dir / "r002_blind_report.md"
    report_path.write_text(render_report(manifest), encoding="utf-8")
    manifest["outputs"]["r002_blind_manifest.json"] = {
        "sha256": sha256_file(manifest_path),
        "size_bytes": manifest_path.stat().st_size,
    }
    manifest["outputs"]["r002_blind_report.md"] = {
        "sha256": sha256_file(report_path),
        "size_bytes": report_path.stat().st_size,
    }
    _write_json_atomic(manifest_path, manifest)

    return {
        "blind": blind,
        "manifest": manifest,
        "cases": cases,
        "paths": {
            "blind": blind_path,
            "manifest": manifest_path,
            "report": report_path,
            "ledger": ledger_path,
        },
    }


def render_report(manifest: Mapping[str, Any]) -> str:
    overall = manifest["results"]["overall_metrics"]
    claim = manifest["results"]["claim_level_metrics"]
    cfg = manifest["results"]["adjudicator_config"] or {}
    counts = manifest["api_call_counts"]
    ledger = manifest["api_ledger_summary"]

    lines = [
        "# R002 混合检索（Hybrid RRF）零发问盲测报告",
        "",
        "> 本报告为**自动化预检结果**；`human_expert_confirmed = false`，仍需法学专家签核。",
        "",
        "## 1. 运行口径",
        "",
        f"- 入口：`{manifest['protocol']['entry_point']}` → `{manifest['protocol']['runner']}`",
        f"- 输入案件：`{manifest['input_cases']['path']}`",
        f"- 输入 SHA256：`{manifest['input_cases']['sha256']}`",
        f"- 案件数：`{manifest['num_cases']}`（输入文件 `{manifest['num_cases_in_input_file']}`）",
        f"- `E_fixed`：`{manifest['input_cases']['e_fixed_status']}` / `{manifest['input_cases']['e_fixed_mode']}` / fingerprint `{manifest['input_cases']['r001_index_fingerprint']}`",
        f"- 发问轮数：`{manifest['protocol']['inquiry_turns']}`（零发问）；不使用事实抽取器：`{not manifest['protocol']['uses_fact_extractor']}`",
        f"- 案件拒绝：`{manifest['protocol']['case_rejection']}`",
        "",
        "## 2. 模型与调用量",
        "",
        "| 项目 | 数值 |",
        "|---|---|",
        f"| 主裁定角色 / 回退 | `{cfg.get('primary_role')}` / `{cfg.get('fallback_role')}` |",
        f"| 实际观测模型 | `{json.dumps(cfg.get('models_observed', {}), ensure_ascii=False)}` |",
        f"| 回退次数 / 缓存命中 / 错误 | `{cfg.get('fallback_used_count')}` / `{cfg.get('cache_hits')}` / `{cfg.get('error_count')}` |",
        f"| 台账记录调用（含缓存命中） | `{counts['logical_calls_logged']}` |",
        f"| 其中缓存命中 | `{counts['cache_hits']}` |",
        f"| 真实网络调用 | `{counts['network_calls']}` |",
        f"| 总 token | `{ledger.get('total_tokens')}` |",
        f"| 有错误案件 / 有效样本 | `{counts['cases_with_error']}` / `{counts['effective_cases']}` |",
        "",
        "## 3. 聚合指标",
        "",
        "| 指标 | 案件级 | 请求级（claim） |",
        "|---|---|---|",
        f"| 样本数 | {overall['count']} | {claim['count']} |",
        f"| 正确数 | {overall['correct']} | {claim['correct']} |",
        f"| 精确准确率 | {overall['exact_accuracy']:.4f} | {claim['exact_accuracy']:.4f} |",
        f"| Macro-F1（3 类） | {overall['macro_f1']:.4f} | {claim['macro_f1']:.4f} |",
        "",
        "### 按案由",
        "",
        "| cause_key | n | 案件准确率 | 案件 Macro-F1 | claim 准确率 | claim Macro-F1 |",
        "|---|---|---|---|---|---|",
    ]
    for cause, row in sorted(manifest["results"]["by_cause"].items()):
        lines.append(
            f"| `{cause}` | {row['count']} | {row['overall_accuracy']:.4f} | "
            f"{row['overall_macro_f1']:.4f} | {row['claim_accuracy']:.4f} | {row['claim_macro_f1']:.4f} |"
        )

    lines += [
        "",
        "## 4. 产物",
        "",
    ]
    for name in sorted(manifest["outputs"]):
        lines.append(f"- `{name}` — `{manifest['outputs'][name]['sha256']}`")
    lines += [
        "",
        "> 完整判决、隐藏事实与原文证据仅保留在本地，未上传。",
        "",
    ]
    return "\n".join(lines)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R002 blind-only diagnostic on frozen hybrid cases.")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test slice; not comparable to the baseline.")
    parser.add_argument("--role", type=str, default="judge")
    parser.add_argument("--fallback-role", type=str, default="simulator_heldout")
    parser.add_argument("--max-output-tokens", type=int, default=1000)
    parser.add_argument("--max-parse-retries", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    result = run(
        cases_path=args.cases,
        out_dir=args.out_dir,
        workers=args.workers,
        limit=args.limit,
        role=args.role,
        fallback_role=args.fallback_role,
        max_output_tokens=args.max_output_tokens,
        max_parse_retries=args.max_parse_retries,
    )
    m = result["manifest"]
    o = m["results"]["overall_metrics"]
    c = m["results"]["claim_level_metrics"]
    counts = m["api_call_counts"]
    print(f"[R002 blind] cases={m['num_cases']} errors={counts['cases_with_error']} "
          f"network_calls={counts['network_calls']} tokens={m['api_ledger_summary']['total_tokens']}")
    print(f"[R002 blind] overall acc={o['exact_accuracy']:.4f} macroF1={o['macro_f1']:.4f} | "
          f"claim acc={c['exact_accuracy']:.4f} macroF1={c['macro_f1']:.4f}")
    print(f"[R002 blind] wrote {result['paths']['blind']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
