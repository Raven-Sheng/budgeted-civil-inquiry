"""Compare the R002 BM25 and Hybrid-RRF zero-inquiry blind runs case by case.

The comparison is deliberately strict about *protocol parity* before it compares
any metric:

1. identical 50-case set and order,
2. byte-identical case content outside the retrieval fields
   (``e_fixed_packet`` / ``e_fixed_status`` / ``e_fixed_mode`` /
   ``r001_index_fingerprint``),
3. identical blind protocol (zero inquiry, no fact extractor, no rejection),
4. identical adjudicator prompt hashes and scoring code version,
5. observed judge/fallback models and cache behaviour.

Only then are metric deltas, per-cause deltas, and paired discordance
(McNemar exact) reported.  Any failed parity check downgrades the comparability
verdict instead of being silently ignored.

Usage::

    python -m pilot_dataset.compare_r002_blind \
        --bm25-blind experiments/outputs/r002_pilot50/pilot50_blind_diagnostic.json \
        --bm25-cases experiments/outputs/r002_pilot50/pilot50_cases.jsonl \
        --bm25-manifest experiments/outputs/r002_pilot50/r002_manifest.json \
        --hybrid-blind experiments/outputs/r002_pilot50/hybrid_r001/blind/r002_blind_diagnostic.json \
        --hybrid-cases experiments/outputs/r002_pilot50/hybrid_r001/pilot50_cases.jsonl \
        --hybrid-manifest experiments/outputs/r002_pilot50/hybrid_r001/r002_blind_manifest.json \
        --out-dir experiments/outputs/r002_pilot50/hybrid_r001/blind
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pilot_dataset.build_r002_pilot50 import scored_claim_outcomes  # noqa: E402
from pilot_dataset.run_r002_blind_only import (  # noqa: E402
    RETRIEVAL_FIELDS,
    hash_non_retrieval_fields,
    load_cases,
    sha256_file,
)

ADJUDICATOR_PROMPT_KEYS = (
    "adjudicator_canonical_system_sha256",
    "adjudicator_canonical_user_sha256",
    "adjudicator_raw_system_sha256",
    "adjudicator_raw_user_sha256",
)
STATUTE_PROMPT_KEYS = ("fact_extractor_system_sha256", "fact_extractor_user_sha256")


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(Path(path).resolve())


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


# ---------------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------------

def check_parity(
    bm25_cases: Sequence[Mapping[str, Any]],
    hybrid_cases: Sequence[Mapping[str, Any]],
    bm25_manifest: Mapping[str, Any],
    hybrid_manifest: Mapping[str, Any],
    bm25_blind: Mapping[str, Any],
    hybrid_blind: Mapping[str, Any],
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    b_ids = [str(c["doc_id"]) for c in bm25_cases]
    h_ids = [str(c["doc_id"]) for c in hybrid_cases]
    add("same_case_count", len(b_ids) == len(h_ids), {"bm25": len(b_ids), "hybrid": len(h_ids)})
    add("same_doc_id_order", b_ids == h_ids, {"mismatches": sum(1 for x, y in zip(b_ids, h_ids) if x != y)})

    b_stripped = [{k: v for k, v in c.items() if k not in RETRIEVAL_FIELDS} for c in bm25_cases]
    h_stripped = [{k: v for k, v in c.items() if k not in RETRIEVAL_FIELDS} for c in hybrid_cases]
    field_diffs: Dict[str, int] = {}
    diff_docs: List[str] = []
    for b_case, h_case in zip(b_stripped, h_stripped):
        if _canonical_json_bytes(b_case) != _canonical_json_bytes(h_case):
            diff_docs.append(str(b_case.get("doc_id")))
            for key in sorted(set(b_case) | set(h_case)):
                if b_case.get(key) != h_case.get(key):
                    field_diffs[key] = field_diffs.get(key, 0) + 1
    add(
        "identical_non_retrieval_fields",
        not diff_docs,
        {"diff_cases": len(diff_docs), "diff_doc_ids": diff_docs[:5], "field_diff_counts": field_diffs},
    )
    add(
        "declared_retrieval_modes_are_bm25_and_hybrid",
        bm25_manifest.get("e_fixed_mode") == "bm25"
        and (hybrid_manifest.get("input_cases", {}).get("e_fixed_mode") or hybrid_blind.get("e_fixed_mode")) == "hybrid",
        {
            "bm25_mode": bm25_manifest.get("e_fixed_mode"),
            "hybrid_mode": hybrid_manifest.get("input_cases", {}).get("e_fixed_mode")
            or hybrid_manifest.get("e_fixed_mode")
            or hybrid_blind.get("e_fixed_mode"),
        },
    )

    # Blind protocol / scoring parity
    add(
        "same_pipeline_version",
        bm25_blind.get("pipeline_version") == hybrid_blind.get("pipeline_version"),
        {"bm25": bm25_blind.get("pipeline_version"), "hybrid": hybrid_blind.get("pipeline_version")},
    )
    add(
        "same_diagnostic_policy",
        bm25_blind.get("diagnostic_policy") == hybrid_blind.get("diagnostic_policy"),
        {"policy": hybrid_blind.get("diagnostic_policy")},
    )
    add(
        "zero_case_rejection",
        int(bm25_blind.get("cases_rejected_for_blind_correctness") or 0) == 0
        and int(hybrid_blind.get("cases_rejected_for_blind_correctness") or 0) == 0,
        {
            "bm25": bm25_blind.get("cases_rejected_for_blind_correctness"),
            "hybrid": hybrid_blind.get("cases_rejected_for_blind_correctness"),
        },
    )

    b_prompts = (bm25_manifest.get("prompt_hashes") or {}).get("canonical_prompts") or {}
    h_prompts = (hybrid_manifest.get("adjudicator_config") or {}).get("prompt_hashes") or (
        (hybrid_manifest.get("prompt_hashes") or {}).get("canonical_prompts") or {}
    )
    adjudicator_equal = all(b_prompts.get(k) == h_prompts.get(k) for k in ADJUDICATOR_PROMPT_KEYS)
    add(
        "adjudicator_prompt_hashes_identical",
        adjudicator_equal,
        {k: {"bm25": b_prompts.get(k), "hybrid": h_prompts.get(k)} for k in ADJUDICATOR_PROMPT_KEYS},
    )
    add(
        "bundle_hashes_differ_only_due_to_fact_extractor",
        b_prompts.get("bundle_sha256") != h_prompts.get("bundle_sha256")
        and all(b_prompts.get(k) == h_prompts.get(k) for k in ADJUDICATOR_PROMPT_KEYS),
        {
            "bm25_bundle": b_prompts.get("bundle_sha256"),
            "hybrid_bundle": h_prompts.get("bundle_sha256"),
            "fact_extractor_bm25": b_prompts.get("fact_extractor_system_sha256"),
            "fact_extractor_hybrid": h_prompts.get("fact_extractor_system_sha256"),
            "used_by_blind_path": False,
        },
    )

    # Observed models / fallback / cache parity (runtime, not protocol)
    b_cfg = bm25_blind.get("adjudicator_config") or {}
    h_cfg = hybrid_blind.get("adjudicator_config") or {}
    add(
        "same_primary_and_fallback_role",
        (b_cfg.get("primary_role"), b_cfg.get("fallback_role"))
        == (h_cfg.get("primary_role"), h_cfg.get("fallback_role")),
        {
            "bm25": [b_cfg.get("primary_role"), b_cfg.get("fallback_role")],
            "hybrid": [h_cfg.get("primary_role"), h_cfg.get("fallback_role")],
        },
    )

    failed = [c for c in checks if not c["passed"]]
    return {
        "checks": checks,
        "failed_checks": [c["check"] for c in failed],
        "all_passed": not failed,
        "non_retrieval_fields_sha256": {
            "bm25": hash_non_retrieval_fields(bm25_cases),
            "hybrid": hash_non_retrieval_fields(hybrid_cases),
        },
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _metric_row(blind: Mapping[str, Any]) -> Dict[str, Any]:
    o = blind["overall_metrics"]
    c = blind["claim_level_metrics"]
    cfg = blind.get("adjudicator_config") or {}
    stats = blind.get("token_and_latency_stats") or {}
    return {
        "num_cases": blind.get("num_cases"),
        "overall_correct": o["correct"],
        "overall_accuracy": o["exact_accuracy"],
        "overall_macro_f1": o["macro_f1"],
        "claim_count": c["count"],
        "claim_correct": c["correct"],
        "claim_accuracy": c["exact_accuracy"],
        "claim_macro_f1": c["macro_f1"],
        "fallback_used": cfg.get("fallback_used_count"),
        "cache_hits": cfg.get("cache_hits"),
        "errors": cfg.get("error_count"),
        "models_observed": cfg.get("models_observed"),
        "total_tokens": stats.get("total_tokens"),
        "avg_latency_ms": stats.get("avg_latency_ms"),
    }


def _paired_case_outcomes(
    bm25_blind: Mapping[str, Any],
    hybrid_blind: Mapping[str, Any],
) -> Dict[str, Any]:
    b_by_doc = {r["doc_id"]: r for r in bm25_blind["per_case"]}
    h_by_doc = {r["doc_id"]: r for r in hybrid_blind["per_case"]}
    shared = [d for d in b_by_doc if d in h_by_doc]
    improved = [d for d in shared if not b_by_doc[d]["overall_correct"] and h_by_doc[d]["overall_correct"]]
    regressed = [d for d in shared if b_by_doc[d]["overall_correct"] and not h_by_doc[d]["overall_correct"]]
    return {
        "paired_cases": len(shared),
        "improved": improved,
        "regressed": regressed,
        "unchanged_correct": sum(1 for d in shared if b_by_doc[d]["overall_correct"] and h_by_doc[d]["overall_correct"]),
        "unchanged_wrong": sum(1 for d in shared if not b_by_doc[d]["overall_correct"] and not h_by_doc[d]["overall_correct"]),
        "mcnemar_p": _mcnemar_exact(len(improved), len(regressed)),
        "flips": [
            {
                "doc_id": d,
                "case_no": b_by_doc[d].get("case_no"),
                "bm25_gold": b_by_doc[d]["gold_overall_outcome"],
                "bm25_pred": b_by_doc[d]["pred_overall_outcome"],
                "hybrid_gold": h_by_doc[d]["gold_overall_outcome"],
                "hybrid_pred": h_by_doc[d]["pred_overall_outcome"],
                "direction": "improved" if d in improved else ("regressed" if d in regressed else "same"),
            }
            for d in improved + regressed
        ],
    }


def _paired_claim_outcomes(
    bm25_blind: Mapping[str, Any],
    hybrid_blind: Mapping[str, Any],
) -> Dict[str, Any]:
    def keyed(blind: Mapping[str, Any]) -> Dict[Tuple[str, int], bool]:
        out: Dict[Tuple[str, int], bool] = {}
        for case in blind["per_case"]:
            for idx, gold, predicted in scored_claim_outcomes(case):
                out[(case["doc_id"], idx)] = predicted == gold
        return out

    b = keyed(bm25_blind)
    h = keyed(hybrid_blind)
    shared = [k for k in b if k in h]
    improved = sum(1 for k in shared if not b[k] and h[k])
    regressed = sum(1 for k in shared if b[k] and not h[k])
    return {
        "paired_claims": len(shared),
        "improved": improved,
        "regressed": regressed,
        "unchanged_correct": sum(1 for k in shared if b[k] and h[k]),
        "unchanged_wrong": sum(1 for k in shared if not b[k] and not h[k]),
        "mcnemar_p": _mcnemar_exact(improved, regressed),
    }


def _by_cause_table(bm25_blind: Mapping[str, Any], hybrid_blind: Mapping[str, Any]) -> List[Dict[str, Any]]:
    causes = sorted(set(bm25_blind.get("by_cause") or {}) | set(hybrid_blind.get("by_cause") or {}))
    rows: List[Dict[str, Any]] = []
    for cause in causes:
        b = (bm25_blind.get("by_cause") or {}).get(cause) or {}
        h = (hybrid_blind.get("by_cause") or {}).get(cause) or {}
        rows.append(
            {
                "cause_key": cause,
                "count": h.get("count") or b.get("count"),
                "bm25_overall_accuracy": b.get("overall_accuracy"),
                "hybrid_overall_accuracy": h.get("overall_accuracy"),
                "delta_overall_accuracy": (
                    round(h.get("overall_accuracy", 0.0) - b.get("overall_accuracy", 0.0), 6)
                    if b and h
                    else None
                ),
                "bm25_claim_accuracy": b.get("claim_accuracy"),
                "hybrid_claim_accuracy": h.get("claim_accuracy"),
                "delta_claim_accuracy": (
                    round(h.get("claim_accuracy", 0.0) - b.get("claim_accuracy", 0.0), 6)
                    if b and h
                    else None
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def render_markdown(result: Mapping[str, Any]) -> str:
    b = result["metrics"]["bm25"]
    h = result["metrics"]["hybrid"]
    parity = result["parity"]
    case_paired = result["paired_case_outcomes"]
    claim_paired = result["paired_claim_outcomes"]

    def f4(x: Any) -> str:
        return f"{float(x):.4f}" if isinstance(x, (int, float)) else "n/a"

    lines = [
        "# R002 盲测对照：BM25 vs 混合检索（Hybrid RRF）",
        "",
        f"> **可比性结论**：{result['comparability']['verdict']}",
        f"> {result['comparability']['statement']}",
        "",
        "## 1. 协议一致性核验",
        "",
        "| 检查项 | 结果 | 说明 |",
        "|---|---|---|",
    ]
    for chk in parity["checks"]:
        detail = json.dumps(chk["detail"], ensure_ascii=False)
        if len(detail) > 220:
            detail = detail[:217] + "..."
        lines.append(f"| `{chk['check']}` | {'PASS' if chk['passed'] else 'FAIL'} | {detail} |")

    lines += [
        "",
        f"- 失败检查：`{parity['failed_checks'] or '无'}`",
        "",
        "## 2. 聚合指标对照",
        "",
        "| 指标 | BM25 | Hybrid RRF | Δ（Hybrid − BM25） |",
        "|---|---|---|---|",
        f"| 案件正确 / 总数 | {b['overall_correct']} / {b['num_cases']} | {h['overall_correct']} / {h['num_cases']} | {h['overall_correct'] - b['overall_correct']:+d} |",
        f"| 案件准确率 | {f4(b['overall_accuracy'])} | {f4(h['overall_accuracy'])} | {h['overall_accuracy'] - b['overall_accuracy']:+.4f} |",
        f"| 案件 Macro-F1 | {f4(b['overall_macro_f1'])} | {f4(h['overall_macro_f1'])} | {h['overall_macro_f1'] - b['overall_macro_f1']:+.4f} |",
        f"| claim 正确 / 总数 | {b['claim_correct']} / {b['claim_count']} | {h['claim_correct']} / {h['claim_count']} | {h['claim_correct'] - b['claim_correct']:+d} |",
        f"| claim 准确率 | {f4(b['claim_accuracy'])} | {f4(h['claim_accuracy'])} | {h['claim_accuracy'] - b['claim_accuracy']:+.4f} |",
        f"| claim Macro-F1 | {f4(b['claim_macro_f1'])} | {f4(h['claim_macro_f1'])} | {h['claim_macro_f1'] - b['claim_macro_f1']:+.4f} |",
        "",
        "### 运行观测（非协议差异，但影响可比性解读）",
        "",
        "| 项目 | BM25 | Hybrid RRF |",
        "|---|---|---|",
        f"| 实际模型 | `{json.dumps(b['models_observed'], ensure_ascii=False)}` | `{json.dumps(h['models_observed'], ensure_ascii=False)}` |",
        f"| 回退次数 | {b['fallback_used']} | {h['fallback_used']} |",
        f"| 缓存命中 | {b['cache_hits']} | {h['cache_hits']} |",
        f"| 错误数 | {b['errors']} | {h['errors']} |",
        f"| 总 token | {b['total_tokens']} | {h['total_tokens']} |",
        f"| 平均延迟 (ms) | {b['avg_latency_ms']} | {h['avg_latency_ms']} |",
        "",
        "## 3. 配对差异检验（同一 50 案）",
        "",
        "| 层级 | 配对样本 | Hybrid 改善 | Hybrid 变差 | 不变（对/错） | 精确 McNemar p |",
        "|---|---|---|---|---|---|",
        f"| 案件级 | {case_paired['paired_cases']} | {case_paired['improved'] if isinstance(case_paired['improved'], int) else len(case_paired['improved'])} | {case_paired['regressed'] if isinstance(case_paired['regressed'], int) else len(case_paired['regressed'])} | {case_paired['unchanged_correct']} / {case_paired['unchanged_wrong']} | {case_paired['mcnemar_p']:.4f} |",
        f"| claim 级 | {claim_paired['paired_claims']} | {claim_paired['improved']} | {claim_paired['regressed']} | {claim_paired['unchanged_correct']} / {claim_paired['unchanged_wrong']} | {claim_paired['mcnemar_p']:.4f} |",
        "",
        "> 配对检验仅描述本 50 案样本内的方向性，不构成总体显著性结论。",
        "",
        "## 4. 按案由",
        "",
        "| cause_key | n | BM25 案件准确率 | Hybrid 案件准确率 | Δ | BM25 claim 准确率 | Hybrid claim 准确率 | Δ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in result["by_cause"]:
        lines.append(
            f"| `{row['cause_key']}` | {row['count']} | {f4(row['bm25_overall_accuracy'])} | "
            f"{f4(row['hybrid_overall_accuracy'])} | {row['delta_overall_accuracy']:+.4f} | "
            f"{f4(row['bm25_claim_accuracy'])} | {f4(row['hybrid_claim_accuracy'])} | {row['delta_claim_accuracy']:+.4f} |"
        )

    lines += ["", "## 5. 逐案翻转", ""]
    if not case_paired["flips"]:
        lines.append("无案件级翻转。")
    else:
        lines += [
            "| doc_id | 案号 | 方向 | BM25 预测 | Hybrid 预测 | 金标准 |",
            "|---|---|---|---|---|---|",
        ]
        for flip in case_paired["flips"]:
            direction = "改善" if flip["direction"] == "improved" else "变差"
            lines.append(
                f"| `{flip['doc_id']}` | {flip['case_no']} | {direction} | {flip['bm25_pred']} | "
                f"{flip['hybrid_pred']} | {flip['hybrid_gold']} |"
            )

    lines += [
        "",
        "## 6. 产物",
        "",
    ]
    for name, meta in result["inputs"].items():
        lines.append(f"- 输入 `{name}`：`{meta['path']}` (`{meta['sha256']}`)")
    lines += [
        "",
        "> 完整判决、隐藏事实与原文证据仅保留在本地，未上传。",
        "",
    ]
    return "\n".join(lines)


def compare(
    *,
    bm25_blind_path: Path,
    bm25_cases_path: Path,
    bm25_manifest_path: Path,
    hybrid_blind_path: Path,
    hybrid_cases_path: Path,
    hybrid_manifest_path: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    bm25_blind = _load_json(bm25_blind_path)
    hybrid_blind = _load_json(hybrid_blind_path)
    if "results" in hybrid_blind and "overall_metrics" in hybrid_blind["results"]:
        # Accept the blind manifest too, but prefer the raw blind output.
        hybrid_blind = {
            **hybrid_blind,
            "overall_metrics": hybrid_blind["results"]["overall_metrics"],
            "claim_level_metrics": hybrid_blind["results"]["claim_level_metrics"],
            "by_cause": hybrid_blind["results"]["by_cause"],
            "by_tier": hybrid_blind["results"]["by_tier"],
            "adjudicator_config": hybrid_blind["results"].get("adjudicator_config"),
        }
    bm25_cases = load_cases(bm25_cases_path)
    hybrid_cases = load_cases(hybrid_cases_path)
    bm25_manifest = _load_json(bm25_manifest_path)
    hybrid_manifest = _load_json(hybrid_manifest_path)

    if len(bm25_blind.get("per_case") or []) != len(bm25_cases):
        raise ValueError("BM25 blind output does not match its case file")
    if len(hybrid_blind.get("per_case") or []) != len(hybrid_cases):
        raise ValueError("Hybrid blind output does not match its case file")

    parity = check_parity(
        bm25_cases, hybrid_cases, bm25_manifest, hybrid_manifest, bm25_blind, hybrid_blind
    )
    b_metrics = _metric_row(bm25_blind)
    h_metrics = _metric_row(hybrid_blind)
    paired_case = _paired_case_outcomes(bm25_blind, hybrid_blind)
    paired_claim = _paired_claim_outcomes(bm25_blind, hybrid_blind)
    by_cause = _by_cause_table(bm25_blind, hybrid_blind)

    # Comparability verdict
    protocol_ok = parity["all_passed"]
    runtime_diffs = [
        name
        for name, ok in (
            ("observed_models", b_metrics["models_observed"] == h_metrics["models_observed"]),
            ("fallback_count", b_metrics["fallback_used"] == h_metrics["fallback_used"]),
            ("cache_hits", b_metrics["cache_hits"] == h_metrics["cache_hits"]),
        )
        if not ok
    ]
    if protocol_ok and not runtime_diffs:
        verdict = "comparable"
        statement = (
            "案件内容（除 E_fixed）、零发问协议、裁定提示词与评分口径一致，实际模型/回退/缓存一致；"
            "差异可归因于 E_fixed 检索包（BM25 vs Hybrid RRF）。"
        )
    elif protocol_ok and runtime_diffs:
        verdict = "comparable_with_runtime_differences"
        statement = (
            "案件内容、零发问协议、裁定提示词与评分口径一致，但运行期存在差异："
            + "、".join(runtime_diffs)
            + "；指标差异不能完全归因于 E_fixed，需按“部分可比”解读。"
        )
    else:
        verdict = "not_directly_comparable"
        statement = "协议一致性核验未全部通过，指标差异不可直接归因于 E_fixed。见第 1 节失败项。"

    result: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "comparability": {
            "verdict": verdict,
            "statement": statement,
            "protocol_all_passed": protocol_ok,
            "runtime_differences": runtime_diffs,
        },
        "parity": parity,
        "metrics": {"bm25": b_metrics, "hybrid": h_metrics},
        "paired_case_outcomes": paired_case,
        "paired_claim_outcomes": paired_claim,
        "by_cause": by_cause,
        "inputs": {
            "bm25_blind": {"path": _rel(bm25_blind_path), "sha256": sha256_file(bm25_blind_path)},
            "bm25_cases": {"path": _rel(bm25_cases_path), "sha256": sha256_file(bm25_cases_path)},
            "bm25_manifest": {"path": _rel(bm25_manifest_path), "sha256": sha256_file(bm25_manifest_path)},
            "hybrid_blind": {"path": _rel(hybrid_blind_path), "sha256": sha256_file(hybrid_blind_path)},
            "hybrid_cases": {"path": _rel(hybrid_cases_path), "sha256": sha256_file(hybrid_cases_path)},
            "hybrid_manifest": {"path": _rel(hybrid_manifest_path), "sha256": sha256_file(hybrid_manifest_path)},
        },
    }

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "r002_bm25_vs_hybrid_comparison.json"
    md_path = out_dir / "r002_bm25_vs_hybrid_comparison.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")
    result["paths"] = {"json": str(json_path), "md": str(md_path)}
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare R002 BM25 vs Hybrid blind diagnostics.")
    parser.add_argument("--bm25-blind", type=Path, required=True)
    parser.add_argument("--bm25-cases", type=Path, required=True)
    parser.add_argument("--bm25-manifest", type=Path, required=True)
    parser.add_argument("--hybrid-blind", type=Path, required=True)
    parser.add_argument("--hybrid-cases", type=Path, required=True)
    parser.add_argument("--hybrid-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    result = compare(
        bm25_blind_path=args.bm25_blind,
        bm25_cases_path=args.bm25_cases,
        bm25_manifest_path=args.bm25_manifest,
        hybrid_blind_path=args.hybrid_blind,
        hybrid_cases_path=args.hybrid_cases,
        hybrid_manifest_path=args.hybrid_manifest,
        out_dir=args.out_dir,
    )
    print(json.dumps({
        "verdict": result["comparability"]["verdict"],
        "failed_checks": result["parity"]["failed_checks"],
        "bm25_acc": result["metrics"]["bm25"]["overall_accuracy"],
        "hybrid_acc": result["metrics"]["hybrid"]["overall_accuracy"],
        "case_mcnemar_p": result["paired_case_outcomes"]["mcnemar_p"],
        "paths": result["paths"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
