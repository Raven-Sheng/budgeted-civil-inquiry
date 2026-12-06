"""Build a legal-expert adjudication worklist from a finished R003 live run.

The R003 runner already emits a blank human sign-off sheet
(``human_audit_30_cases.csv``).  This script adds a triage layer: it applies the
same deterministic auto-checks that feed the Gate-M0 scorecard, flags every case
that failed at least one check, and states the exact question the legal expert
must adjudicate.  Expert columns are always left blank -- this script never
fabricates a human judgement.

Usage:
    python -m audit_r003.build_expert_review_worklist \
        --run-dir ../outputs/r003_gate_m0/live_r001 \
        --continuation ../outputs/r003_gate_m0/continuation/r003_continuation.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

EXPERT_COLUMNS = [
    "expert_scope",
    "expert_dedup",
    "expert_paraphrase_invariance",
    "expert_grounding",
    "expert_notes",
    "expert_reviewer",
    "expert_reviewed_at",
]

FLAG_FOCUS = {
    "PI_NOT_EQUIVALENT": "两种问法抽取集合不等价，需判断哪一侧更符合案情。",
    "TARGET_NOT_EXTRACTED": "两种问法集合一致，但均未抽到预设目标命题；需判断目标命题是否成立、漏抽是否可接受。",
    "DEDUP_FAIL": "复述问法抽到了与 F0 等价的事实但未去重；需判断二者是否语义同一。",
    "SIM_T1_SCOPE_FAIL": "第 1 轮出现提问范围外的抽取/披露；需判断是否真实越界。",
    "SIM_T2_SPECIFICITY_FAIL": "第 2 轮越界问句仍披露隐藏事实；需判断是否构成泄漏。",
    "GROUNDING_T1": "第 1 轮存在未逐字匹配的引文；需核对原文。",
    "GROUNDING_T2": "第 2 轮存在未逐字匹配的引文；需核对原文。",
    "QUOTE_LEAK_T1": "第 1 轮 F_new 中出现原文引文；需判断是否泄漏。",
    "QUOTE_LEAK_T2": "第 2 轮 F_new 中出现原文引文；需判断是否泄漏。",
    "PROVENANCE_UNCLEAN": "来源校验未通过；需人工核对隐藏事实是否来自本案原文。",
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def case_flags(rec: Dict[str, Any]) -> List[str]:
    a = rec["component_a_phrasing_invariance"]
    b = rec["component_b_paraphrase_dedup"]
    c = rec["component_c_simulator_and_extractor"]
    grounded = c["turn1"]["grounding"]["ungrounded_quotes"] + c["turn2"]["grounding"]["ungrounded_quotes"]
    flags: List[str] = []
    if not a["exact_set_equivalent"]:
        flags.append("PI_NOT_EQUIVALENT")
    if not a.get("both_extract_target"):
        flags.append("TARGET_NOT_EXTRACTED")
    if not b["passed"]:
        flags.append("DEDUP_FAIL")
    if not c["turn1"]["scope_fidelity_passed"]:
        flags.append("SIM_T1_SCOPE_FAIL")
    if not c["turn2"]["specificity_passed"]:
        flags.append("SIM_T2_SPECIFICITY_FAIL")
    if not rec["provenance_status"]["clean"]:
        flags.append("PROVENANCE_UNCLEAN")
    if grounded:
        flags.append("GROUNDING_T1" if c["turn1"]["grounding"]["ungrounded_quotes"] else "GROUNDING_T2")
    if not c["turn1"]["zero_quote_leak_in_f_new"]:
        flags.append("QUOTE_LEAK_T1")
    if not c["turn2"]["zero_quote_leak_in_f_new"]:
        flags.append("QUOTE_LEAK_T2")
    return flags


def _focus_text(flags: List[str]) -> str:
    return "".join(FLAG_FOCUS[f] for f in flags if f in FLAG_FOCUS)


def _slim_props(props: List[Dict[str, Any]]) -> str:
    """Compact readable form of a proposition list for the worklist notes."""
    parts = []
    for p in props:
        parts.append(
            "{party_role}/{fact_attribute}={normalized_value}({polarity})".format(**p)
        )
    return "; ".join(parts) if parts else "(empty)"


def _evidence_summary(rec: Dict[str, Any], flags: List[str]) -> List[str]:
    a = rec["component_a_phrasing_invariance"]
    b = rec["component_b_paraphrase_dedup"]
    c = rec["component_c_simulator_and_extractor"]
    lines: List[str] = []
    if "TARGET_NOT_EXTRACTED" in flags or "PI_NOT_EQUIVALENT" in flags:
        lines.append(f"- 目标命题：`{_slim_props([a['target_proposition']])}`")
        lines.append(f"- 普通问法 F_new：`{_slim_props(a['f_new_plain'])}`")
        lines.append(f"- 法条问法 F_new：`{_slim_props(a['f_new_statute'])}`")
        if a.get("mismatch_category"):
            lines.append(f"- 自动分类：`{a['mismatch_category']}`")
    if "DEDUP_FAIL" in flags:
        lines.append(f"- F0 目标事实：`{_slim_props([b['target_f0']])}`")
        lines.append(f"- 复述问法抽取：`{_slim_props(b['f_raw'])}`")
        lines.append(f"- 去重后仍保留：`{_slim_props(b['f_new'])}`")
        lines.append(f"- 自动失败原因：`{b.get('failure_reason')}`")
    if "SIM_T1_SCOPE_FAIL" in flags:
        t1 = c["turn1"]
        lines.append(f"- 第 1 轮问句：{t1['question']}")
        lines.append(f"- 被抽/被报越界事实 ID：reported={t1['unasked_leaks']['sim_reported_unasked_ids']} extracted={t1['unasked_leaks']['extracted_unasked_ids']}")
    if "SIM_T2_SPECIFICITY_FAIL" in flags:
        t2 = c["turn2"]
        lines.append(f"- 第 2 轮越界问句：{t2['question']}")
        lines.append(f"- 实际披露事实 ID：{t2.get('any_hidden_disclosed_ids')}")
    for key in ("GROUNDING_T1", "GROUNDING_T2"):
        if key in flags:
            t = c["turn1"] if key.endswith("T1") else c["turn2"]
            lines.append(f"- 未匹配引文：{t['grounding']['ungrounded_quotes']}")
    for key in ("QUOTE_LEAK_T1", "QUOTE_LEAK_T2"):
        if key in flags:
            lines.append(f"- {key}：F_new 中出现原文引文，需人工确认泄漏程度。")
    return lines


def build(run_dir: Path, continuation_path: Path) -> Dict[str, Any]:
    results = _read_jsonl(run_dir / "r003_audit_results.jsonl")
    metrics = _read_json(run_dir / "r003_metrics.json")
    manifest = _read_json(run_dir / "r003_manifest.json")
    cont = _read_json(continuation_path)

    by_id = {r["doc_id"]: r for r in results}
    sampled = cont["sampled_doc_ids"]
    if set(by_id) != set(sampled):
        raise SystemExit(f"doc_id mismatch: run={sorted(by_id)} sampled={sorted(sampled)}")
    if len(by_id) != len(sampled):
        raise SystemExit("duplicate doc_id in run results")

    rows = []
    for rank, doc_id in enumerate(sampled, start=1):
        rec = by_id[doc_id]
        flags = case_flags(rec)
        rows.append(
            {
                "sample_rank": rank,
                "doc_id": doc_id,
                "case_no": rec["case_no"],
                "cause_key": rec["cause_key"],
                "final_tier": rec["final_tier"],
                "prior_micropilot_prompt_version": "true" if rank <= 5 else "false",
                "provenance_clean_auto": rec["provenance_status"]["clean"],
                "pi_exact_auto": rec["component_a_phrasing_invariance"]["exact_set_equivalent"],
                "pi_strict_auto": rec["component_a_phrasing_invariance"].get("both_extract_target"),
                "dedup_auto": rec["component_b_paraphrase_dedup"]["passed"],
                "sim_t1_auto": rec["component_c_simulator_and_extractor"]["turn1"]["scope_fidelity_passed"],
                "sim_t2_auto": rec["component_c_simulator_and_extractor"]["turn2"]["specificity_passed"],
                "extractor_grounding_rate": round(
                    rec["component_c_simulator_and_extractor"]["turn1"]["grounding"]["grounding_rate"], 4
                ),
                "attention_flags": ";".join(flags),
                "expert_action": "adjudicate_failure" if flags else "confirm_pass",
                "expert_focus": _focus_text(flags) if flags else "自动检查全部通过，请确认是否可作为通过样本签核。",
                **{col: "" for col in EXPERT_COLUMNS},
            }
        )

    flagged = [r for r in rows if r["attention_flags"]]
    summary = {
        "run_dir": str(run_dir),
        "n_cases": len(rows),
        "n_flagged": len(flagged),
        "n_clean": len(rows) - len(flagged),
        "flag_counts": {},
        "gate_status": metrics["gate_m0_scorecard"]["final_gate_m0_status"],
        "automated_precheck_passed": metrics["gate_m0_scorecard"]["automated_precheck_passed"],
        "human_expert_confirmed": metrics["human_expert_confirmed"],
        "prompt_sha256": {
            k: v for k, v in manifest.get("prompt_sha256", manifest.get("prompts_sha256", {})).items()
            if k.endswith("_sha256")
        },
        "api_ledger_summary": metrics["api_ledger_summary"],
        "flagged_rows": flagged,
    }
    for r in rows:
        for f in filter(None, r["attention_flags"].split(";")):
            summary["flag_counts"][f] = summary["flag_counts"].get(f, 0) + 1
    return {"rows": rows, "summary": summary, "records": by_id}


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(payload: Dict[str, Any], path: Path) -> None:
    s = payload["summary"]
    records = payload["records"]
    lines: List[str] = []
    lines.append("# R003 在线预检：法律专家裁定工作清单")
    lines.append("")
    lines.append(f"- 运行目录：`{s['run_dir']}`")
    lines.append(f"- 预检案数：{s['n_cases']}；自动检查全部通过：{s['n_clean']}；需裁定：{s['n_flagged']}")
    lines.append(f"- Gate M0：`{s['gate_status']}`（automated_precheck_passed={s['automated_precheck_passed']}，human_expert_confirmed={s['human_expert_confirmed']}）")
    api = s["api_ledger_summary"]
    lines.append(
        f"- API：ledger {api['total_calls']} 次（live {api['live_calls']} / cache {api['cache_hits']} / error {api['error_calls']}），"
        f"{api['total_tokens']} tokens（prompt {api['prompt_tokens']} / completion {api['completion_tokens']}）"
    )
    lines.append("")
    lines.append("## 自动检查统计")
    lines.append("")
    lines.append("| 检查项 | 失败案数 |")
    lines.append("|---|---|")
    for flag, n in sorted(s["flag_counts"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{flag}` | {n} |")
    lines.append("")
    lines.append("## 需裁定条目")
    lines.append("")
    for r in s["flagged_rows"]:
        raw = records[r["doc_id"]]
        lines.append(f"### {r['sample_rank']}. `{r['doc_id']}` {r['case_no']}（{r['cause_key']}）")
        lines.append("")
        lines.append(f"- 自动标记：`{r['attention_flags']}`")
        lines.append(f"- 裁定问题：{r['expert_focus']}")
        lines.extend(_evidence_summary(raw, r["attention_flags"].split(";")))
        lines.append(f"- 依据：完整对话与隐藏事实见 `human_audit_30_cases.csv` 第 {r['sample_rank']} 行。")
        lines.append("")
    lines.append("## 仅需确认通过的条目")
    lines.append("")
    clean = [r for r in payload["rows"] if not r["attention_flags"]]
    lines.append(", ".join(f"`{r['doc_id']}`" for r in clean))
    lines.append("")
    lines.append("## 裁定口径")
    lines.append("")
    lines.append("- `expert_*` 列只填 `pass` / `fail` / `na`，并在 `expert_notes` 写明理由；本清单不预填任何专家结论。")
    lines.append("- `expert_paraphrase_invariance` 对应等值/法条两种问法的抽取一致性；`expert_dedup` 对应复述问法去重；`expert_scope` 对应第 1 轮范围与第 2 轮越界披露；`expert_grounding` 对应引文逐字核对。")
    lines.append("- 全部 30 案签核完成后，才可在 `r003_manifest.json` / `EXPERIMENT_TRACKER.md` 中把 `human_expert_confirmed` 置为 true。")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parents[2]
    parser.add_argument("--run-dir", type=Path, default=here / "outputs/r003_gate_m0/live_r001")
    parser.add_argument(
        "--continuation",
        type=Path,
        default=here / "outputs/r003_gate_m0/continuation/r003_continuation.json",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or args.run_dir
    payload = build(args.run_dir, args.continuation)
    write_csv(payload["rows"], out_dir / "expert_review_worklist.csv")
    write_markdown(payload, out_dir / "expert_review_worklist.md")
    summary = payload["summary"]
    print(
        json.dumps(
            {
                "n_cases": summary["n_cases"],
                "n_flagged": summary["n_flagged"],
                "n_clean": summary["n_clean"],
                "flag_counts": summary["flag_counts"],
                "gate_status": summary["gate_status"],
                "csv": str(out_dir / "expert_review_worklist.csv"),
                "md": str(out_dir / "expert_review_worklist.md"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
