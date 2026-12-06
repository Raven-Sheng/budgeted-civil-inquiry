"""FMOC-AWR Task R003: GATE M0 30-Case Audit Harness & Human Legal Review Pack.

Provides:
- Stratified deterministic 30-case sampling across all 6 civil causes (preserving P1/P2/P3 diversity)
- Component A: 30 identical-proposition phrasing-invariance pairs (plain vs. statute-laden + tag wall stress test)
- Component B: 30-case paraphrase-deduplication check against F0(c0)
- Component C: 60-turn litigant simulator scope-fidelity & Stage-1 extractor faithfulness check
- Component D: UTF-8-SIG CSV & structured Markdown human legal expert audit package
- Resumable checkpointing, exact-hash caching, metrics aggregation, report & SHA-256 manifest generation
"""

from .run_r003_audit import (
    AUDIT_AUTHORITY_STATUS,
    GATE_M0_TARGETS,
    HUMAN_EXPERT_CONFIRMED,
    R003_PIPELINE_VERSION,
    aggregate_r003_metrics,
    audit_single_case,
    build_deterministic_fixtures,
    export_human_audit_package,
    generate_case_audit_fixtures,
    prompt_hashes,
    render_r003_report,
    run_paraphrase_dedup_check,
    run_phrasing_invariance_check,
    run_r003_audit,
    run_simulator_scope_and_extractor_check,
    sample_audit_30_cases,
    summarize_sampling,
    verify_quote_in_text,
)

__all__ = [
    "AUDIT_AUTHORITY_STATUS",
    "GATE_M0_TARGETS",
    "HUMAN_EXPERT_CONFIRMED",
    "R003_PIPELINE_VERSION",
    "aggregate_r003_metrics",
    "audit_single_case",
    "build_deterministic_fixtures",
    "export_human_audit_package",
    "generate_case_audit_fixtures",
    "prompt_hashes",
    "render_r003_report",
    "run_paraphrase_dedup_check",
    "run_phrasing_invariance_check",
    "run_r003_audit",
    "run_simulator_scope_and_extractor_check",
    "sample_audit_30_cases",
    "summarize_sampling",
    "verify_quote_in_text",
]
