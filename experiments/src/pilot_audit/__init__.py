"""FMOC-AWR M0 50-case pilot judgment audit, dual-model review, and freeze pipeline.

Strict governance invariants:
1. Original raw/processed candidate files are read-only and never modified.
2. Existing commercial API config (`experiments/configs/commercial_api.json`) and keys
   (`experiments/.secrets/*`) are never modified.
3. AI audit outputs are NEVER marked as confirmed by human legal experts
   (`human_expert_confirmed` is strictly `False`, `human_legal_review_required` is `True`).
"""

from __future__ import annotations

PIPELINE_VERSION = "1.0.0"
AUDIT_AUTHORITY_STATUS = "ai_dual_model_audited_pending_human_legal_expert_signoff"
