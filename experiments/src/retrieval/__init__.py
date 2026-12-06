"""Frozen K_norm sparse/dense indexing and hybrid legal retrieval package (FMOC-AWR R001)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, Dict, Tuple

if TYPE_CHECKING:
    from .hybrid_retriever import (
        VALID_FUSION_METHODS,
        VALID_RETRIEVAL_MODES,
        HybridRetriever,
        RetrievalLogger,
        format_case_fixed_query,
        format_evidence_bundle,
    )
    from .k_norm_index import (
        BM25_INDEX_FILENAME,
        BM25_INDEX_SCHEMA_VERSION,
        DEFAULT_CORPUS_RELPATH,
        DEFAULT_FUSION_DEFAULTS,
        DEFAULT_OUTPUT_RELPATH,
        DENSE_EMBEDDINGS_FILENAME,
        DENSE_FAISS_FILENAME,
        INDEX_MANIFEST_FILENAME,
        INDEX_MANIFEST_SCHEMA_VERSION,
        PROVISIONS_ORDER_FILENAME,
        BM25Index,
        BgeM3Encoder,
        DenseEncoder,
        build_bm25_index,
        build_dense_index,
        compute_canonical_sha256,
        compute_file_sha256,
        detect_device_and_dtype,
        load_provisions,
        verify_index_manifest,
    )
    from .tokenizer import (
        INDEX_TEXT_TEMPLATE,
        TOKENIZER_SCHEMA_VERSION,
        VALID_TOKENIZER_BACKENDS,
        LegalTokenizer,
        build_index_text,
    )

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # tokenizer
    "INDEX_TEXT_TEMPLATE": (".tokenizer", "INDEX_TEXT_TEMPLATE"),
    "TOKENIZER_SCHEMA_VERSION": (".tokenizer", "TOKENIZER_SCHEMA_VERSION"),
    "VALID_TOKENIZER_BACKENDS": (".tokenizer", "VALID_TOKENIZER_BACKENDS"),
    "LegalTokenizer": (".tokenizer", "LegalTokenizer"),
    "build_index_text": (".tokenizer", "build_index_text"),
    # k_norm_index
    "BM25Index": (".k_norm_index", "BM25Index"),
    "BM25_INDEX_FILENAME": (".k_norm_index", "BM25_INDEX_FILENAME"),
    "BM25_INDEX_SCHEMA_VERSION": (".k_norm_index", "BM25_INDEX_SCHEMA_VERSION"),
    "BgeM3Encoder": (".k_norm_index", "BgeM3Encoder"),
    "DEFAULT_CORPUS_RELPATH": (".k_norm_index", "DEFAULT_CORPUS_RELPATH"),
    "DEFAULT_FUSION_DEFAULTS": (".k_norm_index", "DEFAULT_FUSION_DEFAULTS"),
    "DEFAULT_OUTPUT_RELPATH": (".k_norm_index", "DEFAULT_OUTPUT_RELPATH"),
    "DENSE_EMBEDDINGS_FILENAME": (".k_norm_index", "DENSE_EMBEDDINGS_FILENAME"),
    "DENSE_FAISS_FILENAME": (".k_norm_index", "DENSE_FAISS_FILENAME"),
    "DenseEncoder": (".k_norm_index", "DenseEncoder"),
    "INDEX_MANIFEST_FILENAME": (".k_norm_index", "INDEX_MANIFEST_FILENAME"),
    "INDEX_MANIFEST_SCHEMA_VERSION": (".k_norm_index", "INDEX_MANIFEST_SCHEMA_VERSION"),
    "PROVISIONS_ORDER_FILENAME": (".k_norm_index", "PROVISIONS_ORDER_FILENAME"),
    "build_bm25_index": (".k_norm_index", "build_bm25_index"),
    "build_dense_index": (".k_norm_index", "build_dense_index"),
    "compute_canonical_sha256": (".k_norm_index", "compute_canonical_sha256"),
    "compute_file_sha256": (".k_norm_index", "compute_file_sha256"),
    "detect_device_and_dtype": (".k_norm_index", "detect_device_and_dtype"),
    "load_provisions": (".k_norm_index", "load_provisions"),
    "verify_index_manifest": (".k_norm_index", "verify_index_manifest"),
    # hybrid_retriever
    "HybridRetriever": (".hybrid_retriever", "HybridRetriever"),
    "RetrievalLogger": (".hybrid_retriever", "RetrievalLogger"),
    "VALID_FUSION_METHODS": (".hybrid_retriever", "VALID_FUSION_METHODS"),
    "VALID_RETRIEVAL_MODES": (".hybrid_retriever", "VALID_RETRIEVAL_MODES"),
    "format_case_fixed_query": (".hybrid_retriever", "format_case_fixed_query"),
    "format_evidence_bundle": (".hybrid_retriever", "format_evidence_bundle"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
