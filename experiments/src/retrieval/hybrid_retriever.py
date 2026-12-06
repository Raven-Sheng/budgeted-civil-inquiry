"""Hybrid BM25 + dense (BAAI/bge-m3) legal provision retriever for FMOC-AWR.

Provides:
- ``RetrievalLogger``: structured per-call audit log (in-memory + optional JSONL)
  with cache hit-rate and per-mode summary statistics.
- ``HybridRetriever``: unified BM25 / Dense / Hybrid (RRF or min-max weighted)
  retriever over a verified frozen ``K_norm`` index, featuring:
  * strict manifest SHA-256 verification on load;
  * FAISS ``IndexFlatIP`` search with transparent exact NumPy dot-product fallback;
  * exact-input SHA-256 cache (zero fuzzy merging) with optional persistent storage;
  * domain entrypoints ``retrieve_in_trial(s_t, top_k=3)`` and
    ``retrieve_case_fixed_packet(c_0, m_obs, top_k=5)`` for $E_{\\text{fixed}}$.
"""

from __future__ import annotations

import copy
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .k_norm_index import (
    BM25_INDEX_FILENAME,
    DENSE_EMBEDDINGS_FILENAME,
    DENSE_FAISS_FILENAME,
    INDEX_MANIFEST_FILENAME,
    PROVISIONS_ORDER_FILENAME,
    BM25Index,
    BgeM3Encoder,
    DenseEncoder,
    _call_encoder,
    _write_canonical_json,
    compute_canonical_sha256,
    load_provisions,
    verify_index_manifest,
)
from .tokenizer import LegalTokenizer

VALID_RETRIEVAL_MODES = ("bm25", "dense", "hybrid")
VALID_FUSION_METHODS = ("rrf", "weighted")

# Canonical display priority for observable pre-trial metadata keys in E_fixed queries.
_PRETRIAL_KEY_PRIORITY = (
    "cause_raw",
    "cause",
    "cause_key",
    "case_type",
    "court_level",
    "plaintiff_claims_summary",
    "plaintiff_claims_list",
    "plaintiff_claims",
    "claims",
    "claim_amount",
    "evidence_list",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def format_evidence_bundle(provisions: Sequence[Mapping[str, Any]]) -> str:
    """Format retrieved provisions into a compact, deterministic Chinese legal evidence block."""
    if not provisions:
        return ""
    lines: List[str] = []
    for idx, prov in enumerate(provisions, start=1):
        law_title = str(prov.get("law_title") or "").strip()
        article_label = str(prov.get("article_label") or "").strip()
        chapter_path = str(prov.get("chapter_path") or "").strip()
        pid = str(prov.get("provision_id") or "").strip()
        score = float(prov.get("score") or 0.0)
        text = str(prov.get("text") or "").strip()

        meta_parts = [part for part in (chapter_path, f"id={pid}", f"score={score:.4f}") if part]
        meta_str = " | ".join(meta_parts)
        lines.append(f"[{idx}] 《{law_title}》{article_label}（{meta_str}）：{text}")
    return "\n".join(lines)


def _stringify_obs_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, (list, tuple)):
        parts = [_stringify_obs_value(v) for v in value]
        return "；".join(p for p in parts if p)
    if isinstance(value, Mapping):
        sub_parts = []
        for k in sorted(value.keys(), key=lambda x: str(x)):
            val_str = _stringify_obs_value(value[k])
            if val_str:
                sub_parts.append(f"{k}={val_str}")
        return "，".join(sub_parts)
    return str(value).strip()


def format_case_fixed_query(
    c_0: str,
    m_obs: Optional[Mapping[str, Any] | str] = None,
) -> str:
    """Deterministically build the pre-trial $E_{\\text{fixed}}(c_0, m_{\\text{obs}})$ query.

    Uses strictly observable pre-trial inputs ``(c_0, m_obs)`` without any post-trial
    or hidden fact fields.
    """
    sections: List[str] = []

    if m_obs is not None:
        if isinstance(m_obs, str):
            obs_clean = m_obs.strip()
            if obs_clean:
                sections.append(obs_clean)
        elif isinstance(m_obs, Mapping):
            priority_set = set(_PRETRIAL_KEY_PRIORITY)
            ordered_keys: List[Any] = [k for k in _PRETRIAL_KEY_PRIORITY if k in m_obs]
            remaining_keys = sorted(
                (k for k in m_obs.keys() if k not in priority_set),
                key=lambda x: str(x),
            )
            ordered_keys.extend(remaining_keys)
            for key in ordered_keys:
                val_str = _stringify_obs_value(m_obs[key])
                if val_str:
                    sections.append(f"{key}：{val_str}")
        else:
            other_str = _stringify_obs_value(m_obs)
            if other_str:
                sections.append(other_str)

    c0_clean = str(c_0 or "").strip()
    if c0_clean:
        sections.append(c0_clean)

    return "\n".join(sections)


def _minmax_normalize(score_map: Mapping[int, float]) -> Dict[int, float]:
    """Normalize candidate scores to [0, 1]; when max == min, emit 1.0 if > 0 else 0.0."""
    if not score_map:
        return {}
    vals = list(score_map.values())
    s_min = min(vals)
    s_max = max(vals)
    if s_max > s_min:
        span = s_max - s_min
        return {doc_idx: (val - s_min) / span for doc_idx, val in score_map.items()}
    const_val = 1.0 if s_max > 0.0 else 0.0
    return {doc_idx: const_val for doc_idx in score_map.keys()}


class RetrievalLogger:
    """Structured call logger for retrieval audits and cache hit-rate reporting."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, Any]] = []

    def log(
        self,
        *,
        query_hash: str,
        mode: str,
        fusion_method: str,
        top_k: int,
        cache_hit: bool,
        latency_ms: float,
        result_provision_ids: Sequence[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "timestamp_utc": _utc_now_iso(),
            "query_hash": str(query_hash),
            "mode": str(mode),
            "fusion_method": str(fusion_method),
            "top_k": int(top_k),
            "cache_hit": bool(cache_hit),
            "latency_ms": round(float(latency_ms), 3),
            "result_provision_ids": [str(pid) for pid in result_provision_ids],
            "metadata": dict(metadata) if metadata is not None else None,
        }
        self.records.append(record)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    def summary(self) -> Dict[str, Any]:
        total = len(self.records)
        hits = sum(1 for r in self.records if r["cache_hit"])
        misses = total - hits
        hit_rate = (hits / total) if total > 0 else 0.0
        avg_latency = (sum(float(r["latency_ms"]) for r in self.records) / total) if total > 0 else 0.0

        by_mode: Dict[str, Dict[str, Any]] = {}
        for r in self.records:
            m = str(r["mode"])
            bucket = by_mode.setdefault(
                m,
                {"total": 0, "cache_hits": 0, "cache_misses": 0, "cache_hit_rate": 0.0},
            )
            bucket["total"] += 1
            if r["cache_hit"]:
                bucket["cache_hits"] += 1
            else:
                bucket["cache_misses"] += 1

        for bucket in by_mode.values():
            t = bucket["total"]
            bucket["cache_hit_rate"] = round(bucket["cache_hits"] / t, 6) if t > 0 else 0.0

        return {
            "total_queries": total,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": round(hit_rate, 6),
            "avg_latency_ms": round(avg_latency, 3),
            "by_mode": by_mode,
        }


class HybridRetriever:
    """Frozen K_norm retriever supporting BM25, dense (bge-m3), and hybrid RRF/weighted fusion."""

    def __init__(
        self,
        index_dir: str | Path,
        corpus_path: str | Path | None = None,
        query_encoder: Optional[DenseEncoder] = None,
        fusion_method: str = "rrf",
        rrf_k: int = 60,
        alpha_sparse: float = 0.5,
        alpha_dense: float = 0.5,
        candidate_pool_k: int = 50,
        cache_path: str | Path | None = None,
        log_path: str | Path | None = None,
        verify_manifest: bool = True,
        use_faiss: bool = True,
    ) -> None:
        if fusion_method not in VALID_FUSION_METHODS:
            raise ValueError(
                f"Unsupported fusion_method {fusion_method!r}; expected one of {VALID_FUSION_METHODS}."
            )
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k}")
        if candidate_pool_k <= 0:
            raise ValueError(f"candidate_pool_k must be positive, got {candidate_pool_k}")

        self.index_dir: Path = Path(index_dir)
        manifest_path = self.index_dir / INDEX_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Index manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        self.corpus_path: Path = self._resolve_corpus_path(corpus_path)

        if verify_manifest:
            verify_index_manifest(self.index_dir, corpus_path=self.corpus_path)

        self.provisions: List[Dict[str, Any]] = load_provisions(self.corpus_path)
        self._verify_provisions_order()

        self.fusion_method: str = str(fusion_method)
        self.rrf_k: int = int(rrf_k)
        self.alpha_sparse: float = float(alpha_sparse)
        self.alpha_dense: float = float(alpha_dense)
        self.candidate_pool_k: int = int(candidate_pool_k)
        self.query_encoder: Optional[DenseEncoder] = query_encoder
        self._use_faiss: bool = bool(use_faiss)

        # Load BM25 index & matching tokenizer if present.
        self.bm25_index: Optional[BM25Index] = None
        self.tokenizer: Optional[LegalTokenizer] = None
        bm25_path = self.index_dir / BM25_INDEX_FILENAME
        if (self.manifest.get("bm25") or {}).get("status") == "built" and bm25_path.is_file():
            self.bm25_index = BM25Index.load(bm25_path)
            tok_meta = self.manifest.get("tokenizer") or self.bm25_index.tokenizer_metadata
            self.tokenizer = LegalTokenizer.from_metadata(tok_meta)

        # Load dense embeddings & optional FAISS index if built.
        self._dense_embeddings: Optional[np.ndarray] = None
        self._faiss_index: Any = None
        dense_path = self.index_dir / DENSE_EMBEDDINGS_FILENAME
        if (self.manifest.get("dense") or {}).get("status") == "built" and dense_path.is_file():
            emb = np.load(dense_path).astype(np.float32, copy=False)
            if emb.ndim != 2 or emb.shape[0] != len(self.provisions):
                raise ValueError(
                    f"dense_embeddings.npy shape {emb.shape} does not match "
                    f"{len(self.provisions)} provisions."
                )
            self._dense_embeddings = np.ascontiguousarray(emb, dtype=np.float32)

            faiss_path = self.index_dir / DENSE_FAISS_FILENAME
            if self._use_faiss and faiss_path.is_file():
                try:
                    import faiss  # type: ignore[import-not-found]

                    self._faiss_index = faiss.read_index(str(faiss_path))
                except ImportError:
                    self._faiss_index = None

        # Exact-input hash cache & structured logger.
        self.cache_path: Optional[Path] = Path(cache_path) if cache_path is not None else None
        self._cache: Dict[str, List[Dict[str, Any]]] = {}
        self._load_cache_if_exists()

        self.logger = RetrievalLogger(log_path=log_path)
        self._total_queries: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def _resolve_corpus_path(self, corpus_path: str | Path | None) -> Path:
        if corpus_path is not None:
            p = Path(corpus_path)
            if not p.is_file():
                raise FileNotFoundError(f"Provided corpus_path not found: {p}")
            return p

        manifest_corpus = str(self.manifest.get("corpus_path") or "").strip()
        candidates: List[Path] = []
        if manifest_corpus:
            raw = Path(manifest_corpus)
            candidates.append(raw)
            candidates.append(self.index_dir / raw)
            # Repository root relative to experiments/src/retrieval/hybrid_retriever.py
            repo_root = Path(__file__).resolve().parents[3]
            candidates.append(repo_root / raw)
            # Also try sibling/parent data paths in case index moved to Google Drive
            candidates.append(self.index_dir.parent / raw.name)

        for cand in candidates:
            if cand.is_file():
                return cand

        raise FileNotFoundError(
            f"Could not locate corpus file from manifest corpus_path={manifest_corpus!r}. "
            f"Pass corpus_path explicitly to HybridRetriever."
        )

    def _verify_provisions_order(self) -> None:
        order_path = self.index_dir / PROVISIONS_ORDER_FILENAME
        if not order_path.is_file():
            return
        with order_path.open("r", encoding="utf-8") as f:
            expected_ids = json.load(f)
        actual_ids = [str(p["provision_id"]) for p in self.provisions]
        if actual_ids != expected_ids:
            raise ValueError(
                f"Provision order in {self.corpus_path} does not match {order_path}."
            )

    @property
    def has_bm25_index(self) -> bool:
        return self.bm25_index is not None and self.tokenizer is not None

    @property
    def has_dense_index(self) -> bool:
        return self._dense_embeddings is not None

    @property
    def dense_search_backend(self) -> str:
        if not self.has_dense_index:
            return "none"
        return "faiss" if self._faiss_index is not None else "numpy"

    @property
    def index_fingerprint(self) -> str:
        return str(self.manifest["index_fingerprint"])

    def _load_cache_if_exists(self) -> None:
        if self.cache_path is None or not self.cache_path.is_file():
            return
        if self.cache_path.suffix.lower() == ".jsonl":
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    item = json.loads(stripped)
                    qhash = item.get("query_hash")
                    results = item.get("results")
                    if isinstance(qhash, str) and isinstance(results, list):
                        self._cache[qhash] = results
        else:
            with self.cache_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                entries = data.get("entries") if "entries" in data and isinstance(data["entries"], dict) else data
                for qhash, results in entries.items():
                    if isinstance(qhash, str) and isinstance(results, list):
                        self._cache[qhash] = results

    def _persist_cache_entry(self, query_hash: str, results: List[Dict[str, Any]]) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if self.cache_path.suffix.lower() == ".jsonl":
            with self.cache_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(
                    json.dumps(
                        {"query_hash": query_hash, "results": results},
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        else:
            self.save_cache()

    def save_cache(self) -> None:
        """Persist the exact-input query cache to ``cache_path`` if configured."""
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if self.cache_path.suffix.lower() == ".jsonl":
            tmp_path = self.cache_path.with_name(f".{self.cache_path.name}.tmp.{os.getpid()}")
            with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
                for qhash in sorted(self._cache.keys()):
                    f.write(
                        json.dumps(
                            {"query_hash": qhash, "results": self._cache[qhash]},
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            os.replace(tmp_path, self.cache_path)
        else:
            _write_canonical_json(self.cache_path, self._cache, indent=None)

    def compute_query_hash(
        self,
        query: str,
        top_k: int,
        mode: str,
        fusion_method: str | None = None,
    ) -> str:
        """Compute exact-input SHA-256 hash over retrieval config and raw query string.

        Performs ZERO fuzzy normalization or query merging.
        """
        effective_fusion = self.fusion_method if fusion_method is None else str(fusion_method)
        payload = {
            "index_fingerprint": self.index_fingerprint,
            "mode": str(mode),
            "fusion_method": effective_fusion,
            "rrf_k": self.rrf_k,
            "alpha_sparse": self.alpha_sparse,
            "alpha_dense": self.alpha_dense,
            "candidate_pool_k": self.candidate_pool_k,
            "top_k": int(top_k),
            "query": str(query),
        }
        return compute_canonical_sha256(payload)

    def _ensure_query_encoder(self) -> DenseEncoder:
        if self.query_encoder is None:
            dense_meta = self.manifest.get("dense") or {}
            self.query_encoder = BgeM3Encoder(
                model_name=str(dense_meta.get("model_name") or "BAAI/bge-m3"),
                max_length=int(dense_meta.get("max_length") or 512),
                normalize_embeddings=bool(dense_meta.get("normalize_embeddings", True)),
                model_revision=dense_meta.get("model_revision"),
            )
        return self.query_encoder

    def _search_bm25(self, query: str, pool_k: int) -> List[Tuple[int, float]]:
        if not self.has_bm25_index:
            raise RuntimeError(
                f"BM25 index is not built in {self.index_dir}. "
                "Run build_bm25_index() first."
            )
        assert self.bm25_index is not None and self.tokenizer is not None
        tokens = self.tokenizer.tokenize(query)
        raw_hits = self.bm25_index.search(tokens, top_k=pool_k)
        # Re-break any ties deterministically by (-score, provision_id).
        ranked = sorted(
            raw_hits,
            key=lambda item: (-item[1], str(self.provisions[item[0]]["provision_id"])),
        )
        return ranked[:pool_k]

    def _search_dense_numpy(self, q_vec: np.ndarray, pool_k: int) -> List[Tuple[int, float]]:
        assert self._dense_embeddings is not None
        scores = np.matmul(self._dense_embeddings, q_vec)
        k = min(int(pool_k), len(self.provisions))
        ranked = sorted(
            ((idx, float(scores[idx])) for idx in range(len(self.provisions))),
            key=lambda item: (-item[1], str(self.provisions[item[0]]["provision_id"])),
        )
        return ranked[:k]

    def _search_dense_faiss(self, q_vec: np.ndarray, pool_k: int) -> List[Tuple[int, float]]:
        assert self._faiss_index is not None
        k = min(int(pool_k), len(self.provisions))
        q_mat = np.ascontiguousarray(q_vec[None, :], dtype=np.float32)
        raw_scores, raw_indices = self._faiss_index.search(q_mat, k)
        pairs: List[Tuple[int, float]] = []
        for idx_val, score_val in zip(raw_indices[0], raw_scores[0]):
            doc_idx = int(idx_val)
            if 0 <= doc_idx < len(self.provisions):
                pairs.append((doc_idx, float(score_val)))
        ranked = sorted(
            pairs,
            key=lambda item: (-item[1], str(self.provisions[item[0]]["provision_id"])),
        )
        return ranked[:k]

    def _search_dense(self, query: str, pool_k: int) -> List[Tuple[int, float]]:
        if not self.has_dense_index:
            raise RuntimeError(
                f"Dense index is not built in {self.index_dir} "
                f"(dense_embeddings.npy missing or manifest dense.status != 'built'). "
                f"Build the BAAI/bge-m3 dense index on Colab T4/L4 GPU via "
                f"experiments/notebooks/01_build_k_norm_index.ipynb (or build_dense_index), "
                f"or query with mode='bm25'."
            )
        encoder = self._ensure_query_encoder()
        dense_meta = self.manifest.get("dense") or {}
        normalize = bool(dense_meta.get("normalize_embeddings", True))
        q_mat = _call_encoder(encoder, [query], batch_size=1, normalize_embeddings=normalize)
        q_vec = q_mat[0]
        assert self._dense_embeddings is not None
        if q_vec.shape[0] != self._dense_embeddings.shape[1]:
            raise ValueError(
                f"Query embedding dim {q_vec.shape[0]} does not match dense index dim "
                f"{self._dense_embeddings.shape[1]}."
            )
        if self._faiss_index is not None:
            return self._search_dense_faiss(q_vec, pool_k)
        return self._search_dense_numpy(q_vec, pool_k)

    def _format_result_item(
        self,
        doc_idx: int,
        score: float,
        rank: int,
        mode: str,
        bm25_score_map: Mapping[int, float],
        bm25_rank_map: Mapping[int, int],
        dense_score_map: Mapping[int, float],
        dense_rank_map: Mapping[int, int],
    ) -> Dict[str, Any]:
        prov = self.provisions[doc_idx]
        return {
            "provision_id": str(prov["provision_id"]),
            "law_title": str(prov.get("law_title") or ""),
            "article_label": str(prov.get("article_label") or ""),
            "text": str(prov.get("text") or ""),
            "score": float(score),
            "chapter_path": str(prov.get("chapter_path") or ""),
            "doc_type": str(prov.get("doc_type") or ""),
            "article_num": prov.get("article_num"),
            "rank": int(rank),
            "mode": str(mode),
            "bm25_score": float(bm25_score_map[doc_idx]) if doc_idx in bm25_score_map else None,
            "bm25_rank": int(bm25_rank_map[doc_idx]) if doc_idx in bm25_rank_map else None,
            "dense_score": float(dense_score_map[doc_idx]) if doc_idx in dense_score_map else None,
            "dense_rank": int(dense_rank_map[doc_idx]) if doc_idx in dense_rank_map else None,
        }

    def _retrieve_with_meta(
        self,
        query: str,
        *,
        top_k: int = 3,
        mode: str = "hybrid",
        fusion_method: str | None = None,
        use_cache: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], str, str, bool]:
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected one of {VALID_RETRIEVAL_MODES}."
            )
        effective_fusion = self.fusion_method if fusion_method is None else str(fusion_method)
        if effective_fusion not in VALID_FUSION_METHODS:
            raise ValueError(
                f"Unsupported fusion_method {effective_fusion!r}; "
                f"expected one of {VALID_FUSION_METHODS}."
            )
        if mode in ("dense", "hybrid") and not self.has_dense_index:
            raise RuntimeError(
                f"Cannot run mode={mode!r}: dense index is not built in {self.index_dir}. "
                f"Run experiments/notebooks/01_build_k_norm_index.ipynb on Colab T4/L4 GPU "
                f"to build BAAI/bge-m3 dense_embeddings.npy first, or use mode='bm25'."
            )
        if mode in ("bm25", "hybrid") and not self.has_bm25_index:
            raise RuntimeError(
                f"Cannot run mode={mode!r}: BM25 index is not built in {self.index_dir}."
            )

        t0 = time.perf_counter()
        query_hash = self.compute_query_hash(
            query=query,
            top_k=top_k,
            mode=mode,
            fusion_method=effective_fusion,
        )

        cache_hit = False
        if use_cache and query_hash in self._cache:
            cache_hit = True
            results = copy.deepcopy(self._cache[query_hash])
        else:
            results = self._execute_retrieval(
                query=query,
                top_k=int(top_k),
                mode=mode,
                effective_fusion=effective_fusion,
            )
            if use_cache:
                self._cache[query_hash] = copy.deepcopy(results)
                self._persist_cache_entry(query_hash, results)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._total_queries += 1
        if cache_hit:
            self._cache_hits += 1
        else:
            self._cache_misses += 1

        self.logger.log(
            query_hash=query_hash,
            mode=mode,
            fusion_method=effective_fusion,
            top_k=int(top_k),
            cache_hit=cache_hit,
            latency_ms=latency_ms,
            result_provision_ids=[item["provision_id"] for item in results],
            metadata=metadata,
        )
        return results, query_hash, effective_fusion, cache_hit

    def _execute_retrieval(
        self,
        *,
        query: str,
        top_k: int,
        mode: str,
        effective_fusion: str,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []

        pool_k = max(self.candidate_pool_k, top_k)
        bm25_score_map: Dict[int, float] = {}
        bm25_rank_map: Dict[int, int] = {}
        dense_score_map: Dict[int, float] = {}
        dense_rank_map: Dict[int, int] = {}

        if mode in ("bm25", "hybrid"):
            bm25_hits = self._search_bm25(query, pool_k=pool_k)
            for rank_i, (doc_idx, sc) in enumerate(bm25_hits, start=1):
                bm25_score_map[doc_idx] = sc
                bm25_rank_map[doc_idx] = rank_i

        if mode in ("dense", "hybrid"):
            dense_hits = self._search_dense(query, pool_k=pool_k)
            for rank_i, (doc_idx, sc) in enumerate(dense_hits, start=1):
                dense_score_map[doc_idx] = sc
                dense_rank_map[doc_idx] = rank_i

        if mode == "bm25":
            final_pairs = sorted(
                bm25_score_map.items(),
                key=lambda item: (-item[1], str(self.provisions[item[0]]["provision_id"])),
            )[:top_k]
        elif mode == "dense":
            final_pairs = sorted(
                dense_score_map.items(),
                key=lambda item: (-item[1], str(self.provisions[item[0]]["provision_id"])),
            )[:top_k]
        else:
            candidate_ids = set(bm25_score_map.keys()) | set(dense_score_map.keys())
            fused_scores: Dict[int, float] = {}
            if effective_fusion == "rrf":
                for doc_idx in candidate_ids:
                    score = 0.0
                    if doc_idx in bm25_rank_map:
                        score += 1.0 / (self.rrf_k + bm25_rank_map[doc_idx])
                    if doc_idx in dense_rank_map:
                        score += 1.0 / (self.rrf_k + dense_rank_map[doc_idx])
                    fused_scores[doc_idx] = score
            else:  # weighted
                s_norm = _minmax_normalize(bm25_score_map)
                d_norm = _minmax_normalize(dense_score_map)
                for doc_idx in candidate_ids:
                    fused_scores[doc_idx] = (
                        self.alpha_sparse * s_norm.get(doc_idx, 0.0)
                        + self.alpha_dense * d_norm.get(doc_idx, 0.0)
                    )

            final_pairs = sorted(
                fused_scores.items(),
                key=lambda item: (-item[1], str(self.provisions[item[0]]["provision_id"])),
            )[:top_k]

        return [
            self._format_result_item(
                doc_idx=doc_idx,
                score=score,
                rank=rank_i,
                mode=mode,
                bm25_score_map=bm25_score_map,
                bm25_rank_map=bm25_rank_map,
                dense_score_map=dense_score_map,
                dense_rank_map=dense_rank_map,
            )
            for rank_i, (doc_idx, score) in enumerate(final_pairs, start=1)
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
        fusion_method: str | None = None,
        use_cache: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k legal provisions for ``query`` in ``bm25``/``dense``/``hybrid`` mode."""
        results, _qhash, _eff_fusion, _hit = self._retrieve_with_meta(
            query=query,
            top_k=top_k,
            mode=mode,
            fusion_method=fusion_method,
            use_cache=use_cache,
            metadata=metadata,
        )
        return results

    def retrieve_in_trial(
        self,
        s_t: str,
        top_k: int = 3,
        mode: str = "hybrid",
        fusion_method: str | None = None,
        use_cache: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """In-trial legal retrieval at trial state ``s_t`` (default top-3)."""
        merged_meta = dict(metadata) if metadata is not None else {}
        merged_meta.setdefault("retrieval_stage", "in_trial")
        provisions, query_hash, effective_fusion, cache_hit = self._retrieve_with_meta(
            query=str(s_t),
            top_k=top_k,
            mode=mode,
            fusion_method=fusion_method,
            use_cache=use_cache,
            metadata=merged_meta,
        )
        return {
            "query": str(s_t),
            "query_hash": query_hash,
            "mode": mode,
            "fusion_method": effective_fusion,
            "top_k": int(top_k),
            "cache_hit": cache_hit,
            "provisions": provisions,
            "formatted_evidence": format_evidence_bundle(provisions),
        }

    @staticmethod
    def format_case_fixed_query(
        c_0: str,
        m_obs: Optional[Mapping[str, Any] | str] = None,
    ) -> str:
        """Build deterministic query for pre-trial $E_{\\text{fixed}}(c_0, m_{\\text{obs}})$."""
        return format_case_fixed_query(c_0, m_obs)

    def retrieve_case_fixed_packet(
        self,
        c_0: str,
        m_obs: Optional[Mapping[str, Any] | str] = None,
        top_k: int = 5,
        mode: str = "hybrid",
        fusion_method: str | None = None,
        use_cache: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build fixed pre-trial statutory evidence packet $E_{\\text{fixed}}(c_0, m_{\\text{obs}})$.

        Uses strictly observable pre-trial inputs ``(c_0, m_obs)`` (default top-5).
        """
        query = self.format_case_fixed_query(c_0, m_obs)
        merged_meta = dict(metadata) if metadata is not None else {}
        merged_meta.setdefault("retrieval_stage", "case_fixed_packet")
        provisions, query_hash, effective_fusion, cache_hit = self._retrieve_with_meta(
            query=query,
            top_k=top_k,
            mode=mode,
            fusion_method=fusion_method,
            use_cache=use_cache,
            metadata=merged_meta,
        )
        return {
            "query": query,
            "query_hash": query_hash,
            "mode": mode,
            "fusion_method": effective_fusion,
            "top_k": int(top_k),
            "cache_hit": cache_hit,
            "provisions": provisions,
            "formatted_evidence": format_evidence_bundle(provisions),
        }

    def get_cache_stats(self) -> Dict[str, Any]:
        """Return exact-hash cache hit/miss metrics and cache capacity."""
        hit_rate = (self._cache_hits / self._total_queries) if self._total_queries > 0 else 0.0
        return {
            "total_queries": self._total_queries,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_hit_rate": round(hit_rate, 6),
            "cache_entries": len(self._cache),
            "cache_path": str(self.cache_path) if self.cache_path is not None else None,
            "index_fingerprint": self.index_fingerprint,
        }

    def export_logs_summary(self) -> Dict[str, Any]:
        """Return aggregated retrieval logger summary."""
        return self.logger.summary()
