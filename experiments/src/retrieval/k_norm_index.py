"""Frozen K_norm sparse (Okapi BM25) and dense (BAAI/bge-m3) index builder.

Design invariants:
- Pure Python/NumPy Okapi BM25 serialized to canonical UTF-8 JSON with ``sort_keys=True``
  and ``newline="\\n"`` so rebuilding yields 100% byte-identical SHA-256 across Windows
  and Linux (zero pickle nondeterminism).
- Dense encoding supports Colab T4 (fp16) / L4 (bf16/fp16) / CPU (fp32) with resumable
  chunked checkpoints under ``<output_dir>/dense_checkpoints/``, persistent L2-normalized
  ``float32`` embeddings (``dense_embeddings.npy``), and optional FAISS ``IndexFlatIP``
  (with exact NumPy dot-product search fallback when FAISS is unavailable).
- ``index_manifest.json`` records ``corpus_sha256``, tokenizer/model metadata, fusion
  defaults, per-file SHA-256 hashes, and a timestamp-independent ``index_fingerprint``.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from .tokenizer import INDEX_TEXT_TEMPLATE, LegalTokenizer, build_index_text

INDEX_MANIFEST_SCHEMA_VERSION = "1.0.0"
BM25_INDEX_SCHEMA_VERSION = "1.0.0"

DEFAULT_CORPUS_RELPATH = "experiments/data/processed/k_norm_provisions.jsonl"
DEFAULT_OUTPUT_RELPATH = "experiments/outputs/r001_k_norm_index/index"

DEFAULT_FUSION_DEFAULTS: Dict[str, Any] = {
    "method": "rrf",
    "rrf_k": 60,
    "alpha_sparse": 0.5,
    "alpha_dense": 0.5,
    "candidate_pool_k": 50,
}

PROVISIONS_ORDER_FILENAME = "provisions_order.json"
BM25_INDEX_FILENAME = "bm25_index.json"
DENSE_EMBEDDINGS_FILENAME = "dense_embeddings.npy"
DENSE_FAISS_FILENAME = "dense_faiss.index"
INDEX_MANIFEST_FILENAME = "index_manifest.json"
DENSE_CHECKPOINTS_DIRNAME = "dense_checkpoints"
CHECKPOINT_STATE_FILENAME = "checkpoint_state.json"

_MANAGED_ARTIFACT_FILENAMES = (
    PROVISIONS_ORDER_FILENAME,
    BM25_INDEX_FILENAME,
    DENSE_EMBEDDINGS_FILENAME,
    DENSE_FAISS_FILENAME,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 over canonical UTF-8 JSON representation of an object."""
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_canonical_json(
    path: str | Path,
    data: Any,
    *,
    indent: Optional[int] = None,
) -> Path:
    """Write deterministic UTF-8 JSON with Unix LF newlines and atomic rename."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    separators = (",", ": ") if indent is not None else (",", ":")
    text = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        indent=indent,
        separators=separators,
    )
    if indent is not None:
        text += "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp_path, target)
    return target


def _normalize_corpus_path_str(corpus_path: Path) -> str:
    """Store a stable POSIX relative path when inside cwd, else resolved POSIX path."""
    resolved = corpus_path.resolve()
    try:
        rel = resolved.relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except ValueError:
        return resolved.as_posix()


def load_provisions(corpus_path: str | Path) -> List[Dict[str, Any]]:
    """Load provisions from ``k_norm_provisions.jsonl`` preserving exact line order."""
    path = Path(corpus_path)
    if not path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    provisions: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            pid = record.get("provision_id")
            if not pid or not isinstance(pid, str):
                raise ValueError(f"Missing string 'provision_id' at {path}:{line_no}")
            if pid in seen_ids:
                raise ValueError(f"Duplicate provision_id {pid!r} at {path}:{line_no}")
            seen_ids.add(pid)
            provisions.append(record)

    if not provisions:
        raise ValueError(f"Corpus file contains 0 provisions: {path}")
    return provisions


class BM25Index:
    """Self-contained deterministic Okapi BM25 inverted index.

    Uses non-negative Lucene/Okapi IDF:
        ``idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))``
    and standard TF length normalization:
        ``tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))``.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError(f"k1 must be non-negative, got {k1}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"b must be in [0, 1], got {b}")
        self.k1: float = float(k1)
        self.b: float = float(b)
        self.doc_ids: List[str] = []
        self.doc_lengths: List[int] = []
        self.num_docs: int = 0
        self.total_tokens: int = 0
        self.avgdl: float = 0.0
        self.postings: Dict[str, List[List[int]]] = {}
        self.idf: Dict[str, float] = {}
        self.tokenizer_metadata: Dict[str, Any] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.postings)

    def _compute_idf_table(self) -> None:
        n = self.num_docs
        self.idf = {
            term: math.log(1.0 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def build(
        self,
        provisions: Sequence[Mapping[str, Any]],
        tokenizer: LegalTokenizer,
    ) -> "BM25Index":
        """Build inverted index deterministically over ``build_index_text(p)``."""
        doc_ids: List[str] = []
        doc_lengths: List[int] = []
        raw_postings: Dict[str, List[List[int]]] = {}
        total_tokens = 0

        for doc_idx, prov in enumerate(provisions):
            doc_ids.append(str(prov["provision_id"]))
            tokens = tokenizer.tokenize(build_index_text(prov))
            dl = len(tokens)
            doc_lengths.append(dl)
            total_tokens += dl
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                plist = raw_postings.get(term)
                if plist is None:
                    raw_postings[term] = [[doc_idx, int(tf)]]
                else:
                    plist.append([doc_idx, int(tf)])

        self.doc_ids = doc_ids
        self.doc_lengths = doc_lengths
        self.num_docs = len(doc_ids)
        self.total_tokens = total_tokens
        self.avgdl = (total_tokens / self.num_docs) if self.num_docs > 0 else 0.0
        # Sort vocabulary lexicographically; each posting list is already sorted by doc_idx.
        self.postings = {term: raw_postings[term] for term in sorted(raw_postings.keys())}
        self.tokenizer_metadata = tokenizer.get_metadata()
        self._compute_idf_table()
        return self

    def save(self, path: str | Path) -> Path:
        """Serialize index deterministically to canonical UTF-8 JSON."""
        payload = {
            "schema_version": BM25_INDEX_SCHEMA_VERSION,
            "k1": self.k1,
            "b": self.b,
            "num_docs": self.num_docs,
            "total_tokens": self.total_tokens,
            "doc_ids": self.doc_ids,
            "doc_lengths": self.doc_lengths,
            "tokenizer": self.tokenizer_metadata,
            "postings": self.postings,
        }
        return _write_canonical_json(path, payload, indent=None)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        """Load BM25Index from canonical JSON."""
        file_path = Path(path)
        with file_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        idx = cls(k1=float(payload["k1"]), b=float(payload["b"]))
        idx.doc_ids = list(payload["doc_ids"])
        idx.doc_lengths = [int(x) for x in payload["doc_lengths"]]
        idx.num_docs = int(payload["num_docs"])
        idx.total_tokens = int(payload["total_tokens"])
        idx.avgdl = (idx.total_tokens / idx.num_docs) if idx.num_docs > 0 else 0.0
        idx.postings = {
            str(term): [[int(doc_i), int(tf)] for doc_i, tf in plist]
            for term, plist in payload["postings"].items()
        }
        idx.tokenizer_metadata = dict(payload.get("tokenizer") or {})
        idx._compute_idf_table()
        return idx

    def search(
        self,
        query_tokens: Sequence[str],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Score matching documents and return top_k ``(doc_idx, score)`` pairs.

        Deterministic tie-breaking: ``(-score, doc_idx)``.
        Only documents with strictly positive BM25 score are returned.
        """
        if top_k <= 0 or not query_tokens or self.num_docs == 0 or self.avgdl <= 0.0:
            return []

        query_tf = Counter(query_tokens)
        scores: Dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        doc_lengths = self.doc_lengths
        k1_plus_1 = k1 + 1.0
        one_minus_b = 1.0 - b

        for term, qtf in query_tf.items():
            plist = self.postings.get(term)
            if plist is None:
                continue
            idf_val = self.idf[term]
            weight = idf_val * float(qtf)
            for doc_idx, tf in plist:
                dl = doc_lengths[doc_idx]
                denom = tf + k1 * (one_minus_b + b * (dl / avgdl))
                contrib = weight * (tf * k1_plus_1) / denom
                scores[doc_idx] = scores.get(doc_idx, 0.0) + contrib

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(doc_idx, float(score)) for doc_idx, score in ranked[:top_k]]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "num_docs": self.num_docs,
            "avgdl": round(self.avgdl, 8),
            "vocab_size": self.vocab_size,
            "status": "built",
        }


@runtime_checkable
class DenseEncoder(Protocol):
    """Protocol for dense text encoders (real BAAI/bge-m3 or lightweight test mocks)."""

    def encode(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        ...


def detect_device_and_dtype(device: str = "auto", use_fp16: bool = True) -> Tuple[str, str]:
    """Detect execution device and recommended precision (T4 fp16 / L4 bf16 / CPU fp32)."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return ("cpu", "float32")

    req = (device or "auto").strip().lower()
    if req == "cpu":
        return ("cpu", "float32")

    cuda_available = bool(torch.cuda.is_available())
    if req == "auto":
        if not cuda_available:
            return ("cpu", "float32")
        target_device = "cuda"
    else:
        target_device = req
        if target_device.startswith("cuda") and not cuda_available:
            raise RuntimeError(
                f"Requested device {device!r} but CUDA is not available in this environment."
            )

    if not target_device.startswith("cuda") or not use_fp16:
        return (target_device, "float32")

    try:
        major, _minor = torch.cuda.get_device_capability(0)
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        if major >= 8 and bf16_ok:
            # Ampere / Ada (e.g., L4, A100) support native bf16 cleanly.
            return (target_device, "bfloat16")
    except Exception:
        pass
    # Turing (e.g., Colab T4) uses fp16.
    return (target_device, "float16")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0).astype(np.float32)
    return np.ascontiguousarray(arr / safe_norms, dtype=np.float32)


def _call_encoder(
    encoder: Any,
    texts: Sequence[str],
    *,
    batch_size: Optional[int] = None,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    """Invoke a real or mock encoder and enforce contiguous float32 2D output."""
    encode_fn = encoder.encode
    try:
        sig = inspect.signature(encode_fn)
        accepts_batch_size = (
            "batch_size" in sig.parameters
            or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        )
    except (TypeError, ValueError):
        accepts_batch_size = False

    if batch_size is not None and accepts_batch_size:
        raw = encode_fn(list(texts), batch_size=batch_size)
    else:
        raw = encode_fn(list(texts))

    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        if len(texts) == 1:
            arr = arr[None, :]
        else:
            raise ValueError(
                f"Encoder returned 1D array of shape {arr.shape} for {len(texts)} texts."
            )
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise ValueError(
            f"Encoder returned shape {arr.shape}, expected ({len(texts)}, D)."
        )
    if normalize_embeddings:
        arr = _l2_normalize(arr)
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr


class BgeM3Encoder:
    """Lazy-loading dense encoder wrapper for ``BAAI/bge-m3`` (and compatible HF models).

    Imports ``torch`` and ``sentence_transformers`` (or ``transformers`` fallback)
    only when ``encode()`` is called, keeping local BM25-only environments fast and
    free of heavy ML dependencies.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "auto",
        use_fp16: bool = True,
        max_length: int = 512,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        model_revision: Optional[str] = None,
    ) -> None:
        self.model_name: str = str(model_name)
        self.requested_device: str = str(device)
        self.use_fp16: bool = bool(use_fp16)
        self.max_length: int = int(max_length)
        self.batch_size: int = int(batch_size)
        self.normalize_embeddings: bool = bool(normalize_embeddings)
        self.model_revision: Optional[str] = model_revision

        self._backend: Optional[str] = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._resolved_device: Optional[str] = None
        self._resolved_dtype: Optional[str] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required to run BgeM3Encoder. Install torch on Colab GPU "
                "or provide a precomputed dense index / custom encoder."
            ) from exc

        device_str, dtype_str = detect_device_and_dtype(
            device=self.requested_device,
            use_fp16=self.use_fp16,
        )
        self._resolved_device = device_str
        self._resolved_dtype = dtype_str

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[dtype_str]

        # Preferred path: sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            load_kwargs: Dict[str, Any] = {"device": device_str}
            if self.model_revision:
                load_kwargs["revision"] = self.model_revision
            if device_str.startswith("cuda") and dtype_str in ("float16", "bfloat16"):
                load_kwargs["model_kwargs"] = {"torch_dtype": torch_dtype}

            try:
                model = SentenceTransformer(self.model_name, **load_kwargs)
            except TypeError:
                load_kwargs.pop("model_kwargs", None)
                model = SentenceTransformer(self.model_name, **load_kwargs)
                if device_str.startswith("cuda") and dtype_str == "float16":
                    model = model.half()
                elif device_str.startswith("cuda") and dtype_str == "bfloat16":
                    model = model.to(dtype=torch_dtype)

            model.max_seq_length = self.max_length
            self._model = model
            self._backend = "sentence_transformers"
            self._infer_model_revision()
            return
        except ImportError:
            pass

        # Fallback path: transformers AutoModel (CLS pooling for BGE-M3)
        try:
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Neither 'sentence_transformers' nor 'transformers' is installed. "
                "Install with `pip install sentence-transformers` on Colab GPU."
            ) from exc

        hf_kwargs: Dict[str, Any] = {}
        if self.model_revision:
            hf_kwargs["revision"] = self.model_revision

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, **hf_kwargs)
        model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            **hf_kwargs,
        )
        model.eval()
        model.to(device_str)
        self._tokenizer = tokenizer
        self._model = model
        self._backend = "transformers"
        self._infer_model_revision()

    def _infer_model_revision(self) -> None:
        if self.model_revision:
            return
        # Best-effort extraction of HF commit hash / revision without network calls.
        candidates = []
        if self._model is not None:
            cfg = getattr(self._model, "config", None)
            if cfg is not None:
                candidates.append(getattr(cfg, "_commit_hash", None))
            if hasattr(self._model, "_first_module"):
                try:
                    first = self._model._first_module()
                    auto_model = getattr(first, "auto_model", None)
                    cfg2 = getattr(auto_model, "config", None)
                    if cfg2 is not None:
                        candidates.append(getattr(cfg2, "_commit_hash", None))
                except Exception:
                    pass
        for cand in candidates:
            if cand and isinstance(cand, str):
                self.model_revision = cand
                return

    def encode(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Encode input texts into L2-normalized float32 embeddings of shape ``(N, D)``."""
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.zeros((0, 0), dtype=np.float32)

        self._ensure_loaded()
        eff_batch_size = int(batch_size or self.batch_size)

        if self._backend == "sentence_transformers":
            vecs = self._model.encode(
                text_list,
                batch_size=eff_batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vecs, dtype=np.float32)
            return _l2_normalize(arr) if self.normalize_embeddings else np.ascontiguousarray(arr)

        import torch  # type: ignore[import-not-found]

        assert self._tokenizer is not None and self._model is not None
        assert self._resolved_device is not None
        all_chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(text_list), eff_batch_size):
                batch_texts = text_list[start : start + eff_batch_size]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._resolved_device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                # BGE-M3 dense representation uses CLS pooling (token 0).
                cls_emb = outputs.last_hidden_state[:, 0]
                cls_np = cls_emb.detach().float().cpu().numpy()
                all_chunks.append(cls_np)

        merged = np.concatenate(all_chunks, axis=0).astype(np.float32, copy=False)
        return _l2_normalize(merged) if self.normalize_embeddings else np.ascontiguousarray(merged)


def _compute_index_fingerprint(manifest_like: Mapping[str, Any]) -> str:
    """Compute timestamp-independent deterministic fingerprint over index artifacts."""
    fingerprint_payload = {
        "corpus_sha256": manifest_like["corpus_sha256"],
        "tokenizer": manifest_like["tokenizer"],
        "bm25": manifest_like["bm25"],
        "dense": manifest_like["dense"],
        "fusion_defaults": manifest_like["fusion_defaults"],
        "files": manifest_like["files"],
    }
    return compute_canonical_sha256(fingerprint_payload)


def _scan_artifact_files(output_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Hash all managed top-level artifact files currently present in ``output_dir``."""
    files_map: Dict[str, Dict[str, Any]] = {}
    for fname in _MANAGED_ARTIFACT_FILENAMES:
        fpath = output_dir / fname
        if fpath.is_file():
            files_map[fname] = {
                "sha256": compute_file_sha256(fpath),
                "size_bytes": int(fpath.stat().st_size),
            }
    return files_map


def _default_dense_section(
    model_name: str = "BAAI/bge-m3",
    max_length: int = 512,
    normalize_embeddings: bool = True,
) -> Dict[str, Any]:
    return {
        "model_name": model_name,
        "model_revision": None,
        "status": "not_built",
        "vector_dim": None,
        "dtype": "float32",
        "normalize_embeddings": bool(normalize_embeddings),
        "max_length": int(max_length),
        "faiss_available": False,
        "faiss_index_built": False,
        "faiss_index_type": None,
    }


def _default_bm25_section(k1: float = 1.5, b: float = 0.75) -> Dict[str, Any]:
    return {
        "k1": float(k1),
        "b": float(b),
        "num_docs": 0,
        "avgdl": 0.0,
        "vocab_size": 0,
        "status": "not_built",
    }


def _load_existing_manifest(output_dir: Path) -> Optional[Dict[str, Any]]:
    manifest_path = output_dir / INDEX_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        with manifest_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_manifest(
    output_dir: Path,
    *,
    corpus_path: Path,
    corpus_sha256: str,
    provisions: Sequence[Mapping[str, Any]],
    tokenizer_metadata: Dict[str, Any],
    bm25_section: Dict[str, Any],
    dense_section: Dict[str, Any],
    fusion_defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    files_map = _scan_artifact_files(output_dir)
    num_laws = len({str(p.get("law_title") or "") for p in provisions})
    manifest: Dict[str, Any] = {
        "schema_version": INDEX_MANIFEST_SCHEMA_VERSION,
        "created_at_utc": _utc_now_iso(),
        "corpus_path": _normalize_corpus_path_str(corpus_path),
        "corpus_sha256": corpus_sha256,
        "num_provisions": len(provisions),
        "num_laws": num_laws,
        "index_text_template": INDEX_TEXT_TEMPLATE,
        "tokenizer": tokenizer_metadata,
        "bm25": bm25_section,
        "dense": dense_section,
        "fusion_defaults": dict(fusion_defaults or DEFAULT_FUSION_DEFAULTS),
        "files": files_map,
    }
    manifest["index_fingerprint"] = _compute_index_fingerprint(manifest)
    _write_canonical_json(output_dir / INDEX_MANIFEST_FILENAME, manifest, indent=2)
    return manifest


def verify_index_manifest(
    index_dir: str | Path,
    corpus_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Verify manifest schema, per-file SHA-256 hashes, fingerprint, and optional corpus hash.

    Raises ``FileNotFoundError`` if manifest is missing, or ``ValueError`` on any
    integrity mismatch or tampering.
    """
    idx_dir = Path(index_dir)
    manifest_path = idx_dir / INDEX_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    required_keys = (
        "schema_version",
        "created_at_utc",
        "corpus_path",
        "corpus_sha256",
        "num_provisions",
        "num_laws",
        "index_text_template",
        "tokenizer",
        "bm25",
        "dense",
        "fusion_defaults",
        "files",
        "index_fingerprint",
    )
    missing = [k for k in required_keys if k not in manifest]
    if missing:
        raise ValueError(f"Manifest missing required fields: {missing}")

    files_map = manifest["files"]
    if not isinstance(files_map, dict) or not files_map:
        raise ValueError("Manifest 'files' map is empty or invalid.")

    verified_files: List[str] = []
    for fname, meta in sorted(files_map.items()):
        fpath = idx_dir / fname
        if not fpath.is_file():
            raise ValueError(f"Manifest lists missing artifact file: {fpath}")
        expected_sha = meta.get("sha256")
        expected_size = meta.get("size_bytes")
        actual_size = int(fpath.stat().st_size)
        if expected_size is not None and actual_size != int(expected_size):
            raise ValueError(
                f"File size mismatch for {fname}: expected {expected_size}, got {actual_size}"
            )
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
            )
        verified_files.append(fname)

    expected_fp = manifest["index_fingerprint"]
    actual_fp = _compute_index_fingerprint(manifest)
    if actual_fp != expected_fp:
        raise ValueError(
            f"index_fingerprint mismatch: expected {expected_fp}, recomputed {actual_fp}"
        )

    corpus_verified = False
    if corpus_path is not None:
        actual_corpus_sha = compute_file_sha256(corpus_path)
        if actual_corpus_sha != manifest["corpus_sha256"]:
            raise ValueError(
                f"Corpus SHA-256 mismatch for {corpus_path}: "
                f"expected {manifest['corpus_sha256']}, got {actual_corpus_sha}"
            )
        corpus_verified = True

    return {
        "valid": True,
        "index_dir": str(idx_dir),
        "index_fingerprint": expected_fp,
        "corpus_sha256": manifest["corpus_sha256"],
        "corpus_verified": corpus_verified,
        "bm25_status": manifest["bm25"].get("status"),
        "dense_status": manifest["dense"].get("status"),
        "verified_files": verified_files,
    }


def build_bm25_index(
    corpus_path: str | Path,
    output_dir: str | Path,
    tokenizer_backend: str = "auto",
    k1: float = 1.5,
    b: float = 0.75,
    force: bool = False,
) -> Dict[str, Any]:
    """Build (or reuse verified) deterministic BM25 index and update ``index_manifest.json``."""
    c_path = Path(corpus_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_sha256 = compute_file_sha256(c_path)
    tokenizer = LegalTokenizer(backend=tokenizer_backend)
    tok_meta = tokenizer.get_metadata()

    existing = _load_existing_manifest(out_dir)
    if not force and existing is not None:
        existing_bm25 = existing.get("bm25") or {}
        existing_tok = existing.get("tokenizer") or {}
        if (
            existing.get("corpus_sha256") == corpus_sha256
            and existing_bm25.get("status") == "built"
            and float(existing_bm25.get("k1", -1)) == float(k1)
            and float(existing_bm25.get("b", -1)) == float(b)
            and existing_tok.get("active_backend") == tok_meta["active_backend"]
            and existing_tok.get("package_version") == tok_meta["package_version"]
            and existing_tok.get("params") == tok_meta["params"]
        ):
            try:
                verify_index_manifest(out_dir, corpus_path=c_path)
                return existing
            except (FileNotFoundError, ValueError):
                pass

    provisions = load_provisions(c_path)
    provision_ids = [str(p["provision_id"]) for p in provisions]
    _write_canonical_json(out_dir / PROVISIONS_ORDER_FILENAME, provision_ids, indent=None)

    bm25 = BM25Index(k1=k1, b=b).build(provisions, tokenizer)
    bm25.save(out_dir / BM25_INDEX_FILENAME)

    # Preserve dense metadata ONLY if dense artifacts correspond to this exact corpus.
    dense_section = _default_dense_section()
    if (
        existing is not None
        and existing.get("corpus_sha256") == corpus_sha256
        and (existing.get("dense") or {}).get("status") == "built"
        and (out_dir / DENSE_EMBEDDINGS_FILENAME).is_file()
    ):
        dense_section = dict(existing["dense"])
    else:
        # Remove stale dense artifacts from another corpus so manifest never mixes versions.
        for stale_name in (DENSE_EMBEDDINGS_FILENAME, DENSE_FAISS_FILENAME):
            stale_path = out_dir / stale_name
            if stale_path.is_file() and (
                existing is None or existing.get("corpus_sha256") != corpus_sha256
            ):
                stale_path.unlink()

    fusion_defaults = (
        dict(existing["fusion_defaults"])
        if existing is not None and isinstance(existing.get("fusion_defaults"), dict)
        else dict(DEFAULT_FUSION_DEFAULTS)
    )

    return _write_manifest(
        out_dir,
        corpus_path=c_path,
        corpus_sha256=corpus_sha256,
        provisions=provisions,
        tokenizer_metadata=tok_meta,
        bm25_section=bm25.get_stats(),
        dense_section=dense_section,
        fusion_defaults=fusion_defaults,
    )


def _save_npy_atomic(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.npy")
    with tmp_path.open("wb") as f:
        np.save(f, np.ascontiguousarray(array, dtype=np.float32))
    os.replace(tmp_path, path)
    return path


def _clear_dense_checkpoints(ckpt_dir: Path) -> None:
    if not ckpt_dir.exists():
        return
    for p in ckpt_dir.glob("chunk_*.npy"):
        p.unlink(missing_ok=True)
    (ckpt_dir / CHECKPOINT_STATE_FILENAME).unlink(missing_ok=True)


def build_dense_index(
    corpus_path: str | Path,
    output_dir: str | Path,
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 64,
    max_length: int = 512,
    chunk_size: int = 512,
    device: str = "auto",
    use_fp16: bool = True,
    build_faiss: bool = True,
    resume: bool = True,
    encoder: Optional[DenseEncoder] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Encode K_norm provisions with resumable chunk checkpoints and update manifest.

    Supports injecting a custom/mock ``encoder`` implementing ``encode(texts)`` for
    fast offline testing without downloading ``BAAI/bge-m3``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    c_path = Path(corpus_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_sha256 = compute_file_sha256(c_path)
    provisions = load_provisions(c_path)
    provision_ids = [str(p["provision_id"]) for p in provisions]

    effective_model_name = (
        str(getattr(encoder, "model_name", model_name)) if encoder is not None else str(model_name)
    )
    normalize_embeddings = (
        bool(getattr(encoder, "normalize_embeddings", True)) if encoder is not None else True
    )

    existing = _load_existing_manifest(out_dir)

    # Fast-path skip when dense index is already built & verified for the exact same config.
    if resume and not force and existing is not None:
        ex_dense = existing.get("dense") or {}
        if (
            existing.get("corpus_sha256") == corpus_sha256
            and ex_dense.get("status") == "built"
            and ex_dense.get("model_name") == effective_model_name
            and int(ex_dense.get("max_length") or 0) == int(max_length)
            and (out_dir / DENSE_EMBEDDINGS_FILENAME).is_file()
        ):
            try:
                verify_index_manifest(out_dir, corpus_path=c_path)
                return existing
            except (FileNotFoundError, ValueError):
                pass

    # Ensure provisions_order.json is present and aligned.
    _write_canonical_json(out_dir / PROVISIONS_ORDER_FILENAME, provision_ids, indent=None)

    ckpt_dir = out_dir / DENSE_CHECKPOINTS_DIRNAME
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_dir / CHECKPOINT_STATE_FILENAME

    ckpt_config = {
        "corpus_sha256": corpus_sha256,
        "model_name": effective_model_name,
        "max_length": int(max_length),
        "chunk_size": int(chunk_size),
        "num_provisions": len(provisions),
        "normalize_embeddings": normalize_embeddings,
        "index_text_template": INDEX_TEXT_TEMPLATE,
    }

    completed_chunks: Dict[str, Dict[str, Any]] = {}
    if resume and not force and state_path.is_file():
        try:
            with state_path.open("r", encoding="utf-8") as f:
                saved_state = json.load(f)
            if saved_state.get("config") == ckpt_config and isinstance(
                saved_state.get("completed_chunks"), dict
            ):
                for key, info in saved_state["completed_chunks"].items():
                    cfile = ckpt_dir / str(info.get("file", ""))
                    if not cfile.is_file():
                        continue
                    expected_sha = info.get("sha256")
                    if expected_sha and compute_file_sha256(cfile) != expected_sha:
                        continue
                    completed_chunks[str(key)] = dict(info)
            else:
                _clear_dense_checkpoints(ckpt_dir)
        except Exception:
            _clear_dense_checkpoints(ckpt_dir)
    else:
        _clear_dense_checkpoints(ckpt_dir)

    num_chunks = math.ceil(len(provisions) / chunk_size)
    active_encoder: Optional[Any] = encoder

    for chunk_idx in range(num_chunks):
        chunk_key = str(chunk_idx)
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, len(provisions))
        expected_rows = end - start
        chunk_filename = f"chunk_{chunk_idx:05d}.npy"
        chunk_path = ckpt_dir / chunk_filename

        if chunk_key in completed_chunks and chunk_path.is_file():
            info = completed_chunks[chunk_key]
            if int(info.get("rows", -1)) == expected_rows:
                continue

        if active_encoder is None:
            active_encoder = BgeM3Encoder(
                model_name=model_name,
                device=device,
                use_fp16=use_fp16,
                max_length=max_length,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
            )

        texts = [build_index_text(p) for p in provisions[start:end]]
        chunk_emb = _call_encoder(
            active_encoder,
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
        )
        _save_npy_atomic(chunk_path, chunk_emb)

        completed_chunks[chunk_key] = {
            "file": chunk_filename,
            "start": start,
            "end": end,
            "rows": int(chunk_emb.shape[0]),
            "dim": int(chunk_emb.shape[1]),
            "sha256": compute_file_sha256(chunk_path),
        }
        _write_canonical_json(
            state_path,
            {
                "config": ckpt_config,
                "num_chunks": num_chunks,
                "completed_chunks": completed_chunks,
                "updated_at_utc": _utc_now_iso(),
            },
            indent=2,
        )

    # Merge chunks in strict sequential order.
    chunk_arrays: List[np.ndarray] = []
    vector_dim: Optional[int] = None
    for chunk_idx in range(num_chunks):
        chunk_path = ckpt_dir / f"chunk_{chunk_idx:05d}.npy"
        arr = np.load(chunk_path).astype(np.float32, copy=False)
        if arr.ndim != 2:
            raise ValueError(f"Chunk {chunk_path} has invalid shape {arr.shape}")
        if vector_dim is None:
            vector_dim = int(arr.shape[1])
        elif int(arr.shape[1]) != vector_dim:
            raise ValueError(
                f"Inconsistent embedding dim in {chunk_path}: expected {vector_dim}, got {arr.shape[1]}"
            )
        chunk_arrays.append(arr)

    assert vector_dim is not None
    embeddings = np.ascontiguousarray(np.concatenate(chunk_arrays, axis=0), dtype=np.float32)
    if embeddings.shape != (len(provisions), vector_dim):
        raise ValueError(
            f"Merged embeddings shape {embeddings.shape} != expected ({len(provisions)}, {vector_dim})"
        )

    _save_npy_atomic(out_dir / DENSE_EMBEDDINGS_FILENAME, embeddings)

    # Optional FAISS IndexFlatIP build (gracefully skipped if faiss is not installed).
    faiss_available = False
    faiss_index_built = False
    faiss_index_type: Optional[str] = None
    faiss_path = out_dir / DENSE_FAISS_FILENAME
    if build_faiss:
        try:
            import faiss  # type: ignore[import-not-found]

            faiss_available = True
            faiss_index = faiss.IndexFlatIP(vector_dim)
            faiss_index.add(embeddings)
            tmp_faiss = faiss_path.with_name(f".{faiss_path.name}.tmp.{os.getpid()}")
            faiss.write_index(faiss_index, str(tmp_faiss))
            os.replace(tmp_faiss, faiss_path)
            faiss_index_built = True
            faiss_index_type = "IndexFlatIP"
        except ImportError:
            faiss_available = False
            faiss_index_built = False
            faiss_index_type = None
            faiss_path.unlink(missing_ok=True)
    else:
        faiss_path.unlink(missing_ok=True)

    # Preserve existing BM25 & tokenizer metadata if BM25 index matches this corpus.
    if (
        existing is not None
        and existing.get("corpus_sha256") == corpus_sha256
        and (existing.get("bm25") or {}).get("status") == "built"
        and (out_dir / BM25_INDEX_FILENAME).is_file()
    ):
        bm25_section = dict(existing["bm25"])
        tokenizer_meta = dict(existing["tokenizer"])
    else:
        bm25_section = _default_bm25_section()
        tokenizer_meta = (
            dict(existing["tokenizer"])
            if existing is not None and isinstance(existing.get("tokenizer"), dict)
            else LegalTokenizer(backend="auto").get_metadata()
        )

    model_revision = getattr(active_encoder, "model_revision", None) if active_encoder is not None else None
    dense_section = {
        "model_name": effective_model_name,
        "model_revision": model_revision,
        "status": "built",
        "vector_dim": int(vector_dim),
        "dtype": "float32",
        "normalize_embeddings": normalize_embeddings,
        "max_length": int(max_length),
        "faiss_available": faiss_available,
        "faiss_index_built": faiss_index_built,
        "faiss_index_type": faiss_index_type,
    }

    fusion_defaults = (
        dict(existing["fusion_defaults"])
        if existing is not None and isinstance(existing.get("fusion_defaults"), dict)
        else dict(DEFAULT_FUSION_DEFAULTS)
    )

    return _write_manifest(
        out_dir,
        corpus_path=c_path,
        corpus_sha256=corpus_sha256,
        provisions=provisions,
        tokenizer_metadata=tokenizer_meta,
        bm25_section=bm25_section,
        dense_section=dense_section,
        fusion_defaults=fusion_defaults,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify frozen K_norm BM25 and/or BAAI/bge-m3 dense indices."
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default=DEFAULT_CORPUS_RELPATH,
        help="Path to k_norm_provisions.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_RELPATH,
        help="Output directory for index artifacts and index_manifest.json",
    )
    parser.add_argument(
        "--mode",
        choices=("bm25", "dense", "all"),
        default="bm25",
        help="Index components to build",
    )
    parser.add_argument(
        "--tokenizer-backend",
        choices=("auto", "jieba", "fallback_char_ngram"),
        default="auto",
        help="Tokenizer backend for BM25",
    )
    parser.add_argument("--k1", type=float, default=1.5, help="BM25 k1 parameter")
    parser.add_argument("--b", type=float, default=0.75, help="BM25 b parameter")
    parser.add_argument("--model-name", type=str, default="BAAI/bge-m3", help="Dense encoder model")
    parser.add_argument("--batch-size", type=int, default=64, help="Dense encoding batch size")
    parser.add_argument("--max-length", type=int, default=512, help="Dense encoder max token length")
    parser.add_argument("--chunk-size", type=int, default=512, help="Dense checkpoint chunk size")
    parser.add_argument("--device", type=str, default="auto", help="Dense device (auto/cuda/cpu)")
    parser.add_argument("--no-fp16", action="store_true", help="Disable fp16/bf16 on GPU")
    parser.add_argument("--no-faiss", action="store_true", help="Skip FAISS index creation")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume dense checkpoints")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if valid")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run verify_index_manifest after building",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    manifest: Optional[Dict[str, Any]] = None
    if args.mode in ("bm25", "all"):
        manifest = build_bm25_index(
            corpus_path=args.corpus,
            output_dir=args.output_dir,
            tokenizer_backend=args.tokenizer_backend,
            k1=args.k1,
            b=args.b,
            force=args.force,
        )
    if args.mode in ("dense", "all"):
        manifest = build_dense_index(
            corpus_path=args.corpus,
            output_dir=args.output_dir,
            model_name=args.model_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
            chunk_size=args.chunk_size,
            device=args.device,
            use_fp16=not args.no_fp16,
            build_faiss=not args.no_faiss,
            resume=not args.no_resume,
            force=args.force,
        )

    verification = None
    if args.verify:
        verification = verify_index_manifest(args.output_dir, corpus_path=args.corpus)

    output = {
        "mode": args.mode,
        "output_dir": str(Path(args.output_dir)),
        "index_fingerprint": manifest["index_fingerprint"] if manifest else None,
        "corpus_sha256": manifest["corpus_sha256"] if manifest else None,
        "num_provisions": manifest["num_provisions"] if manifest else None,
        "num_laws": manifest["num_laws"] if manifest else None,
        "tokenizer": manifest["tokenizer"] if manifest else None,
        "bm25": manifest["bm25"] if manifest else None,
        "dense": manifest["dense"] if manifest else None,
        "files": manifest["files"] if manifest else None,
        "verification": verification,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
