"""Deterministic Chinese legal text tokenization and provision index-text formatting.

Supports two deterministic backends:
1. ``jieba``: Exact DAG segmentation via ``jieba.lcut(text, cut_all=False, HMM=False)``.
   ``cut_all=False`` selects the single shortest-path segmentation over jieba's
   static prefix dictionary, and ``HMM=False`` disables Viterbi HMM guessing so
   tokenization depends strictly on the frozen dictionary of the pinned jieba
   package version without stochastic/heuristic drift.
2. ``fallback_char_ngram``: Pure standard-library deterministic fallback producing
   lowercased alphanumeric/number runs plus CJK unigrams and within-run CJK
   bigrams (never crossing punctuation or whitespace boundaries).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Dict, List, Mapping, Optional

TOKENIZER_SCHEMA_VERSION = "1.0.0"
VALID_TOKENIZER_BACKENDS = ("auto", "jieba", "fallback_char_ngram")

# Header fields are joined with " | " (skipping empty fields such as empty chapter_path),
# followed by a single newline and the provision body text.
INDEX_TEXT_TEMPLATE = "{law_title} | {chapter_path} | {article_label}\n{text}"

# Regex matching:
# - Group 'cjk': contiguous CJK unified ideograph runs
# - Group 'alnum': contiguous ASCII alphanumeric runs (after NFKC + lowercasing)
# - Group 'other': any single remaining non-whitespace character (e.g. punctuation/symbol)
_FALLBACK_TOKEN_PATTERN = re.compile(
    r"(?P<cjk>[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+)"
    r"|(?P<alnum>[a-z0-9]+)"
    r"|(?P<other>[^\s\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff a-z0-9])"
)
_WHITESPACE_RE = re.compile(r"\s+")


def _try_import_jieba() -> Optional[Any]:
    """Import jieba lazily if installed; return None otherwise."""
    try:
        import jieba  # type: ignore[import-not-found]
    except ImportError:
        return None
    if hasattr(jieba, "setLogLevel"):
        jieba.setLogLevel(logging.WARNING)
    return jieba


def _normalize_text(text: str, lowercase: bool = True) -> str:
    """Normalize Unicode width/compatibility forms and collapse whitespace."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    if lowercase:
        normalized = normalized.lower()
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def _has_letter_or_digit(token: str) -> bool:
    """Return True if token contains at least one Unicode letter or number."""
    for ch in token:
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("L", "N"):
            return True
    return False


def build_index_text(provision: Mapping[str, Any]) -> str:
    """Format a legal provision into canonical indexable text.

    Always incorporates ``law_title``, ``chapter_path``, ``article_label``, and
    ``text`` when present. Non-empty header parts are joined with ``" | "`` and
    separated from ``text`` by ``"\\n"``.
    """
    law_title = str(provision.get("law_title") or "").strip()
    chapter_path = str(provision.get("chapter_path") or "").strip()
    article_label = str(provision.get("article_label") or "").strip()
    body = str(provision.get("text") or "").strip()

    header_parts = [part for part in (law_title, chapter_path, article_label) if part]
    header = " | ".join(header_parts)
    if header and body:
        return f"{header}\n{body}"
    if header:
        return header
    return body


class LegalTokenizer:
    """Deterministic tokenizer for Chinese normative legal texts (K_norm)."""

    def __init__(
        self,
        backend: str = "auto",
        remove_punctuation: bool = True,
    ) -> None:
        if backend not in VALID_TOKENIZER_BACKENDS:
            raise ValueError(
                f"Unsupported tokenizer backend {backend!r}; "
                f"expected one of {VALID_TOKENIZER_BACKENDS}."
            )
        self.requested_backend: str = backend
        self.remove_punctuation: bool = bool(remove_punctuation)
        self._jieba: Optional[Any] = None

        if backend == "fallback_char_ngram":
            self.active_backend: str = "fallback_char_ngram"
            self.fallback_used: bool = False
            self.package_version: str = f"builtin-{TOKENIZER_SCHEMA_VERSION}"
        elif backend == "jieba":
            jieba_mod = _try_import_jieba()
            if jieba_mod is None:
                raise ImportError(
                    "Tokenizer backend 'jieba' was explicitly requested, but 'jieba' "
                    "is not installed. Install with `pip install jieba` or use "
                    "backend='auto' / backend='fallback_char_ngram'."
                )
            self._jieba = jieba_mod
            self.active_backend = "jieba"
            self.fallback_used = False
            self.package_version = str(getattr(jieba_mod, "__version__", "unknown"))
        else:  # backend == "auto"
            jieba_mod = _try_import_jieba()
            if jieba_mod is not None:
                self._jieba = jieba_mod
                self.active_backend = "jieba"
                self.fallback_used = False
                self.package_version = str(getattr(jieba_mod, "__version__", "unknown"))
            else:
                self.active_backend = "fallback_char_ngram"
                self.fallback_used = True
                self.package_version = f"builtin-{TOKENIZER_SCHEMA_VERSION}"

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text deterministically according to the active backend."""
        normalized = _normalize_text(text, lowercase=True)
        if not normalized:
            return []

        if self.active_backend == "jieba":
            assert self._jieba is not None
            # Exact mode (cut_all=False) with HMM=False avoids HMM Viterbi
            # unknown-word guessing so output is strictly dictionary-deterministic.
            raw_tokens = self._jieba.lcut(normalized, cut_all=False, HMM=False)
            tokens: List[str] = []
            for raw in raw_tokens:
                tok = raw.strip()
                if not tok:
                    continue
                if self.remove_punctuation and not _has_letter_or_digit(tok):
                    continue
                tokens.append(tok)
            return tokens

        # Deterministic fallback: lowercased alphanumeric runs + CJK unigrams & bigrams.
        tokens = []
        for match in _FALLBACK_TOKEN_PATTERN.finditer(normalized):
            cjk_run = match.group("cjk")
            if cjk_run is not None:
                run_len = len(cjk_run)
                for idx in range(run_len):
                    tokens.append(cjk_run[idx])
                for idx in range(run_len - 1):
                    tokens.append(cjk_run[idx : idx + 2])
                continue

            alnum_run = match.group("alnum")
            if alnum_run is not None:
                tokens.append(alnum_run)
                continue

            other_ch = match.group("other")
            if other_ch is not None:
                if not self.remove_punctuation or _has_letter_or_digit(other_ch):
                    tokens.append(other_ch)

        return tokens

    def get_metadata(self) -> Dict[str, Any]:
        """Return deterministic metadata suitable for index_manifest.json."""
        params: Dict[str, Any] = {
            "normalize_nfkc": True,
            "lowercase": True,
            "remove_punctuation": self.remove_punctuation,
        }
        if self.active_backend == "jieba":
            params["cut_all"] = False
            params["hmm"] = False
        else:
            params["cjk_unigrams"] = True
            params["cjk_bigrams"] = True
            params["alnum_runs"] = True

        return {
            "schema_version": TOKENIZER_SCHEMA_VERSION,
            "requested_backend": self.requested_backend,
            "active_backend": self.active_backend,
            "fallback_used": self.fallback_used,
            "package_version": self.package_version,
            "params": params,
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> "LegalTokenizer":
        """Reconstruct a tokenizer matching the exact active_backend in a manifest."""
        active_backend = str(metadata.get("active_backend", "auto"))
        params = metadata.get("params") or {}
        remove_punctuation = bool(params.get("remove_punctuation", True))
        return cls(backend=active_backend, remove_punctuation=remove_punctuation)
