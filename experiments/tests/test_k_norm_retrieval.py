"""Offline unit and contract tests for FMOC-AWR Task R001 K_norm hybrid retrieval.

All tests run strictly offline (0 external API calls, 0 model downloads, 0 GPU).
Supports execution via:
    python experiments/tests/test_k_norm_retrieval.py
    python -m unittest experiments/tests/test_k_norm_retrieval.py -v
    pytest experiments/tests/test_k_norm_retrieval.py -v
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import re
import sys
import tempfile
import time
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:
    class _ExcInfo:
        def __init__(self) -> None:
            self.value: BaseException | None = None

    class _Approx:
        def __init__(self, expected: float, rel: float = 1e-6, abs: float = 1e-12) -> None:
            self.expected = float(expected)
            self.rel = float(rel)
            self.abs = float(abs)

        def __eq__(self, other: object) -> bool:
            try:
                actual = float(other)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return False
            return math.isclose(actual, self.expected, rel_tol=self.rel, abs_tol=self.abs)

        def __repr__(self) -> str:
            return f"approx({self.expected!r}, rel={self.rel!r}, abs={self.abs!r})"

    class _FallbackMonkeyPatch:
        def __init__(self) -> None:
            self._undo_stack: list[tuple[Any, Any, Any, bool]] = []

        def setitem(self, mapping: Any, name: Any, value: Any) -> None:
            existed = name in mapping
            old_val = mapping[name] if existed else None
            self._undo_stack.append((mapping, name, old_val, existed))
            mapping[name] = value

        def undo(self) -> None:
            while self._undo_stack:
                mapping, name, old_val, existed = self._undo_stack.pop()
                if existed:
                    mapping[name] = old_val
                else:
                    mapping.pop(name, None)

    class _PytestShim:
        MonkeyPatch = _FallbackMonkeyPatch

        @staticmethod
        def fixture(*args: Any, **kwargs: Any) -> Any:
            _ = kwargs
            if len(args) == 1 and callable(args[0]):
                return args[0]

            def _decorator(fn: Any) -> Any:
                return fn

            return _decorator

        @staticmethod
        def approx(expected: float, rel: float = 1e-6, abs: float = 1e-12) -> _Approx:
            return _Approx(expected, rel=rel, abs=abs)

        @staticmethod
        @contextmanager
        def raises(
            expected_exc: type[BaseException] | tuple[type[BaseException], ...],
            match: str | None = None,
        ) -> Iterator[_ExcInfo]:
            info = _ExcInfo()
            try:
                yield info
            except expected_exc as exc:
                info.value = exc
                if match is not None and re.search(match, str(exc)) is None:
                    raise AssertionError(
                        f"Exception {exc!r} did not match pattern {match!r}"
                    ) from exc
                return
            raise AssertionError(f"Expected {expected_exc} to be raised, but no exception occurred")

        @staticmethod
        def skip(reason: str = "") -> None:
            raise unittest.SkipTest(reason)

    pytest = _PytestShim()  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "experiments" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retrieval import eval_k_norm_smoke as smoke_mod  # noqa: E402
from retrieval.hybrid_retriever import HybridRetriever, RetrievalLogger  # noqa: E402
from retrieval.k_norm_index import (  # noqa: E402
    BM25Index,
    build_bm25_index,
    build_dense_index,
    compute_file_sha256,
    load_provisions,
    verify_index_manifest,
)
from retrieval.tokenizer import (  # noqa: E402
    TOKENIZER_SCHEMA_VERSION,
    LegalTokenizer,
    build_index_text,
)

REAL_CORPUS_PATH = PROJECT_ROOT / "experiments" / "data" / "processed" / "k_norm_provisions.jsonl"
REAL_LOCAL_INDEX_DIR = PROJECT_ROOT / "experiments" / "outputs" / "r001_k_norm_index" / "index"


# ---------------------------------------------------------------------------
# Synthetic mini corpus & deterministic offline FakeEncoder
# ---------------------------------------------------------------------------

MINI_PROVISIONS: list[dict[str, Any]] = [
    {
        "provision_id": "civil_code_art_0007",
        "law_title": "中华人民共和国民法典",
        "doc_type": "statute",
        "chapter_path": "第一编 总则 > 第一章 基本规定",
        "article_label": "第七条",
        "article_num": 7,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "民法典/总则编.md",
        "text": "民事主体从事民事活动，应当遵循诚信原则，秉持诚实，恪守承诺。",
    },
    {
        "provision_id": "civil_code_art_0500",
        "law_title": "中华人民共和国民法典",
        "doc_type": "statute",
        "chapter_path": "第三编 合同 > 第一分编 通则 > 第二章 合同的订立",
        "article_label": "第五百条",
        "article_num": 500,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "民法典/合同编.md",
        "text": "当事人在订立合同过程中有违背诚信原则的行为，造成对方损失的，应当承担赔偿责任，包括押金损失与缔约过失责任。",
    },
    {
        "provision_id": "civil_code_art_0509",
        "law_title": "中华人民共和国民法典",
        "doc_type": "statute",
        "chapter_path": "第三编 合同 > 第一分编 通则 > 第四章 合同的履行",
        "article_label": "第五百零九条",
        "article_num": 509,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "民法典/合同编.md",
        "text": "当事人应当按照约定全面履行自己的义务。租赁合同和买卖合同当事人均应遵循诚信履行义务。",
    },
    {
        "provision_id": "civil_code_art_0703",
        "law_title": "中华人民共和国民法典",
        "doc_type": "statute",
        "chapter_path": "第三编 合同 > 第二分编 典型合同 > 第十四章 租赁合同",
        "article_label": "第七百零三条",
        "article_num": 703,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "民法典/合同编.md",
        "text": "租赁合同是出租人将租赁物交付承租人使用、收益，承租人支付租金的合同。商铺租赁押金与租金按约定处理。",
    },
    {
        "provision_id": "civil_code_art_1208",
        "law_title": "中华人民共和国民法典",
        "doc_type": "statute",
        "chapter_path": "第七编 侵权责任 > 第五章 机动车交通事故责任",
        "article_label": "第一千二百零八条",
        "article_num": 1208,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "民法典/侵权责任编.md",
        "text": "机动车发生交通事故造成损害的，依照道路交通安全法律和本法的有关规定承担赔偿责任。",
    },
    {
        "provision_id": "civil_code_art_1213",
        "law_title": "中华人民共和国民法典",
        "doc_type": "statute",
        "chapter_path": "第七编 侵权责任 > 第五章 机动车交通事故责任",
        "article_label": "第一千二百一十三条",
        "article_num": 1213,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "民法典/侵权责任编.md",
        "text": "机动车发生交通事故造成损害，属于该机动车一方责任的，先由承保机动车强制保险的保险人在强制保险责任限额范围内予以赔偿。",
    },
    {
        "provision_id": "road_safety_art_0076",
        "law_title": "道路交通安全法",
        "doc_type": "statute",
        "chapter_path": "第五章 交通事故处理",
        "article_label": "第七十六条",
        "article_num": 76,
        "effective_info": "施行：2021-04-29",
        "source_relpath": "行政法/道路交通安全法.md",
        "text": "机动车发生交通事故造成人身伤亡、财产损失的，由保险公司在机动车第三者责任强制保险责任限额范围内予以赔偿；不足的部分，按照责任比例分担。",
    },
    {
        "provision_id": "road_ji_art_0012",
        "law_title": "最高人民法院关于审理道路交通事故损害赔偿案件适用法律若干问题的解释",
        "doc_type": "judicial_interpretation",
        "chapter_path": "正文",
        "article_label": "第十二条",
        "article_num": 12,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "司法解释/道路交通事故司法解释.md",
        "text": "因道路交通事故造成财产损失，当事人请求侵权人赔偿车辆维修费、施救费、评估费以及合理替代性交通工具费用的，人民法院应予支持。",
    },
    {
        "provision_id": "labor_contract_art_0038",
        "law_title": "劳动合同法",
        "doc_type": "statute",
        "chapter_path": "第四章 劳动合同的解除和终止",
        "article_label": "第三十八条",
        "article_num": 38,
        "effective_info": "施行：2013-07-01",
        "source_relpath": "社会法/劳动合同法.md",
        "text": "用人单位未及时足额支付劳动报酬或者未依法为劳动者缴纳社会保险费的，劳动者可以解除劳动合同并主张经济补偿。",
    },
]


class FakeEncoder:
    """Deterministic lightweight synthetic encoder (0 GPU, 0 network, 0 download)."""

    CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
        ("交通", "机动车", "碰撞", "车损", "事故"),
        ("维修", "评估", "施救", "替代性", "交通费"),
        ("保险", "强制保险", "责任限额", "责任比例"),
        ("租赁", "出租", "承租", "租金", "商铺", "押金"),
        ("缔约", "订立", "诚信", "过失", "损失"),
        ("履行", "合同", "义务", "买卖"),
        ("劳动", "用人单位", "报酬", "社会保险", "解除"),
        ("语义强锚点", "semantic_anchor_dense"),
    )

    def __init__(self, model_name: str = "fake/bge-m3-unit", dim: int = 12) -> None:
        self.model_name = model_name
        self.model_revision = "unit-test-rev-1"
        self.vector_dim = dim
        self.max_length = 512
        self.encode_calls: int = 0
        self.encoded_texts: list[str] = []

    def encode(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        _ = batch_size
        self.encode_calls += 1
        self.encoded_texts.extend(texts)
        rows = np.zeros((len(texts), self.vector_dim), dtype=np.float32)
        for i, text in enumerate(texts):
            vec = np.zeros(self.vector_dim, dtype=np.float32)
            for dim_idx, keywords in enumerate(self.CONCEPT_GROUPS):
                if dim_idx >= self.vector_dim:
                    break
                vec[dim_idx] = float(sum(text.count(kw) for kw in keywords))
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            tail_start = min(len(self.CONCEPT_GROUPS), self.vector_dim)
            for j in range(tail_start, self.vector_dim):
                vec[j] = (digest[j % len(digest)] / 255.0) * 0.05
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            else:
                vec[0] = 1.0
            rows[i] = vec
        return rows


class ConstantEncoder:
    """Encoder returning identical unit vectors to test deterministic tie-breaking."""

    def __init__(self, dim: int = 8) -> None:
        self.model_name = "fake/constant-unit"
        self.model_revision = "const-1"
        self.vector_dim = dim
        self.max_length = 512

    def encode(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        _ = batch_size
        arr = np.zeros((len(texts), self.vector_dim), dtype=np.float32)
        arr[:, 0] = 1.0
        return arr


class FailOnSecondCallEncoder(FakeEncoder):
    """Simulates a Colab interruption during chunked dense encoding."""

    def __init__(self, fail_on_call: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fail_on_call = fail_on_call

    def encode(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        if self.encode_calls + 1 == self.fail_on_call:
            self.encode_calls += 1
            raise RuntimeError("Simulated interruption during chunked encoding")
        return super().encode(texts, batch_size=batch_size)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _make_mini_corpus(tmp_path: Path) -> Path:
    return _write_jsonl(tmp_path / "mini_k_norm.jsonl", MINI_PROVISIONS)


def _make_mini_hybrid_index(tmp_path: Path, corpus_path: Path) -> tuple[Path, FakeEncoder]:
    index_dir = tmp_path / "hybrid_index"
    encoder = FakeEncoder()
    build_bm25_index(corpus_path, index_dir, tokenizer_backend="fallback_char_ngram")
    build_dense_index(
        corpus_path,
        index_dir,
        model_name=encoder.model_name,
        batch_size=4,
        chunk_size=3,
        build_faiss=True,
        resume=False,
        encoder=encoder,
    )
    return index_dir, encoder


@pytest.fixture()
def mini_corpus_path(tmp_path: Path) -> Path:
    return _make_mini_corpus(tmp_path)


@pytest.fixture()
def mini_hybrid_index(tmp_path: Path, mini_corpus_path: Path) -> tuple[Path, FakeEncoder]:
    return _make_mini_hybrid_index(tmp_path, mini_corpus_path)


# ---------------------------------------------------------------------------
# 1. LegalTokenizer & build_index_text
# ---------------------------------------------------------------------------

def test_tokenizer_determinism_fallback_and_jieba_behavior(monkeypatch: pytest.MonkeyPatch):
    sample = "《中华人民共和国民法典》第1208条：机动车发生交通事故造成损害，赔偿15000元！"
    tok_fb = LegalTokenizer(backend="fallback_char_ngram", remove_punctuation=True)
    tokens_1 = tok_fb.tokenize(sample)
    tokens_2 = tok_fb.tokenize(sample)

    assert tokens_1 == tokens_2
    assert len(tokens_1) > 0
    assert "1208" in tokens_1
    assert "15000" in tokens_1
    assert "机" in tokens_1
    assert "机动" in tokens_1
    assert "！" not in tokens_1
    assert "《" not in tokens_1

    meta_fb = tok_fb.get_metadata()
    assert meta_fb["schema_version"] == TOKENIZER_SCHEMA_VERSION
    assert meta_fb["requested_backend"] == "fallback_char_ngram"
    assert meta_fb["active_backend"] == "fallback_char_ngram"
    assert meta_fb["fallback_used"] is False
    assert "params" in meta_fb

    # Round-trip LegalTokenizer.from_metadata
    restored = LegalTokenizer.from_metadata(meta_fb)
    assert restored.tokenize(sample) == tokens_1

    # Auto mode reflects real local jieba availability
    tok_auto = LegalTokenizer(backend="auto", remove_punctuation=True)
    assert tok_auto.tokenize(sample) == tok_auto.tokenize(sample)
    has_jieba = importlib.util.find_spec("jieba") is not None
    meta_auto = tok_auto.get_metadata()
    assert meta_auto["requested_backend"] == "auto"
    if has_jieba:
        assert meta_auto["active_backend"] == "jieba"
        assert meta_auto["fallback_used"] is False
    else:
        assert meta_auto["active_backend"] == "fallback_char_ngram"
        assert meta_auto["fallback_used"] is True
        with pytest.raises(ImportError):
            LegalTokenizer(backend="jieba")

    # Verify jieba exact deterministic path (cut_all=False, HMM=False) via fake module
    recorded_kwargs: list[dict[str, Any]] = []
    fake_jieba = types.ModuleType("jieba")
    fake_jieba.__version__ = "0.42.1-mock"  # type: ignore[attr-defined]

    def _fake_lcut(text: str, cut_all: bool = False, HMM: bool = True) -> list[str]:
        recorded_kwargs.append({"cut_all": cut_all, "HMM": HMM})
        return ["机动车", "交通事故", "，", "1208", "！"]

    fake_jieba.lcut = _fake_lcut  # type: ignore[attr-defined]
    fake_jieba.setLogLevel = lambda _lvl: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jieba", fake_jieba)

    tok_jb = LegalTokenizer(backend="jieba", remove_punctuation=True)
    jb_tokens = tok_jb.tokenize(sample)
    assert jb_tokens == ["机动车", "交通事故", "1208"]
    assert recorded_kwargs == [{"cut_all": False, "HMM": False}]
    meta_jb = tok_jb.get_metadata()
    assert meta_jb["active_backend"] == "jieba"
    assert meta_jb["fallback_used"] is False
    assert meta_jb["package_version"] == "0.42.1-mock"
    assert meta_jb["params"]["cut_all"] is False
    assert meta_jb["params"]["hmm"] is False


def test_build_index_text_includes_all_four_fields():
    prov = MINI_PROVISIONS[4]
    idx_text = build_index_text(prov)
    for field in ("law_title", "chapter_path", "article_label", "text"):
        assert prov[field] in idx_text
    assert "\n" in idx_text

    # Empty chapter_path should still keep law_title, article_label, and text cleanly
    prov_no_chap = dict(prov, chapter_path="")
    idx_text_no_chap = build_index_text(prov_no_chap)
    assert prov["law_title"] in idx_text_no_chap
    assert prov["article_label"] in idx_text_no_chap
    assert prov["text"] in idx_text_no_chap
    assert "| |" not in idx_text_no_chap


# ---------------------------------------------------------------------------
# 2. BM25Index & build_bm25_index determinism + manifest tampering detection
# ---------------------------------------------------------------------------

def test_bm25_rebuild_determinism_and_manifest_tamper_detection(
    tmp_path: Path, mini_corpus_path: Path
):
    dir_a = tmp_path / "bm25_a"
    dir_b = tmp_path / "bm25_b"

    manifest_a = build_bm25_index(
        mini_corpus_path, dir_a, tokenizer_backend="fallback_char_ngram", k1=1.5, b=0.75
    )
    manifest_b = build_bm25_index(
        mini_corpus_path, dir_b, tokenizer_backend="fallback_char_ngram", k1=1.5, b=0.75
    )

    assert manifest_a["index_fingerprint"] == manifest_b["index_fingerprint"]
    assert manifest_a["corpus_sha256"] == compute_file_sha256(mini_corpus_path)
    assert manifest_a["num_provisions"] == len(MINI_PROVISIONS)
    assert manifest_a["bm25"]["status"] == "built"
    assert manifest_a["dense"]["status"] == "not_built"

    # Byte-identical bm25_index.json & provisions_order.json across separate builds
    assert compute_file_sha256(dir_a / "bm25_index.json") == compute_file_sha256(
        dir_b / "bm25_index.json"
    )
    assert (dir_a / "bm25_index.json").read_bytes() == (dir_b / "bm25_index.json").read_bytes()
    assert compute_file_sha256(dir_a / "provisions_order.json") == compute_file_sha256(
        dir_b / "provisions_order.json"
    )

    # Verification passes on intact index
    verify_res = verify_index_manifest(dir_a, mini_corpus_path)
    assert verify_res["valid"] is True
    assert verify_res["corpus_verified"] is True

    # Tampering bm25_index.json must raise ValueError
    bm25_file = dir_a / "bm25_index.json"
    original_bytes = bm25_file.read_bytes()
    bm25_file.write_bytes(original_bytes + b" ")
    with pytest.raises(ValueError):
        verify_index_manifest(dir_a, mini_corpus_path)

    # Restore bm25_index.json and verify corpus tampering raises ValueError
    bm25_file.write_bytes(original_bytes)
    assert verify_index_manifest(dir_a, mini_corpus_path)["valid"] is True

    tampered_corpus = tmp_path / "tampered_corpus.jsonl"
    _write_jsonl(tampered_corpus, MINI_PROVISIONS[:-1])
    with pytest.raises(ValueError):
        verify_index_manifest(dir_a, tampered_corpus)


def test_bm25_save_load_roundtrip_and_deterministic_tie_breaking(tmp_path: Path):
    tokenizer = LegalTokenizer(backend="fallback_char_ngram")
    tied_provisions = [
        {
            "provision_id": "tie_b",
            "law_title": "测试法",
            "chapter_path": "第一章",
            "article_label": "第一条",
            "text": "完全一致的测试文本用于验证同分排序确定性。",
        },
        {
            "provision_id": "tie_a",
            "law_title": "测试法",
            "chapter_path": "第一章",
            "article_label": "第一条",
            "text": "完全一致的测试文本用于验证同分排序确定性。",
        },
    ]
    bm25 = BM25Index(k1=1.5, b=0.75)
    bm25.build(tied_provisions, tokenizer)

    save_path = tmp_path / "tie_bm25.json"
    bm25.save(save_path)
    reloaded = BM25Index.load(save_path)

    q_tokens = tokenizer.tokenize("测试文本")
    res_orig = bm25.search(q_tokens, top_k=2)
    res_loaded = reloaded.search(q_tokens, top_k=2)
    assert res_orig == res_loaded
    assert len(res_loaded) == 2
    assert res_loaded[0][0] == 0 and res_loaded[1][0] == 1
    assert res_loaded[0][1] == pytest.approx(res_loaded[1][1])


# ---------------------------------------------------------------------------
# 3. Dense index checkpoint resume, FAISS/NumPy paths, RRF & weighted fusion
# ---------------------------------------------------------------------------

def test_dense_index_checkpoint_resume_matches_fresh_build(
    tmp_path: Path, mini_corpus_path: Path
):
    fresh_dir = tmp_path / "dense_fresh"
    resumed_dir = tmp_path / "dense_resumed"

    build_bm25_index(mini_corpus_path, fresh_dir, tokenizer_backend="fallback_char_ngram")
    build_dense_index(
        mini_corpus_path,
        fresh_dir,
        model_name="fake/bge-m3-unit",
        batch_size=2,
        chunk_size=2,
        build_faiss=False,
        resume=False,
        encoder=FakeEncoder(),
    )

    build_bm25_index(mini_corpus_path, resumed_dir, tokenizer_backend="fallback_char_ngram")
    failing_enc = FailOnSecondCallEncoder(fail_on_call=2)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        build_dense_index(
            mini_corpus_path,
            resumed_dir,
            model_name="fake/bge-m3-unit",
            batch_size=2,
            chunk_size=2,
            build_faiss=False,
            resume=True,
            encoder=failing_enc,
        )

    ckpt_dir = resumed_dir / "dense_checkpoints"
    assert (ckpt_dir / "checkpoint_state.json").is_file()
    assert len(list(ckpt_dir.glob("chunk_*.npy"))) >= 1

    # Resume from saved checkpoints using a healthy encoder
    resume_enc = FakeEncoder()
    manifest_resumed = build_dense_index(
        mini_corpus_path,
        resumed_dir,
        model_name="fake/bge-m3-unit",
        batch_size=2,
        chunk_size=2,
        build_faiss=False,
        resume=True,
        encoder=resume_enc,
    )
    assert manifest_resumed["dense"]["status"] == "built"
    total_chunks = (len(MINI_PROVISIONS) + 1) // 2  # 5 chunks for 9 provisions at chunk_size=2
    assert resume_enc.encode_calls < total_chunks

    emb_fresh = np.load(fresh_dir / "dense_embeddings.npy")
    emb_resumed = np.load(resumed_dir / "dense_embeddings.npy")
    assert emb_fresh.shape == (len(MINI_PROVISIONS), 12)
    assert np.array_equal(emb_fresh, emb_resumed)
    assert compute_file_sha256(fresh_dir / "dense_embeddings.npy") == compute_file_sha256(
        resumed_dir / "dense_embeddings.npy"
    )
    assert verify_index_manifest(resumed_dir, mini_corpus_path)["valid"] is True


def test_numpy_fallback_and_faiss_search_paths(
    tmp_path: Path, mini_corpus_path: Path
):
    index_dir = tmp_path / "np_vs_faiss"
    build_bm25_index(mini_corpus_path, index_dir, tokenizer_backend="fallback_char_ngram")
    enc = FakeEncoder()
    manifest = build_dense_index(
        mini_corpus_path,
        index_dir,
        model_name=enc.model_name,
        batch_size=4,
        chunk_size=4,
        build_faiss=True,
        resume=False,
        encoder=enc,
    )

    retriever_default = HybridRetriever(
        index_dir=index_dir,
        corpus_path=mini_corpus_path,
        query_encoder=FakeEncoder(),
        verify_manifest=True,
        use_faiss=True,
    )
    retriever_numpy = HybridRetriever(
        index_dir=index_dir,
        corpus_path=mini_corpus_path,
        query_encoder=FakeEncoder(),
        verify_manifest=True,
        use_faiss=False,
    )
    assert retriever_default.has_dense_index is True
    assert retriever_numpy.dense_search_backend == "numpy"

    has_faiss = importlib.util.find_spec("faiss") is not None
    if has_faiss:
        assert manifest["dense"]["faiss_index_built"] is True
        assert retriever_default.dense_search_backend == "faiss"
    else:
        assert manifest["dense"]["faiss_index_built"] is False
        assert retriever_default.dense_search_backend == "numpy"

    q = "机动车交通事故车辆维修费与评估费赔偿"
    res_default = retriever_default.retrieve(q, top_k=4, mode="dense", use_cache=False)
    res_numpy = retriever_numpy.retrieve(q, top_k=4, mode="dense", use_cache=False)
    assert len(res_default) == 4
    assert [r["provision_id"] for r in res_default] == [r["provision_id"] for r in res_numpy]

    # Exact dot-product agreement with stored normalized embeddings
    embeddings = np.load(index_dir / "dense_embeddings.npy")
    q_vec = FakeEncoder().encode([q])[0]
    expected_scores = embeddings @ q_vec
    top_idx = int(np.argmax(expected_scores))
    assert res_numpy[0]["score"] == pytest.approx(float(expected_scores[top_idx]), abs=1e-5)


def test_rrf_weighted_fusion_mode_separation_and_tie_breaking(tmp_path: Path):
    # Strictly separate lexical signal ("专有罕见词甲乙丙丁") and semantic synonym
    # ("semantic_anchor_dense" <-> "语义强锚点" in FakeEncoder):
    # - BM25 ranks:  1=doc_sparse, 2=doc_both (doc_dense & doc_noise have 0 lexical hit)
    # - Dense ranks: 1=doc_dense (~1.0), 2=doc_both (~0.89), 3=doc_noise (~0.32), 4=doc_sparse (~0.0)
    # - RRF (k=60):  doc_both (1/62+1/62=0.03226) > doc_sparse (1/61+1/64=0.03202) > doc_dense (1/61)
    fusion_docs = [
        {
            "provision_id": "doc_sparse",
            "law_title": "测试稀疏法",
            "doc_type": "statute",
            "chapter_path": "第一章",
            "article_label": "第一条",
            "article_num": 1,
            "effective_info": "现行有效",
            "source_relpath": "test/sparse.md",
            "text": "专有罕见词甲乙丙丁 专有罕见词甲乙丙丁 专有罕见词甲乙丙丁 劳动 劳动。",
        },
        {
            "provision_id": "doc_dense",
            "law_title": "测试稠密法",
            "doc_type": "statute",
            "chapter_path": "第一章",
            "article_label": "第二条",
            "article_num": 2,
            "effective_info": "现行有效",
            "source_relpath": "test/dense.md",
            "text": "semantic_anchor_dense semantic_anchor_dense semantic_anchor_dense。",
        },
        {
            "provision_id": "doc_both",
            "law_title": "测试双高法",
            "doc_type": "statute",
            "chapter_path": "第一章",
            "article_label": "第三条",
            "article_num": 3,
            "effective_info": "现行有效",
            "source_relpath": "test/both.md",
            "text": "专有罕见词甲乙丙丁 semantic_anchor_dense semantic_anchor_dense 劳动。",
        },
        {
            "provision_id": "doc_noise",
            "law_title": "无关法",
            "doc_type": "statute",
            "chapter_path": "第一章",
            "article_label": "第四条",
            "article_num": 4,
            "effective_info": "现行有效",
            "source_relpath": "test/noise.md",
            "text": "semantic_anchor_dense 劳动 劳动 劳动。",
        },
    ]
    corpus_path = _write_jsonl(tmp_path / "fusion_corpus.jsonl", fusion_docs)
    index_dir = tmp_path / "fusion_idx"
    build_bm25_index(corpus_path, index_dir, tokenizer_backend="fallback_char_ngram")
    build_dense_index(
        corpus_path,
        index_dir,
        model_name="fake/bge-m3-unit",
        batch_size=4,
        chunk_size=4,
        build_faiss=False,
        resume=False,
        encoder=FakeEncoder(),
    )

    query = "专有罕见词甲乙丙丁 语义强锚点"
    rrf_ret = HybridRetriever(
        index_dir=index_dir,
        corpus_path=corpus_path,
        query_encoder=FakeEncoder(),
        fusion_method="rrf",
        rrf_k=60,
        candidate_pool_k=4,
    )
    bm25_res = rrf_ret.retrieve(query, top_k=3, mode="bm25", use_cache=False)
    dense_res = rrf_ret.retrieve(query, top_k=3, mode="dense", use_cache=False)
    hybrid_rrf = rrf_ret.retrieve(query, top_k=3, mode="hybrid", use_cache=False)

    assert bm25_res[0]["provision_id"] == "doc_sparse"
    assert dense_res[0]["provision_id"] == "doc_dense"
    assert hybrid_rrf[0]["provision_id"] == "doc_both"

    # Verify exact RRF formula for top item
    top = hybrid_rrf[0]
    expected_rrf = (1.0 / (60 + top["bm25_rank"])) + (1.0 / (60 + top["dense_rank"]))
    assert top["score"] == pytest.approx(expected_rrf, rel=1e-5)

    # Weighted fusion: sparse-heavy vs dense-heavy produces distinct top-1
    sparse_heavy = HybridRetriever(
        index_dir=index_dir,
        corpus_path=corpus_path,
        query_encoder=FakeEncoder(),
        fusion_method="weighted",
        alpha_sparse=0.95,
        alpha_dense=0.05,
        candidate_pool_k=4,
    )
    dense_heavy = HybridRetriever(
        index_dir=index_dir,
        corpus_path=corpus_path,
        query_encoder=FakeEncoder(),
        fusion_method="weighted",
        alpha_sparse=0.05,
        alpha_dense=0.95,
        candidate_pool_k=4,
    )
    res_sh = sparse_heavy.retrieve(query, top_k=3, mode="hybrid", use_cache=False)
    res_dh = dense_heavy.retrieve(query, top_k=3, mode="hybrid", use_cache=False)
    assert res_sh[0]["provision_id"] == "doc_sparse"
    assert res_dh[0]["provision_id"] == "doc_dense"

    # Deterministic tie-breaking by (-score, provision_id) when dense & sparse scores tie
    tie_docs = [
        {
            "provision_id": "prov_z",
            "law_title": "等分法",
            "doc_type": "statute",
            "chapter_path": "第一章",
            "article_label": "第一条",
            "article_num": 1,
            "effective_info": "现行有效",
            "source_relpath": "test/tie.md",
            "text": "完全相同法条正文用于等分排序测试。",
        },
        {
            "provision_id": "prov_a",
            "law_title": "等分法",
            "doc_type": "statute",
            "chapter_path": "第一章",
            "article_label": "第一条",
            "article_num": 1,
            "effective_info": "现行有效",
            "source_relpath": "test/tie.md",
            "text": "完全相同法条正文用于等分排序测试。",
        },
    ]
    tie_corpus = _write_jsonl(tmp_path / "tie_corpus.jsonl", tie_docs)
    tie_dir = tmp_path / "tie_idx"
    build_bm25_index(tie_corpus, tie_dir, tokenizer_backend="fallback_char_ngram")
    build_dense_index(
        tie_corpus,
        tie_dir,
        model_name="fake/constant-unit",
        batch_size=2,
        chunk_size=2,
        build_faiss=False,
        resume=False,
        encoder=ConstantEncoder(),
    )
    tie_ret = HybridRetriever(
        index_dir=tie_dir,
        corpus_path=tie_corpus,
        query_encoder=ConstantEncoder(),
        fusion_method="weighted",
        alpha_sparse=0.5,
        alpha_dense=0.5,
    )
    tie_out = tie_ret.retrieve("等分排序测试", top_k=2, mode="hybrid", use_cache=False)
    assert [r["provision_id"] for r in tie_out] == ["prov_a", "prov_z"]
    assert tie_out[0]["score"] == pytest.approx(tie_out[1]["score"])


def test_bm25_only_index_raises_clear_error_for_dense_and_hybrid(
    tmp_path: Path, mini_corpus_path: Path
):
    index_dir = tmp_path / "bm25_only"
    build_bm25_index(mini_corpus_path, index_dir, tokenizer_backend="fallback_char_ngram")

    retriever = HybridRetriever(index_dir=index_dir, corpus_path=mini_corpus_path)
    assert retriever.has_dense_index is False

    bm25_hits = retriever.retrieve("机动车交通事故赔偿", top_k=3, mode="bm25")
    assert len(bm25_hits) == 3

    for bad_mode in ("dense", "hybrid"):
        with pytest.raises(RuntimeError) as exc_info:
            retriever.retrieve("机动车交通事故赔偿", top_k=3, mode=bad_mode)
        msg = str(exc_info.value).lower()
        assert "dense" in msg or "colab" in msg or "bge-m3" in msg


# ---------------------------------------------------------------------------
# 4. Domain API contracts: retrieve_in_trial & retrieve_case_fixed_packet
# ---------------------------------------------------------------------------

def test_domain_api_retrieve_in_trial_and_fixed_packet(
    mini_hybrid_index: tuple[Path, FakeEncoder], mini_corpus_path: Path
):
    index_dir, _ = mini_hybrid_index
    retriever = HybridRetriever(
        index_dir=index_dir,
        corpus_path=mini_corpus_path,
        query_encoder=FakeEncoder(),
    )

    trial_bundle = retriever.retrieve_in_trial(
        "被告驾驶机动车发生交通事故，原告主张车辆维修费与评估费",
        top_k=3,
        mode="hybrid",
    )
    for key in (
        "query",
        "query_hash",
        "mode",
        "fusion_method",
        "top_k",
        "cache_hit",
        "provisions",
        "formatted_evidence",
    ):
        assert key in trial_bundle
    assert trial_bundle["top_k"] == 3
    assert trial_bundle["cache_hit"] is False
    assert len(trial_bundle["provisions"]) == 3
    for item in trial_bundle["provisions"]:
        for req_field in ("provision_id", "law_title", "article_label", "text", "score"):
            assert req_field in item
    assert isinstance(trial_bundle["formatted_evidence"], str)
    assert len(trial_bundle["formatted_evidence"]) > 0
    assert trial_bundle["provisions"][0]["article_label"] in trial_bundle["formatted_evidence"]

    # retrieve_case_fixed_packet(c_0, m_obs, top_k=5) with dict and str m_obs
    m_obs_dict = {
        "plaintiff_claims_summary": "原告主张租赁商铺支付押金4500元未达成一致，请求返还押金。",
        "plaintiff_claims_list": ["返还押金4500元"],
    }
    q_fixed = retriever.format_case_fixed_query("房屋租赁合同纠纷", m_obs_dict)
    assert "房屋租赁合同纠纷" in q_fixed
    assert "押金" in q_fixed

    fixed_1 = retriever.retrieve_case_fixed_packet(
        c_0="房屋租赁合同纠纷",
        m_obs=m_obs_dict,
        top_k=5,
        mode="hybrid",
        use_cache=False,
    )
    fixed_2 = retriever.retrieve_case_fixed_packet(
        c_0="房屋租赁合同纠纷",
        m_obs=m_obs_dict,
        top_k=5,
        mode="hybrid",
        use_cache=False,
    )
    assert len(fixed_1["provisions"]) == 5
    assert [p["provision_id"] for p in fixed_1["provisions"]] == [
        p["provision_id"] for p in fixed_2["provisions"]
    ]
    assert fixed_1["query_hash"] == fixed_2["query_hash"]

    fixed_str = retriever.retrieve_case_fixed_packet(
        c_0="劳动争议",
        m_obs="用人单位未支付劳动报酬并欠缴社会保险费",
        top_k=5,
        mode="hybrid",
    )
    assert len(fixed_str["provisions"]) == 5


# ---------------------------------------------------------------------------
# 5. Exact-input hash cache & persistent reload & JSONL retrieval logging
# ---------------------------------------------------------------------------

def test_exact_hash_cache_persistence_and_jsonl_logging(
    mini_hybrid_index: tuple[Path, FakeEncoder], mini_corpus_path: Path, tmp_path: Path
):
    index_dir, _ = mini_hybrid_index
    cache_path = tmp_path / "query_cache.json"
    log_path = tmp_path / "retrieval_log.jsonl"

    enc1 = FakeEncoder()
    retriever = HybridRetriever(
        index_dir=index_dir,
        corpus_path=mini_corpus_path,
        query_encoder=enc1,
        cache_path=cache_path,
        log_path=log_path,
    )

    q = "租赁合同押金返还与缔约过失"
    b1 = retriever.retrieve_in_trial(q, top_k=3, mode="hybrid")
    b2 = retriever.retrieve_in_trial(q, top_k=3, mode="hybrid")
    b3 = retriever.retrieve_in_trial(q + "。", top_k=3, mode="hybrid")  # minor change -> miss
    b4 = retriever.retrieve_in_trial(q, top_k=5, mode="hybrid")  # different top_k -> miss
    b5 = retriever.retrieve_in_trial(q, top_k=3, mode="bm25")  # different mode -> miss

    assert b1["cache_hit"] is False
    assert b2["cache_hit"] is True
    assert b1["query_hash"] == b2["query_hash"]
    assert b3["cache_hit"] is False and b3["query_hash"] != b1["query_hash"]
    assert b4["cache_hit"] is False and b4["query_hash"] != b1["query_hash"]
    assert b5["cache_hit"] is False and b5["query_hash"] != b1["query_hash"]

    stats = retriever.get_cache_stats()
    assert stats["total_queries"] == 5
    assert stats["cache_hits"] == 1
    assert stats["cache_misses"] == 4
    assert stats["cache_hit_rate"] == pytest.approx(1 / 5)

    # Save persistent cache and reload into fresh retriever with fresh encoder
    retriever.save_cache()
    assert cache_path.is_file()

    enc2 = FakeEncoder()
    reloaded = HybridRetriever(
        index_dir=index_dir,
        corpus_path=mini_corpus_path,
        query_encoder=enc2,
        cache_path=cache_path,
        log_path=log_path,
    )
    b_reloaded = reloaded.retrieve_in_trial(q, top_k=3, mode="hybrid")
    assert b_reloaded["cache_hit"] is True
    assert enc2.encode_calls == 0  # Persistent cache served result without encoding
    assert [p["provision_id"] for p in b_reloaded["provisions"]] == [
        p["provision_id"] for p in b1["provisions"]
    ]

    # Verify JSONL retrieval log entries and logger summary
    assert log_path.is_file()
    log_lines = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(log_lines) == 6
    for entry in log_lines:
        for req in ("query_hash", "mode", "top_k", "cache_hit", "latency_ms", "result_provision_ids"):
            assert req in entry
    log_summary = retriever.export_logs_summary()
    assert log_summary["total_queries"] == 5
    assert log_summary["cache_hits"] == 1


# ---------------------------------------------------------------------------
# 6. Citation normalizer, metrics, smoke evaluator & real-artifact sanity
# ---------------------------------------------------------------------------

def test_citation_normalizer_numerals_prefixes_and_unmapped_taxonomy():
    # Direct numeral & article parsing checks
    assert smoke_mod.parse_article_num("第一千二百零八条") == 1208
    assert smoke_mod.parse_article_num("第五百零九条第一款") == 509
    assert smoke_mod.parse_article_num("第76条") == 76
    assert smoke_mod.parse_article_num("第二十七条第（一）项") == 27
    assert smoke_mod.parse_article_num("总则无条号") is None

    # Prefix normalization preserves 民法典 and strips 中华人民共和国 when matching 道路交通安全法
    corpus_titles = {p["law_title"] for p in MINI_PROVISIONS}
    norm_road, steps_road, _ = smoke_mod.normalize_law_title(
        "《中华人民共和国道路交通安全法》", corpus_titles
    )
    assert norm_road == "道路交通安全法"
    assert len(steps_road) >= 1

    norm_cc, _, _ = smoke_mod.normalize_law_title("《中华人民共和国民法典》", corpus_titles)
    assert norm_cc == "中华人民共和国民法典"

    synthetic_cases = [
        {
            "doc_id": "case_map_1",
            "cause_key": "motor_vehicle_tort",
            "cause_raw": "机动车交通事故责任纠纷",
            "cited_substantive_laws": {
                "items": [
                    {
                        "law_name": "《中华人民共和国民法典》",
                        "articles": ["第一千二百零八条", "第五百零九条第一款"],
                    },
                    {
                        "law_name": "中华人民共和国道路交通安全法",
                        "articles": ["第76条", "第九百九十九条"],
                    },
                    {
                        "law_name": "中华人民共和国合同法",
                        "articles": ["第一百零七条"],
                    },
                    {
                        "law_name": "某未收录单行行政条例",
                        "articles": ["第三条"],
                    },
                    {
                        "law_name": "中华人民共和国民法典",
                        "articles": ["总则无条号"],
                    },
                ]
            },
        }
    ]

    mapping_result = smoke_mod.map_cited_laws_to_provisions(synthetic_cases, MINI_PROVISIONS)
    case_gold = mapping_result["case_gold_provisions"]["case_map_1"]
    assert "civil_code_art_1208" in case_gold
    assert "civil_code_art_0509" in case_gold
    assert "road_safety_art_0076" in case_gold

    reasons = mapping_result["summary"]["reason_counts"]
    assert reasons["mapped_exact"] + reasons["mapped_normalized"] == 3
    assert reasons["unmapped_repealed_or_old_law"] == 1
    assert reasons["unmapped_law_missing_from_corpus"] == 1
    assert reasons["unmapped_article_missing_or_renumbered"] == 1
    assert reasons["unmapped_non_article_or_malformed"] == 1


def test_retrieval_metric_calculation_exact_values():
    # Case 1: 2 gold provisions ranked at positions 1 and 4 -> R@3=0.5, R@5=1.0, MRR=1.0
    m1 = smoke_mod.compute_case_retrieval_metrics(
        ["g1", "x1", "x2", "g2", "x3"], {"g1", "g2"}, raw_target_count=2
    )
    assert m1["evaluable"] is True
    assert m1["recall_at_3"] == pytest.approx(0.5)
    assert m1["recall_at_5"] == pytest.approx(1.0)
    assert m1["mrr"] == pytest.approx(1.0)
    assert m1["hit_at_3"] == 1.0
    assert m1["hit_at_5"] == 1.0

    # Case 2: 1 gold provision ranked at position 5 -> R@3=0.0, R@5=1.0, MRR=0.2
    m2 = smoke_mod.compute_case_retrieval_metrics(
        ["x1", "x2", "x3", "x4", "g3"], {"g3"}, raw_target_count=1
    )
    assert m2["evaluable"] is True
    assert m2["recall_at_3"] == pytest.approx(0.0)
    assert m2["recall_at_5"] == pytest.approx(1.0)
    assert m2["mrr"] == pytest.approx(0.2)
    assert m2["hit_at_3"] == 0.0
    assert m2["hit_at_5"] == 1.0

    # Case 3: 0 mapped gold provisions -> excluded from evaluable macro-average
    m3 = smoke_mod.compute_case_retrieval_metrics(["x1", "x2", "x3"], set(), raw_target_count=1)
    assert m3["evaluable"] is False

    agg = smoke_mod.aggregate_retrieval_metrics(
        [
            {"case_id": "c1", "cause_key": "k1", "cause_raw": "案由1", "metrics": m1},
            {"case_id": "c2", "cause_key": "k2", "cause_raw": "案由2", "metrics": m2},
            {"case_id": "c3", "cause_key": "k2", "cause_raw": "案由2", "metrics": m3},
        ]
    )
    assert agg["total_cases"] == 3
    assert agg["evaluable_cases"] == 2
    assert agg["recall_at_3"] == pytest.approx(0.25)
    assert agg["recall_at_5"] == pytest.approx(1.0)
    assert agg["mrr"] == pytest.approx(0.6)
    assert agg["all_cases_macro"]["recall_at_5"] == pytest.approx(2.0 / 3.0, abs=1e-5)


def test_smoke_evaluation_bm25_only_and_full_hybrid_modes(
    tmp_path: Path, mini_corpus_path: Path
):
    pilot_cases = [
        {
            "doc_id": "pilot_1",
            "cause_key": "motor_vehicle_tort",
            "cause_raw": "机动车交通事故责任纠纷",
            "disputed_issues": [{"issue": "车辆维修费、评估费及合理替代性交通工具费用赔偿"}],
            "party_claims": {
                "plaintiff_claims_summary": "原告主张被告赔偿车辆维修费、评估费、替代性交通费。",
                "plaintiff_claims_list": ["赔偿车辆维修费和评估费"],
            },
            "cited_substantive_laws": {
                "items": [
                    {
                        "law_name": "最高人民法院关于审理道路交通事故损害赔偿案件适用法律若干问题的解释",
                        "articles": ["第十二条"],
                    },
                    {
                        "law_name": "中华人民共和国民法典",
                        "articles": ["第一千二百零八条"],
                    },
                ]
            },
        },
        {
            "doc_id": "pilot_2",
            "cause_key": "lease_contract",
            "cause_raw": "租赁合同纠纷",
            "disputed_issues": [{"issue": "商铺租赁合同押金返还与缔约过失责任"}],
            "party_claims": {
                "plaintiff_claims_summary": "原告支付商铺租赁押金4500元，主张返还押金。",
                "plaintiff_claims_list": ["返还商铺租赁押金4500元"],
            },
            "cited_substantive_laws": {
                "items": [
                    {
                        "law_name": "中华人民共和国民法典",
                        "articles": ["第七百零三条", "第五百条"],
                    }
                ]
            },
        },
        {
            "doc_id": "pilot_unmapped",
            "cause_key": "other",
            "cause_raw": "旧法合同纠纷",
            "disputed_issues": [{"issue": "旧合同法违约金"}],
            "party_claims": {
                "plaintiff_claims_summary": "主张违约金。",
                "plaintiff_claims_list": ["支付违约金"],
            },
            "cited_substantive_laws": {
                "items": [
                    {
                        "law_name": "中华人民共和国合同法",
                        "articles": ["第一百一十四条"],
                    }
                ]
            },
        },
    ]
    pilot_path = _write_jsonl(tmp_path / "mini_pilot.jsonl", pilot_cases)

    # 1) BM25-only index: dense & hybrid must report pending_colab_gpu without crashing
    bm25_dir = tmp_path / "smoke_bm25_idx"
    out_bm25 = tmp_path / "smoke_out_bm25"
    build_bm25_index(mini_corpus_path, bm25_dir, tokenizer_backend="fallback_char_ngram")

    res_bm25 = smoke_mod.run_smoke_evaluation(
        index_dir=bm25_dir,
        corpus_path=mini_corpus_path,
        pilot_cases_path=pilot_path,
        output_dir=out_bm25,
        modes=["bm25", "dense", "hybrid"],
    )
    assert res_bm25["api_calls_made"] == 0
    assert (out_bm25 / "smoke_metrics.json").is_file()
    assert (out_bm25 / "smoke_report.md").is_file()

    assert res_bm25["modes"]["bm25"]["status"] == "completed"
    assert res_bm25["modes"]["dense"]["status"] == "pending_colab_gpu"
    assert res_bm25["modes"]["hybrid"]["status"] == "pending_colab_gpu"

    tf_bm25 = res_bm25["modes"]["bm25"]["trial_focus"]
    assert tf_bm25["evaluable_cases"] == 2
    assert 0.0 <= tf_bm25["recall_at_3"] <= tf_bm25["recall_at_5"] <= 1.0
    assert tf_bm25["recall_at_5"] > 0.0
    assert res_bm25["modes"]["bm25"]["cache_sanity"]["repeat_pass_hit_rate"] == pytest.approx(1.0)

    # 2) Full hybrid index with FakeEncoder: all 3 modes complete cleanly offline
    build_dense_index(
        mini_corpus_path,
        bm25_dir,
        model_name="fake/bge-m3-unit",
        batch_size=4,
        chunk_size=3,
        build_faiss=False,
        resume=False,
        encoder=FakeEncoder(),
    )
    out_full = tmp_path / "smoke_out_full"
    res_full = smoke_mod.run_smoke_evaluation(
        index_dir=bm25_dir,
        corpus_path=mini_corpus_path,
        pilot_cases_path=pilot_path,
        output_dir=out_full,
        modes=["bm25", "dense", "hybrid"],
        query_encoder=FakeEncoder(),
    )
    for m in ("bm25", "dense", "hybrid"):
        assert res_full["modes"][m]["status"] == "completed"
        assert res_full["modes"][m]["cache_sanity"]["repeat_pass_hit_rate"] == pytest.approx(1.0)


def test_real_corpus_sample_and_local_bm25_index_readonly_sanity():
    if not REAL_CORPUS_PATH.is_file():
        pytest.skip("k_norm_provisions.jsonl not present")

    sample_rows = []
    with REAL_CORPUS_PATH.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx >= 20:
                break
            sample_rows.append(json.loads(line))
    assert len(sample_rows) == 20
    for row in sample_rows:
        txt = build_index_text(row)
        assert row["law_title"] in txt
        assert row["article_label"] in txt
        assert row["text"] in txt

    manifest_path = REAL_LOCAL_INDEX_DIR / "index_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Local BM25 index not yet built in experiments/outputs/r001_k_norm_index/index")

    verify_summary = verify_index_manifest(REAL_LOCAL_INDEX_DIR, REAL_CORPUS_PATH)
    assert verify_summary["valid"] is True
    assert verify_summary["corpus_verified"] is True

    retriever = HybridRetriever(
        index_dir=REAL_LOCAL_INDEX_DIR,
        corpus_path=REAL_CORPUS_PATH,
        verify_manifest=True,
    )
    bundle = retriever.retrieve_in_trial(
        "机动车交通事故责任纠纷 车辆维修费 强制保险赔偿",
        top_k=3,
        mode="bm25",
    )
    assert len(bundle["provisions"]) == 3
    assert bundle["cache_hit"] is False
    bundle_repeat = retriever.retrieve_in_trial(
        "机动车交通事故责任纠纷 车辆维修费 强制保险赔偿",
        top_k=3,
        mode="bm25",
    )
    assert bundle_repeat["cache_hit"] is True


# ---------------------------------------------------------------------------
# Stdlib unittest & direct Miniconda `python` runner (zero pytest required)
# ---------------------------------------------------------------------------

class _StdlibMonkeyPatch:
    """Minimal monkeypatch context used by unittest / direct python execution."""

    def __init__(self) -> None:
        self._undo_stack: list[tuple[Any, Any, Any, bool]] = []

    def setitem(self, mapping: Any, name: Any, value: Any) -> None:
        existed = name in mapping
        old_val = mapping[name] if existed else None
        self._undo_stack.append((mapping, name, old_val, existed))
        mapping[name] = value

    def undo(self) -> None:
        while self._undo_stack:
            mapping, name, old_val, existed = self._undo_stack.pop()
            if existed:
                mapping[name] = old_val
            else:
                mapping.pop(name, None)


def _collect_test_functions() -> list[tuple[str, Any]]:
    g = globals()
    return [
        (name, obj)
        for name, obj in g.items()
        if name.startswith("test_") and callable(obj) and getattr(obj, "__module__", None) == __name__
    ]


def _run_test_with_fixtures(test_fn: Any) -> None:
    params = list(inspect.signature(test_fn).parameters.keys())
    mp = _StdlibMonkeyPatch()
    with tempfile.TemporaryDirectory(prefix="knorm_test_") as td:
        tmp_path = Path(td)
        resolved: dict[str, Any] = {}
        try:
            if any(p in params for p in ("tmp_path", "mini_corpus_path", "mini_hybrid_index")):
                resolved["tmp_path"] = tmp_path
            if any(p in params for p in ("mini_corpus_path", "mini_hybrid_index")):
                resolved["mini_corpus_path"] = _make_mini_corpus(tmp_path)
            if "mini_hybrid_index" in params:
                resolved["mini_hybrid_index"] = _make_mini_hybrid_index(
                    tmp_path, resolved["mini_corpus_path"]
                )
            if "monkeypatch" in params:
                resolved["monkeypatch"] = mp
            test_fn(**{p: resolved[p] for p in params})
        finally:
            mp.undo()


def load_tests(
    loader: unittest.TestLoader,
    tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    """Expose all 14 tests to `python -m unittest` without double-collecting under pytest."""
    _ = (loader, tests, pattern)
    attrs: dict[str, Any] = {}
    for name, fn in _collect_test_functions():
        def _make_method(target_fn: Any) -> Any:
            def _method(self: unittest.TestCase) -> None:
                _ = self
                try:
                    _run_test_with_fixtures(target_fn)
                except BaseException as exc:
                    if exc.__class__.__name__ == "Skipped":
                        raise unittest.SkipTest(str(exc)) from exc
                    raise

            _method.__name__ = target_fn.__name__
            return _method

        attrs[name] = _make_method(fn)
    suite_cls = type("KNormRetrievalTestSuite", (unittest.TestCase,), attrs)
    return unittest.defaultTestLoader.loadTestsFromTestCase(suite_cls)


def _run_direct_cli() -> int:
    tests = _collect_test_functions()
    total = len(tests)
    passed = 0
    skipped = 0
    failed = 0
    t0 = time.perf_counter()
    print(f"Python {sys.version.split()[0]} ({sys.executable}) - running {total} tests")
    for idx, (name, fn) in enumerate(tests, 1):
        try:
            _run_test_with_fixtures(fn)
        except unittest.SkipTest as exc:
            skipped += 1
            print(f"[{idx:2d}/{total}] {name} SKIPPED ({exc})")
        except BaseException as exc:
            if exc.__class__.__name__ == "Skipped":
                skipped += 1
                print(f"[{idx:2d}/{total}] {name} SKIPPED ({exc})")
            else:
                failed += 1
                print(f"[{idx:2d}/{total}] {name} FAILED: {type(exc).__name__}: {exc}")
                import traceback
                traceback.print_exc()
        else:
            passed += 1
            print(f"[{idx:2d}/{total}] {name} PASSED")
    elapsed = time.perf_counter() - t0
    print(f"\nSummary: {passed} passed, {failed} failed, {skipped} skipped in {elapsed:.2f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_run_direct_cli())
