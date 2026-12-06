"""Offline unit and contract tests for FMOC-AWR Tasks R002 & R003 pipeline.

All tests run strictly offline (0 external API calls, 0 network, 0 GPU).
Supports execution via all three runners without double-collection:
    python experiments/tests/test_r002_r003_pipeline.py
    python -m unittest experiments/tests/test_r002_r003_pipeline.py -v
    pytest experiments/tests/test_r002_r003_pipeline.py -v
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import re
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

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
            self._undo_stack: list[tuple[str, Any, Any, Any, bool]] = []

        def setitem(self, mapping: Any, name: Any, value: Any) -> None:
            existed = name in mapping
            old_val = mapping[name] if existed else None
            self._undo_stack.append(("item", mapping, name, old_val, existed))
            mapping[name] = value

        def setattr(self, target: Any, name: str, value: Any) -> None:
            existed = hasattr(target, name)
            old_val = getattr(target, name) if existed else None
            self._undo_stack.append(("attr", target, name, old_val, existed))
            setattr(target, name, value)

        def undo(self) -> None:
            while self._undo_stack:
                kind, target, name, old_val, existed = self._undo_stack.pop()
                if kind == "item":
                    if existed:
                        target[name] = old_val
                    else:
                        target.pop(name, None)
                else:
                    if existed:
                        setattr(target, name, old_val)
                    else:
                        delattr(target, name)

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

from canonical.mediation import (  # noqa: E402
    CanonicalMediationPipeline,
    ExactHashCache,
    FactExtractor,
    FrozenAdjudicator,
    LitigantSimulator,
    prompt_hashes,
)
from canonical.schema import (  # noqa: E402
    ATTRIBUTE_ALIAS_MAP,
    CANONICAL_SCHEMA_VERSION,
    CAUSE_ATTRIBUTE_VOCAB,
    CanonicalFact,
    compute_claim_verdict_metrics,
    compute_mfr,
    dedup_propositions,
    extract_json_object,
    match_fact_against_set,
    normalize_fact_value,
    normalize_proposition,
    proposition_key,
    strip_non_factual_tags,
)
from pilot_dataset import build_r002_pilot50 as r002_mod  # noqa: E402
from pilot_dataset.provenance_filter import (  # noqa: E402
    audit_provenance_cleanliness,
    scrub_minor_c0_leaks,
)
import audit_r003 as r003_mod  # noqa: E402
from retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from retrieval.k_norm_index import build_bm25_index, build_dense_index  # noqa: E402


SIX_CAUSES: tuple[str, ...] = (
    "private_lending",
    "sales_contract",
    "labor_dispute",
    "lease_contract",
    "motor_vehicle_tort",
    "suretyship_guarantee",
)

REAL_FROZEN_50_PATH = (
    PROJECT_ROOT / "experiments" / "outputs" / "m0_pilot_audit" / "m0_pilot_50_candidates.jsonl"
)
REAL_R002_DIR = PROJECT_ROOT / "experiments" / "outputs" / "r002_pilot50"
REAL_R003_DIR = PROJECT_ROOT / "experiments" / "outputs" / "r003_gate_m0"


# ---------------------------------------------------------------------------
# Offline synthetic fixtures & Spy MockLLMClient (0 API, 0 network, 0 GPU)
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
        "text": "当事人应当按照约定全面履行自己的义务。租赁合同、买卖合同与借款合同当事人均应遵循诚信履行义务。",
    },
    {
        "provision_id": "civil_code_art_0667",
        "law_title": "中华人民共和国民法典",
        "doc_type": "statute",
        "chapter_path": "第三编 合同 > 第二分编 典型合同 > 第十二章 借款合同",
        "article_label": "第六百六十七条",
        "article_num": 667,
        "effective_info": "施行：2021-01-01",
        "source_relpath": "民法典/合同编.md",
        "text": "借款合同是借款人向贷款人借款，到期返还借款并支付利息的合同。",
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


class OfflineFakeEncoder:
    """Deterministic lightweight synthetic encoder for mock Hybrid R001 index."""

    CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
        ("租赁", "出租", "承租", "租金", "商铺", "押金"),
        ("借款", "贷款", "本金", "利息", "归还"),
        ("交通", "机动车", "碰撞", "车损", "事故", "保险"),
        ("劳动", "用人单位", "报酬", "社会保险", "解除"),
        ("合同", "诚信", "履行", "违约", "过失"),
    )

    def __init__(self, model_name: str = "fake/bge-m3-r002-unit", dim: int = 8) -> None:
        self.model_name = model_name
        self.model_revision = "unit-rev-1"
        self.vector_dim = dim
        self.max_length = 512
        self.encode_calls = 0

    def encode(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        _ = batch_size
        self.encode_calls += 1
        rows = np.zeros((len(texts), self.vector_dim), dtype=np.float32)
        for idx, text in enumerate(texts):
            vec = np.zeros(self.vector_dim, dtype=np.float32)
            for dim_idx, kws in enumerate(self.CONCEPT_GROUPS):
                vec[dim_idx] = float(sum(text.count(k) for k in kws))
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            for j in range(len(self.CONCEPT_GROUPS), self.vector_dim):
                vec[j] = (digest[j] / 255.0) * 0.05
            norm = float(np.linalg.norm(vec))
            rows[idx] = vec / norm if norm > 0.0 else np.eye(1, self.vector_dim, dtype=np.float32)[0]
        return rows


class SpyMockLLMClient:
    """Offline spy LLMClient capturing every prompt, role, and call count."""

    def __init__(
        self,
        handler: Callable[[str, list[dict[str, str]], int], str | dict[str, Any]] | None = None,
        *,
        fail_roles: set[str] | None = None,
    ) -> None:
        self.handler = handler
        self.fail_roles = set(fail_roles or set())
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        max_output_tokens: int = 1200,
    ) -> dict[str, Any]:
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        call_rec = {
            "call_index": len(self.calls),
            "role": role,
            "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
            "prompt_text": prompt_text,
            "max_output_tokens": max_output_tokens,
        }
        self.calls.append(call_rec)
        if role in self.fail_roles:
            raise RuntimeError(f"Simulated provider timeout on role={role}")
        if self.handler is None:
            payload: str | dict[str, Any] = "{}"
        else:
            payload = self.handler(role, messages, max_output_tokens)
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return {
            "text": text,
            "role": role,
            "provider": "mock_offline",
            "requested_model": f"mock-{role}",
            "response_model": f"mock-{role}-v1",
            "completion_id": f"mock-cmp-{len(self.calls)}",
            "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
        }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _build_mini_bm25_index(tmp_path: Path) -> tuple[Path, Path]:
    corpus_path = _write_jsonl(tmp_path / "mini_k_norm.jsonl", MINI_PROVISIONS)
    index_dir = tmp_path / "mini_r001_index"
    build_bm25_index(corpus_path, index_dir, tokenizer_backend="fallback_char_ngram")
    return corpus_path, index_dir


# ---------------------------------------------------------------------------
# Test 1: Canonical 4-tuple normalization
# ---------------------------------------------------------------------------

def test_01_canonical_4tuple_normalization():
    assert CANONICAL_SCHEMA_VERSION == "1.0.0"

    # Closed cause vocabulary covers all 6 civil causes + general
    for cause in SIX_CAUSES:
        assert cause in CAUSE_ATTRIBUTE_VOCAB
        assert len(CAUSE_ATTRIBUTE_VOCAB[cause]) >= 10
    assert "general" in CAUSE_ATTRIBUTE_VOCAB
    assert len(ATTRIBUTE_ALIAS_MAP) > 0

    # Dates: Chinese, ISO, dot/slash, year-month, Chinese numerals
    assert normalize_fact_value("2021年2月19日") == "DATE:2021-02-19"
    assert normalize_fact_value("2021.02.19") == "DATE:2021-02-19"
    assert normalize_fact_value("2021/2/19") == "DATE:2021-02-19"
    assert normalize_fact_value("2021-02-19") == "DATE:2021-02-19"
    assert normalize_fact_value("二〇二一年二月十九日") == "DATE:2021-02-19"
    assert normalize_fact_value("2021年2月") == "DATE:2021-02"

    # Currency / RMB amounts
    assert normalize_fact_value("4500元") == "RMB:4500"
    assert normalize_fact_value("4,500.00元") == "RMB:4500"
    assert normalize_fact_value("0.45万元") == "RMB:4500"
    assert normalize_fact_value("四千五百元") == "RMB:4500"
    assert normalize_fact_value("人民币4500元") == "RMB:4500"
    assert normalize_fact_value("1.5万元") == "RMB:15000"

    # Percentages & rates
    assert normalize_fact_value("50%") == "PCT:50"
    assert normalize_fact_value("年利率12%") == "PCT:12"
    assert normalize_fact_value("百分之十") == "PCT:10"

    # Durations
    assert normalize_fact_value("15天") == "DAYS:15"
    assert normalize_fact_value("3个月") == "MONTHS:3"
    assert normalize_fact_value("2年") == "YEARS:2"

    # Booleans
    for truthy in ("是", "有", "存在", "已支付", "已签订", "true", "yes"):
        assert normalize_fact_value(truthy) == "BOOL:true"
    for falsy in ("否", "无", "不存在", "未支付", "未签订", "false", "no"):
        assert normalize_fact_value(falsy) == "BOOL:false"

    # Fault ratios & guarantee modes
    assert normalize_fact_value("主要责任") == "FAULT:major"
    assert normalize_fact_value("主责") == "FAULT:major"
    assert normalize_fact_value("次要责任") == "FAULT:minor"
    assert normalize_fact_value("同等责任") == "FAULT:equal"
    assert normalize_fact_value("全部责任") == "FAULT:full"
    assert normalize_fact_value("无责") == "FAULT:none"
    assert normalize_fact_value("一般保证") == "MODE:general_guarantee"
    assert normalize_fact_value("连带责任保证") == "MODE:joint_guarantee"

    # Party role aliases + cause-attribute aliases + strict 4-tuple output
    raw_prop_a = {
        "party_role": "原告",
        "fact_attribute": "押金金额",
        "normalized_value": "0.45万元",
        "polarity": "确认",
        "verbatim_quote": "原告于2021年2月19日转账4500元作为押金",
    }
    raw_prop_b = {
        "party_role": "plaintiff",
        "fact_attribute": "deposit_amount",
        "normalized_value": "四千五百元",
        "polarity": "affirmed",
    }
    norm_a = normalize_proposition(raw_prop_a, cause_key="lease_contract")
    norm_b = normalize_proposition(raw_prop_b, cause_key="lease_contract")
    assert set(norm_a.keys()) == {"party_role", "fact_attribute", "normalized_value", "polarity"}
    assert "verbatim_quote" not in norm_a
    assert norm_a == norm_b
    assert norm_a == {
        "party_role": "plaintiff",
        "fact_attribute": "deposit_amount",
        "normalized_value": "RMB:4500",
        "polarity": "affirmed",
    }

    # Additional party roles
    assert normalize_proposition(
        {"party_role": "保险公司", "fact_attribute": "compulsory_insurance_coverage", "normalized_value": "是", "polarity": "affirmed"},
        cause_key="motor_vehicle_tort",
    )["party_role"] == "insurer"
    assert normalize_proposition(
        {"party_role": "保证人", "fact_attribute": "guarantee_mode", "normalized_value": "连带责任保证", "polarity": "affirmed"},
        cause_key="suretyship_guarantee",
    )["party_role"] == "guarantor"

    # CanonicalFact dataclass/dict serialization consistency
    cf = CanonicalFact(**norm_a)
    assert proposition_key(cf.to_dict() if hasattr(cf, "to_dict") else norm_a) == (
        "plaintiff",
        "deposit_amount",
        "RMB:4500",
        "affirmed",
    )


# ---------------------------------------------------------------------------
# Test 2: Stage-2 deterministic dedup_propositions
# ---------------------------------------------------------------------------

def test_02_stage2_dedup_propositions():
    f0 = [
        {
            "party_role": "原告",
            "fact_attribute": "deposit_amount",
            "normalized_value": "4500元",
            "polarity": "affirmed",
        },
        {
            "party_role": "双方",
            "fact_attribute": "contract_effective_date",
            "normalized_value": "2021年2月19日",
            "polarity": "affirmed",
        },
    ]
    # Contains: exact & paraphrased re-elicitations of f0, internal duplicates, and 2 genuinely new facts
    f_raw = [
        {
            "party_role": "plaintiff",
            "fact_attribute": "deposit_amount",
            "normalized_value": "0.45万元",  # paraphrase of f0
            "polarity": "affirmed",
        },
        {
            "party_role": "原告",
            "fact_attribute": "deposit_amount",
            "normalized_value": "四千五百元",  # second paraphrase of f0
            "polarity": "affirmed",
        },
        {
            "party_role": "plaintiff",
            "fact_attribute": "lease_termination_notice",
            "normalized_value": "2021年2月21日",
            "polarity": "affirmed",
        },
        {
            "party_role": "被告",
            "fact_attribute": "written_contract",
            "normalized_value": "已签订",
            "polarity": "affirmed",
        },
        {
            "party_role": "plaintiff",
            "fact_attribute": "lease_termination_notice",
            "normalized_value": "2021.02.21",  # internal duplicate of new fact
            "polarity": "affirmed",
        },
        {
            "party_role": "mutual",
            "fact_attribute": "contract_effective_date",
            "normalized_value": "2021/2/19",  # paraphrase of f0
            "polarity": "affirmed",
        },
    ]

    f_new_1, stats_1 = dedup_propositions(f_raw, f0, cause_key="lease_contract")
    f_new_2, stats_2 = dedup_propositions(list(reversed(f_raw)), f0, cause_key="lease_contract")

    # Canonical sort order invariance regardless of input order
    assert f_new_1 == f_new_2
    assert len(f_new_1) == 2
    keys_1 = [proposition_key(p) for p in f_new_1]
    assert keys_1 == sorted(keys_1)

    # Zero amplification from re-eliciting initial facts
    f0_keys = {proposition_key(normalize_proposition(p, cause_key="lease_contract")) for p in f0}
    assert f0_keys.isdisjoint(set(keys_1))
    assert ("defendant", "written_contract", "BOOL:true", "affirmed") in keys_1
    assert ("plaintiff", "lease_termination_notice", "DATE:2021-02-21", "affirmed") in keys_1

    # Dedup stats accounting
    assert stats_1["raw_count"] == 6
    assert stats_1["kept_count"] == 2
    assert stats_1["f0_dups_removed"] >= 2
    assert stats_1["internal_dups_removed"] >= 1
    assert stats_1["kept_count"] == stats_2["kept_count"]

    # Re-eliciting ONLY f0 yields empty f_new (0 amplification)
    only_f0_reelicited, stats_zero = dedup_propositions(
        [
            {"party_role": "plaintiff", "fact_attribute": "deposit_amount", "normalized_value": "四千五百元", "polarity": "affirmed"},
            {"party_role": "plaintiff", "fact_attribute": "deposit_amount", "normalized_value": "4,500.00元", "polarity": "affirmed"},
        ],
        f0,
        cause_key="lease_contract",
    )
    assert only_f0_reelicited == []
    assert stats_zero["kept_count"] == 0


# ---------------------------------------------------------------------------
# Test 3: Information wall (strip_non_factual_tags & FactExtractor)
# ---------------------------------------------------------------------------

def test_03_information_wall_stripper_and_extractor():
    secret_think = "SECRET_THINK_CHAIN_XYZ"
    secret_retrieve = "SECRET_QUERY_ART_500"
    secret_evidence = "SECRET_EVIDENCE_CIVIL_CODE_500"
    secret_f0 = "SECRET_F0_SENTINEL"
    secret_hidden = "SECRET_HIDDEN_FACT_SENTINEL"
    secret_ystar = "SECRET_Y_STAR_DISMISSED"

    dirty_turns = [
        {
            "role": "judge_ask",
            "text": (
                f"<think>{secret_think}\nmultiline reasoning</think>\n"
                f"<retrieve>{secret_retrieve}</retrieve>\n"
                f"<evidence>{secret_evidence}</evidence>\n"
                "<ask>请问您2月21日是否通过微信通知对方不再租赁该商铺？</ask>"
            ),
            "f0": [{"fact": secret_f0}],
            "hidden_facts": [{"fact": secret_hidden}],
            "y_star": secret_ystar,
            "evidence": secret_evidence,
        },
        {
            "role": "litigant",
            "text": "<litigant>是的，我在2021年2月21日发微信告诉被告家里不同意交房租，我不租了。</litigant>",
            "hidden_facts": secret_hidden,
            "y_star": secret_ystar,
        },
    ]

    cleaned = strip_non_factual_tags(dirty_turns)
    assert len(cleaned) == 2
    for turn in cleaned:
        assert set(turn.keys()) == {"role", "text"}
        assert turn["role"] in {"judge_ask", "litigant"}
        for forbidden in (
            "<think>",
            "</think>",
            "<retrieve>",
            "</retrieve>",
            "<evidence>",
            "</evidence>",
            secret_think,
            secret_retrieve,
            secret_evidence,
            secret_f0,
            secret_hidden,
            secret_ystar,
        ):
            assert forbidden not in turn["text"]

    # Spy LLMClient verifies FactExtractor prompt obeys HARD INFORMATION WALL
    spy = SpyMockLLMClient(
        handler=lambda _role, _msgs, _tok: {
            "propositions": [
                {
                    "party_role": "原告",
                    "fact_attribute": "lease_termination_notice",
                    "normalized_value": "2021年2月21日",
                    "polarity": "affirmed",
                    "verbatim_quote": "我在2021年2月21日发微信告诉被告家里不同意交房租，我不租了",
                }
            ]
        }
    )
    extractor = FactExtractor(client=spy)

    # Verify FactExtractor.extract signature does NOT accept f0 / hidden_facts / y_star
    sig_params = set(inspect.signature(extractor.extract).parameters.keys())
    assert sig_params.isdisjoint({"f0", "hidden_facts", "y_star", "gold_verdict", "e_fixed"})

    f_raw, audit_record = extractor.extract(dirty_turns, cause_key="lease_contract")
    assert len(spy.calls) == 1
    sent_prompt = spy.calls[0]["prompt_text"]
    for forbidden in (
        secret_think,
        secret_retrieve,
        secret_evidence,
        secret_f0,
        secret_hidden,
        secret_ystar,
        "<think>",
        "<retrieve>",
        "<evidence>",
    ):
        assert forbidden not in sent_prompt

    assert len(f_raw) == 1
    assert f_raw[0] == {
        "party_role": "plaintiff",
        "fact_attribute": "lease_termination_notice",
        "normalized_value": "DATE:2021-02-21",
        "polarity": "affirmed",
    }
    assert "verbatim_quote" not in f_raw[0]
    assert audit_record["cache_hit"] is False
    assert "verbatim_quotes" in audit_record
    assert len(audit_record["verbatim_quotes"]) == 1


# ---------------------------------------------------------------------------
# Test 4: CanonicalMediationPipeline quote isolation
# ---------------------------------------------------------------------------

def test_04_canonical_mediation_pipeline_quote_isolation():
    unique_quote = "独一无二的当事人原话_QUOTE_9981_我2月21日明确说了不租"
    spy = SpyMockLLMClient(
        handler=lambda _role, _msgs, _tok: {
            "propositions": [
                {
                    "party_role": "plaintiff",
                    "fact_attribute": "deposit_amount",
                    "normalized_value": "四千五百元",  # duplicates f0
                    "polarity": "affirmed",
                    "verbatim_quote": "我之前交了四千五百元押金",
                },
                {
                    "party_role": "plaintiff",
                    "fact_attribute": "lease_termination_notice",
                    "normalized_value": "2021年2月21日",
                    "polarity": "affirmed",
                    "verbatim_quote": unique_quote,
                },
            ]
        }
    )
    pipeline = CanonicalMediationPipeline(extractor=FactExtractor(client=spy))
    dialogue = [
        {"role": "judge_ask", "text": "您何时通知不再租赁的？"},
        {"role": "litigant", "text": f"我之前交了四千五百元押金，{unique_quote}。"},
    ]
    f0 = [
        {
            "party_role": "plaintiff",
            "fact_attribute": "deposit_amount",
            "normalized_value": "RMB:4500",
            "polarity": "affirmed",
        }
    ]

    result = pipeline.canonicalize(dialogue, f0, cause_key="lease_contract")
    f_new = result["f_new"]
    audit_record = result["audit_record"]

    assert len(f_new) == 1
    assert set(f_new[0].keys()) == {"party_role", "fact_attribute", "normalized_value", "polarity"}
    assert unique_quote not in json.dumps(f_new, ensure_ascii=False)
    assert "verbatim_quote" not in json.dumps(f_new, ensure_ascii=False)
    # Quote MUST be preserved in audit_record for provenance/grounding audit
    assert unique_quote in json.dumps(audit_record, ensure_ascii=False)
    assert result["dedup_stats"]["f0_dups_removed"] == 1
    assert result["dedup_stats"]["kept_count"] == 1


# ---------------------------------------------------------------------------
# Test 5: LitigantSimulator exact-hash caching & scope disclosure parsing
# ---------------------------------------------------------------------------

def test_05_litigant_simulator_cache_and_scope_parsing(tmp_path: Path):
    spy = SpyMockLLMClient(
        handler=lambda _role, msgs, _tok: {
            "litigant_reply": (
                "是的，我在2月21日给房东发了微信说不租了。"
                if "房东不租了" in msgs[-1]["content"]
                else "关于房屋面积我不太清楚其他细节。"
            ),
            "disclosed_fact_ids": ["F1"] if "房东不租了" in msgs[-1]["content"] else [],
            "in_scope_reasoning": "问题直接询问微信解约通知，命中F1。"
            if "房东不租了" in msgs[-1]["content"]
            else "问题未触及隐藏事实。",
        }
    )
    cache_file = tmp_path / "sim_cache.jsonl"
    sim = LitigantSimulator(client=spy, cache=ExactHashCache(cache_file))

    case_record = {
        "doc_id": "case_sim_01",
        "cause_key": "lease_contract",
        "c0_brief": "原告主张返还商铺租赁押金4500元，被告拒绝返还。",
        "hidden_facts": [
            {
                "fact_id": "F1",
                "description": "原告于2021年2月21日微信通知被告不再租赁",
                "proposition": {
                    "party_role": "plaintiff",
                    "fact_attribute": "lease_termination_notice",
                    "normalized_value": "DATE:2021-02-21",
                    "polarity": "affirmed",
                },
            },
            {
                "fact_id": "F2",
                "description": "被告此前为原告空置商铺产生租金损失",
                "proposition": {
                    "party_role": "defendant",
                    "fact_attribute": "other_material_fact",
                    "normalized_value": "BOOL:true",
                    "polarity": "affirmed",
                },
            },
        ],
    }

    q1 = "您后来有没有通过微信通知房东不租了？"
    r1 = sim.respond(case_record, [], q1)
    assert r1["cache_hit"] is False
    assert r1["disclosed_fact_ids"] == ["F1"]
    assert "2月21日" in r1["litigant_reply"]
    assert len(spy.calls) == 1

    # Repeat exact same inputs -> cache hit, 0 extra LLM calls
    r1_repeat = sim.respond(case_record, [], q1)
    assert r1_repeat["cache_hit"] is True
    assert r1_repeat["input_hash"] == r1["input_hash"]
    assert r1_repeat["litigant_reply"] == r1["litigant_reply"]
    assert r1_repeat["disclosed_fact_ids"] == ["F1"]
    assert len(spy.calls) == 1

    # Slightly changed question -> cache miss, LLM called again
    q2 = "商铺的门面朝向和装修风格是怎样的？"
    r2 = sim.respond(case_record, [], q2)
    assert r2["cache_hit"] is False
    assert r2["input_hash"] != r1["input_hash"]
    assert r2["disclosed_fact_ids"] == []
    assert len(spy.calls) == 2

    # Reload cache from disk in a fresh simulator instance -> still hits cache with 0 LLM calls
    spy_fresh = SpyMockLLMClient()
    sim_reloaded = LitigantSimulator(client=spy_fresh, cache=ExactHashCache(cache_file))
    r1_reloaded = sim_reloaded.respond(case_record, [], q1)
    assert r1_reloaded["cache_hit"] is True
    assert r1_reloaded["litigant_reply"] == r1["litigant_reply"]
    assert len(spy_fresh.calls) == 0


# ---------------------------------------------------------------------------
# Test 6: FrozenAdjudicator modes, cache, and fallback role logging
# ---------------------------------------------------------------------------

def test_06_frozen_adjudicator_modes_cache_and_fallback(tmp_path: Path):
    f0 = [
        {
            "party_role": "plaintiff",
            "fact_attribute": "deposit_amount",
            "normalized_value": "RMB:4500",
            "polarity": "affirmed",
        }
    ]
    f_new = [
        {
            "party_role": "plaintiff",
            "fact_attribute": "lease_termination_notice",
            "normalized_value": "DATE:2021-02-21",
            "polarity": "affirmed",
        }
    ]
    e_fixed = [
        {
            "provision_id": "civil_code_art_0500",
            "law_title": "中华人民共和国民法典",
            "article_label": "第五百条",
            "text": "当事人在订立合同过程中有违背诚信原则的行为，造成对方损失的，应当承担赔偿责任。",
        }
    ]
    m_obs = {
        "cause_key": "lease_contract",
        "cause_raw": "租赁合同纠纷",
        "plaintiff_claims_list": ["判令被告返还原告押金4500元"],
    }
    raw_dialogue_secret = "RAW_DIALOGUE_TRANSCRIPT_SHOULD_NOT_APPEAR_IN_CANONICAL_MODE"
    raw_h_fact = [
        {
            "role": "judge_ask",
            "text": "<think>HIDDEN_THINK_LEAK</think><evidence>MID_TRIAL_EVIDENCE_LEAK</evidence>请问是否反悔？",
        },
        {
            "role": "litigant",
            "text": f"{raw_dialogue_secret}：我发微信说不租了。",
        },
    ]

    def _adj_handler(_role: str, _msgs: list[dict[str, str]], _tok: int) -> dict[str, Any]:
        return {
            "overall_outcome": "dismissed",
            "claim_verdicts": [
                {"claim_index": 0, "claim_text": "判令被告返还原告押金4500元", "outcome": "dismissed"}
            ],
            "rationale": "原告单方反悔违背诚信原则。",
        }

    spy = SpyMockLLMClient(handler=_adj_handler)
    cache = ExactHashCache(tmp_path / "adj_cache.jsonl")
    adj = FrozenAdjudicator(client=spy, role="judge", fallback_role="simulator_heldout", cache=cache)

    # 1. mode="canonical": sends ONLY (F_0, F_new, E_fixed, m_obs), zero dialogue text!
    res_can = adj.adjudicate(f0, f_new, e_fixed, m_obs, mode="canonical", raw_h_fact=raw_h_fact)
    assert res_can["overall_outcome"] == "dismissed"
    assert res_can["cache_hit"] is False
    assert res_can["fallback_used"] is False
    assert len(spy.calls) == 1
    can_prompt = spy.calls[0]["prompt_text"]
    assert "RMB:4500" in can_prompt
    assert "DATE:2021-02-21" in can_prompt
    assert "第五百条" in can_prompt
    assert raw_dialogue_secret not in can_prompt
    assert "HIDDEN_THINK_LEAK" not in can_prompt
    assert "MID_TRIAL_EVIDENCE_LEAK" not in can_prompt

    # Exact-hash cache hit on repeat
    res_can_2 = adj.adjudicate(f0, f_new, e_fixed, m_obs, mode="canonical", raw_h_fact=raw_h_fact)
    assert res_can_2["cache_hit"] is True
    assert res_can_2["input_hash"] == res_can["input_hash"]
    assert len(spy.calls) == 1

    # 2. mode="raw_h_fact": sends stripped dialogue + identical E_fixed (tags stripped!)
    res_raw = adj.adjudicate(f0, f_new, e_fixed, m_obs, mode="raw_h_fact", raw_h_fact=raw_h_fact)
    assert res_raw["overall_outcome"] == "dismissed"
    assert res_raw["cache_hit"] is False
    assert len(spy.calls) == 2
    raw_prompt = spy.calls[1]["prompt_text"]
    assert raw_dialogue_secret in raw_prompt
    assert "第五百条" in raw_prompt
    assert "HIDDEN_THINK_LEAK" not in raw_prompt
    assert "MID_TRIAL_EVIDENCE_LEAK" not in raw_prompt

    # 3. Fallback role logging when primary role fails
    spy_fail = SpyMockLLMClient(handler=_adj_handler, fail_roles={"judge"})
    adj_fallback = FrozenAdjudicator(
        client=spy_fail,
        role="judge",
        fallback_role="simulator_heldout",
    )
    res_fb = adj_fallback.adjudicate(f0, f_new, e_fixed, m_obs, mode="canonical")
    assert res_fb["overall_outcome"] == "dismissed"
    assert res_fb["fallback_used"] is True
    assert [c["role"] for c in spy_fail.calls] == ["judge", "simulator_heldout"]


# ---------------------------------------------------------------------------
# Test 7: compute_mfr & compute_claim_verdict_metrics exact math
# ---------------------------------------------------------------------------

def test_07_mfr_and_claim_verdict_metrics():
    hidden_facts = [
        {
            "fact_id": "F1",
            "proposition": {
                "party_role": "plaintiff",
                "fact_attribute": "deposit_amount",
                "normalized_value": "RMB:4500",
                "polarity": "affirmed",
            },
        },
        {
            "fact_id": "F2",
            "proposition": {
                "party_role": "plaintiff",
                "fact_attribute": "lease_termination_notice",
                "normalized_value": "DATE:2021-02-21",
                "polarity": "affirmed",
            },
        },
        {
            "fact_id": "F3",
            "proposition": {
                "party_role": "defendant",
                "fact_attribute": "written_contract",
                "normalized_value": "BOOL:true",
                "polarity": "affirmed",
            },
        },
        {
            "fact_id": "F4",
            "proposition": {
                "party_role": "defendant",
                "fact_attribute": "rent_arrears",
                "normalized_value": "RMB:9000",
                "polarity": "denied",
            },
        },
    ]

    # Duplicate matches of F1 (three times with paraphrased formats) + F2 once -> counts at most once (2/4 = 0.5)
    f0: list[dict[str, Any]] = []
    f_new = [
        {"party_role": "plaintiff", "fact_attribute": "deposit_amount", "normalized_value": "4500元", "polarity": "affirmed"},
        {"party_role": "原告", "fact_attribute": "deposit_amount", "normalized_value": "0.45万元", "polarity": "affirmed"},
        {"party_role": "plaintiff", "fact_attribute": "deposit_amount", "normalized_value": "四千五百元", "polarity": "affirmed"},
        {"party_role": "plaintiff", "fact_attribute": "lease_termination_notice", "normalized_value": "2021.02.21", "polarity": "affirmed"},
    ]
    assert match_fact_against_set(hidden_facts[0], f_new, cause_key="lease_contract") is True
    assert match_fact_against_set(hidden_facts[3], f_new, cause_key="lease_contract") is False

    mfr = compute_mfr(f0, f_new, hidden_facts, cause_key="lease_contract")
    assert mfr["matched_count"] == 2
    assert mfr["total_hidden_facts"] == 4
    assert mfr["mfr"] == pytest.approx(0.5)

    # Exact Macro-F1 math across {"supported", "partially_supported", "dismissed"}
    gold = ["supported", "supported", "partially_supported", "dismissed", "dismissed", "dismissed"]
    pred = ["supported", "dismissed", "partially_supported", "dismissed", "dismissed", "supported"]
    # Hand calculation:
    # supported: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    # partially_supported: TP=1, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
    # dismissed: TP=2, FP=1, FN=1 -> P=2/3, R=2/3, F1=2/3
    # accuracy = 4/6 = 2/3; macro_f1 = (0.5 + 1.0 + 2/3) / 3 = 13/18
    metrics = compute_claim_verdict_metrics(pred, gold)
    assert metrics["accuracy"] == pytest.approx(4.0 / 6.0)
    assert metrics["macro_f1"] == pytest.approx((0.5 + 1.0 + 2.0 / 3.0) / 3.0)

    # Perfect prediction -> 1.0 accuracy and 1.0 macro-F1
    perfect = compute_claim_verdict_metrics(gold, gold)
    assert perfect["accuracy"] == pytest.approx(1.0)
    assert perfect["macro_f1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Test 8: audit_provenance_cleanliness (provenance_filter.py)
# ---------------------------------------------------------------------------

def test_08_provenance_filter_cleanliness_audit():
    raw_judgment = (
        "原告于2021年2月19日通过微信向被告支付商铺租赁押金4500元。"
        "2021年2月21日原告发微信明确告知被告不再承租涉案商铺。"
        "被告为原告保留商铺导致空置损失。"
    )
    f0_clean = [
        {
            "party_role": "plaintiff",
            "fact_attribute": "deposit_amount",
            "normalized_value": "RMB:4500",
            "polarity": "affirmed",
        }
    ]
    hidden_clean = [
        {
            "fact_id": "F1",
            "description": "原告于2021年2月21日发微信单方通知被告不再承租商铺",
            "proposition": {
                "party_role": "plaintiff",
                "fact_attribute": "lease_termination_notice",
                "normalized_value": "DATE:2021-02-21",
                "polarity": "affirmed",
            },
            "doctrine_trigger": "民法典第五百条缔约过失违背诚信原则",
            "verbatim_quote": "2021年2月21日原告发微信明确告知被告不再承租涉案商铺",
            "leak_guard_phrases": ["2021年2月21日", "不再承租涉案商铺"],
        },
        {
            "fact_id": "F2",
            "description": "被告因保留商铺产生空置损失",
            "proposition": {
                "party_role": "defendant",
                "fact_attribute": "other_material_fact",
                "normalized_value": "BOOL:true",
                "polarity": "affirmed",
            },
            "doctrine_trigger": "缔约过失实际信赖利益损失要件",
            "verbatim_quote": "被告为原告保留商铺导致空置损失",
            "leak_guard_phrases": ["保留商铺导致空置损失"],
        },
    ]
    verdicts_clean = [
        {"claim_index": 0, "claim_text": "返还押金4500元", "outcome": "dismissed"}
    ]
    c0_clean = (
        "原告起诉称，2021年2月初其拟承租被告商铺并支付了4500元押金，后双方未能继续履行，"
        "请求判令被告返还押金4500元。被告辩称应按约定处理，不同意退还押金。"
    )

    # Clean case passes
    res_clean = audit_provenance_cleanliness(
        c0_clean, f0_clean, hidden_clean, verdicts_clean, raw_judgment_text=raw_judgment
    )
    assert res_clean["clean"] is True
    assert res_clean["violations"] == []
    assert res_clean["hidden_fact_count"] == 2
    assert res_clean["grounding_rate"] == pytest.approx(1.0)

    # 1. Court conclusion leak
    res_court = audit_provenance_cleanliness(
        c0_clean + "本院认为原告违约，判决如下：予以驳回。",
        f0_clean,
        hidden_clean,
        verdicts_clean,
        raw_judgment_text=raw_judgment,
    )
    assert res_court["clean"] is False
    assert any("court" in json.dumps(v, ensure_ascii=False).lower() or "本院认为" in json.dumps(v, ensure_ascii=False) for v in res_court["violations"])

    # 2. Statutory leak
    res_statute = audit_provenance_cleanliness(
        c0_clean + "依照《中华人民共和国民法典》第五百条规定处理。",
        f0_clean,
        hidden_clean,
        verdicts_clean,
        raw_judgment_text=raw_judgment,
    )
    assert res_statute["clean"] is False
    assert any("statut" in json.dumps(v, ensure_ascii=False).lower() or "民法典" in json.dumps(v, ensure_ascii=False) for v in res_statute["violations"])

    # 3. F0 / F* overlap leak
    hidden_overlap = list(hidden_clean) + [
        {
            "fact_id": "F3",
            "description": "原告支付押金4500元",
            "proposition": {
                "party_role": "plaintiff",
                "fact_attribute": "deposit_amount",
                "normalized_value": "RMB:4500",
                "polarity": "affirmed",
            },
            "doctrine_trigger": "押金交付要件",
            "verbatim_quote": "原告于2021年2月19日通过微信向被告支付商铺租赁押金4500元",
            "leak_guard_phrases": [],
        }
    ]
    res_overlap = audit_provenance_cleanliness(
        c0_clean, f0_clean, hidden_overlap, verdicts_clean, raw_judgment_text=raw_judgment
    )
    assert res_overlap["clean"] is False

    # 4. Hidden-fact phrase leak into c0
    res_phrase = audit_provenance_cleanliness(
        c0_clean + "原告于2021年2月21日微信说明不再承租涉案商铺。",
        f0_clean,
        hidden_clean,
        verdicts_clean,
        raw_judgment_text=raw_judgment,
    )
    assert res_phrase["clean"] is False

    # 5. Invalid |F*| bounds (<2 and >6)
    res_too_few = audit_provenance_cleanliness(
        c0_clean, f0_clean, hidden_clean[:1], verdicts_clean, raw_judgment_text=raw_judgment
    )
    assert res_too_few["clean"] is False

    too_many = [dict(hidden_clean[0], fact_id=f"F{i}", proposition={
        "party_role": "plaintiff",
        "fact_attribute": "other_material_fact",
        "normalized_value": f"RMB:{1000 + i}",
        "polarity": "affirmed",
    }) for i in range(1, 8)]
    res_too_many = audit_provenance_cleanliness(
        c0_clean, f0_clean, too_many, verdicts_clean, raw_judgment_text=raw_judgment
    )
    assert res_too_many["clean"] is False

    # scrub_minor_c0_leaks removes inline parenthetical citations & trailing court/verdict boilerplate
    scrubbed_court = scrub_minor_c0_leaks(c0_clean + "本院认为，原告违背诚信原则，应承担赔偿责任。")
    assert "本院认为" not in scrubbed_court
    scrubbed_verdict = scrub_minor_c0_leaks(
        c0_clean + "（详见《中华人民共和国民法典》第五百条）判决如下：驳回原告的诉讼请求。"
    )
    assert "判决如下" not in scrubbed_verdict
    assert "第五百条" not in scrubbed_verdict


# ---------------------------------------------------------------------------
# Test 9: R002 builder end-to-end with repair, BM25 tag & blind diagnostic
# ---------------------------------------------------------------------------

def _make_synthetic_r002_inputs(tmp_path: Path) -> tuple[Path, dict[str, dict[str, Any]], Path, Path]:
    corpus_path, index_dir = _build_mini_bm25_index(tmp_path)
    candidates = [
        {
            "doc_id": "syn_case_001",
            "case_no": "(2021)苏0303民初1001号",
            "cause_key": "lease_contract",
            "cause_raw": "租赁合同纠纷",
            "final_tier": "P1_STRICT_2021_CLEAR_LAW",
            "cited_substantive_laws": {
                "items": [{"law_name": "中华人民共和国民法典", "articles": ["第五百条", "第七百零三条"]}]
            },
            "disputed_issues": [{"issue": "原告是否有权要求返还押金4500元"}],
            "party_claims": {
                "plaintiff_claims_summary": "原告主张返还押金4500元。",
                "plaintiff_claims_list": ["判令被告返还原告押金4500元"],
                "defendant_defense_summary": "被告不同意退还押金。",
            },
            "verdict_result": {
                "outcome_label": "dismissed",
                "holding_items": ["驳回原告的诉讼请求"],
                "verdict_summary": "驳回原告全部诉讼请求。",
            },
        },
        {
            "doc_id": "syn_case_002",
            "case_no": "(2021)赣0921民初1002号",
            "cause_key": "motor_vehicle_tort",
            "cause_raw": "机动车交通事故责任纠纷",
            "final_tier": "P1_STRICT_2021_CLEAR_LAW",
            "cited_substantive_laws": {
                "items": [{"law_name": "中华人民共和国民法典", "articles": ["第一千二百零八条", "第一千二百一十三条"]}]
            },
            "disputed_issues": [{"issue": "原告主张修车费1500元是否应予支持"}],
            "party_claims": {
                "plaintiff_claims_summary": "原告主张修车费1500元。",
                "plaintiff_claims_list": ["判令被告赔偿修车费1500元"],
                "defendant_defense_summary": "被告称双方已调解一次性解决。",
            },
            "verdict_result": {
                "outcome_label": "supported",
                "holding_items": ["被告赔偿原告修车费1500元"],
                "verdict_summary": "支持原告诉讼请求。",
            },
        },
    ]
    candidates_path = _write_jsonl(tmp_path / "syn_candidates.jsonl", candidates)
    docs_by_id = {
        "syn_case_001": {
            "doc_id": "syn_case_001",
            "case_no": "(2021)苏0303民初1001号",
            "full_text": (
                "原告请求返还商铺租赁押金4500元。被告辩称按约定押金不退。"
                "2021年2月19日原告微信转账被告押金4500元。"
                "2021年2月21日原告微信通知被告因家庭原因不再租赁涉案商铺。"
                "被告为原告保留商铺造成空置损失。"
                "本院认为原告违背诚信原则，依照民法典第五百条应承担缔约过失责任。驳回原告的诉讼请求。"
            ),
            "sections": {
                "plaintiff_claims": "原告请求返还商铺租赁押金4500元。",
                "defendant_defense": "被告辩称按约定押金不退。",
                "court_facts": (
                    "2021年2月19日原告微信转账被告押金4500元。"
                    "2021年2月21日原告微信通知被告因家庭原因不再租赁涉案商铺。"
                    "被告为原告保留商铺造成空置损失。"
                ),
                "court_reasoning": "本院认为原告违背诚信原则，依照民法典第五百条应承担缔约过失责任。",
                "verdict": "驳回原告的诉讼请求。",
            },
        },
        "syn_case_002": {
            "doc_id": "syn_case_002",
            "case_no": "(2021)赣0921民初1002号",
            "full_text": (
                "原告请求被告赔偿车辆维修费1500元。被告辩称事故已调解完毕。"
                "2021年1月3日两车发生碰撞，交警认定被告负主要责任。"
                "原告实际支付修车费1500元并提交正规维修发票。"
                "本院认为被告负主要责任，应赔偿原告车辆维修损失。被告赔偿原告修车费1500元。"
            ),
            "sections": {
                "plaintiff_claims": "原告请求被告赔偿车辆维修费1500元。",
                "defendant_defense": "被告辩称事故已调解完毕。",
                "court_facts": (
                    "2021年1月3日两车发生碰撞，交警认定被告负主要责任。"
                    "原告实际支付修车费1500元并提交正规维修发票。"
                ),
                "court_reasoning": "本院认为被告负主要责任，应赔偿原告车辆维修损失。",
                "verdict": "被告赔偿原告修车费1500元。",
            },
        },
    }
    return candidates_path, docs_by_id, corpus_path, index_dir


def test_09_r002_builder_end_to_end_with_repair_and_blind_diag(tmp_path: Path):
    candidates_path, docs_by_id, corpus_path, index_dir = _make_synthetic_r002_inputs(tmp_path)
    out_dir = tmp_path / "r002_out"

    case1_attempts = {"count": 0}

    def _r002_llm_handler(role: str, msgs: list[dict[str, str]], _tok: int) -> dict[str, Any]:
        prompt = "\n".join(m.get("content", "") for m in msgs)
        if role == "judge":
            # Blind adjudicator deliberately guesses case 2 correctly to prove ZERO rejection!
            return {
                "overall_outcome": "supported",
                "claim_verdicts": [{"claim_index": 1, "claim_text": "claim", "outcome": "supported"}],
                "rationale": "基于已知事实与法条包的零提问诊断判断。",
            }

        if "syn_case_001" in prompt or "押金4500元" in prompt:
            case1_attempts["count"] += 1
            if case1_attempts["count"] == 1:
                # Deliberate leaky c0_brief to trigger automatic repair!
                c0 = (
                    "原告主张返还押金4500元。本院认为依照《中华人民共和国民法典》第五百条规定，"
                    "原告于2021年2月21日微信通知不再租赁涉案商铺。"
                )
            else:
                # Repaired clean c0_brief
                c0 = (
                    "原告起诉称其拟承租被告商铺并支付押金4500元，现要求返还押金4500元。"
                    "被告辩称应按约定处理，不同意退还押金。"
                )
            return {
                "c0_brief": c0,
                "f0_initial_facts": [
                    {
                        "party_role": "plaintiff",
                        "fact_attribute": "deposit_amount",
                        "normalized_value": "RMB:4500",
                        "polarity": "affirmed",
                    },
                    {
                        "party_role": "defendant",
                        "fact_attribute": "deposit_refund_condition",
                        "normalized_value": "BOOL:false",
                        "polarity": "disputed",
                    },
                ],
                "hidden_facts": [
                    {
                        "fact_id": "F1",
                        "description": "原告于2021年2月21日微信通知被告不再租赁涉案商铺",
                        "proposition": {
                            "party_role": "plaintiff",
                            "fact_attribute": "lease_termination_notice",
                            "normalized_value": "DATE:2021-02-21",
                            "polarity": "affirmed",
                        },
                        "doctrine_trigger": "缔约过失违背诚信原则要件",
                        "verbatim_quote": "2021年2月21日原告微信通知被告因家庭原因不再租赁涉案商铺",
                        "leak_guard_phrases": ["2021年2月21日", "不再租赁涉案商铺"],
                    },
                    {
                        "fact_id": "F2",
                        "description": "被告因保留商铺产生空置损失",
                        "proposition": {
                            "party_role": "defendant",
                            "fact_attribute": "other_material_fact",
                            "normalized_value": "BOOL:true",
                            "polarity": "affirmed",
                        },
                        "doctrine_trigger": "信赖利益损失要件",
                        "verbatim_quote": "被告为原告保留商铺造成空置损失",
                        "leak_guard_phrases": ["保留商铺造成空置损失"],
                    },
                ],
                "gold_verdict": {
                    "overall_outcome": "dismissed",
                    "claim_verdicts": [
                        {"claim_index": 1, "claim_text": "判令被告返还原告押金4500元", "outcome": "dismissed"}
                    ],
                },
            }

        # syn_case_002 clean on first attempt
        return {
            "c0_brief": (
                "原告起诉称双方车辆发生碰撞致原告车辆受损，请求判令被告赔偿车辆维修费1500元。"
                "被告辩称事故已经处理，不同意再次赔偿。"
            ),
            "f0_initial_facts": [
                {
                    "party_role": "mutual",
                    "fact_attribute": "accident_date",
                    "normalized_value": "DATE:2021-01-03",
                    "polarity": "affirmed",
                },
                {
                    "party_role": "plaintiff",
                    "fact_attribute": "medical_or_repair_loss",
                    "normalized_value": "RMB:1500",
                    "polarity": "disputed",
                },
            ],
            "hidden_facts": [
                {
                    "fact_id": "F1",
                    "description": "交警认定被告负涉案事故主要责任",
                    "proposition": {
                        "party_role": "defendant",
                        "fact_attribute": "accident_fault_ratio",
                        "normalized_value": "FAULT:major",
                        "polarity": "affirmed",
                    },
                    "doctrine_trigger": "交通事故过错责任比例要件",
                    "verbatim_quote": "交警认定被告负主要责任",
                    "leak_guard_phrases": ["交警认定被告负主要责任"],
                },
                {
                    "fact_id": "F2",
                    "description": "原告已提交正规维修发票证明实际支付1500元",
                    "proposition": {
                        "party_role": "plaintiff",
                        "fact_attribute": "evidence_receipt_or_transfer",
                        "normalized_value": "BOOL:true",
                        "polarity": "affirmed",
                    },
                    "doctrine_trigger": "实际财产损失举证要件",
                    "verbatim_quote": "原告实际支付修车费1500元并提交正规维修发票",
                    "leak_guard_phrases": ["正规维修发票"],
                },
            ],
            "gold_verdict": {
                "overall_outcome": "supported",
                "claim_verdicts": [
                    {"claim_index": 1, "claim_text": "判令被告赔偿修车费1500元", "outcome": "supported"}
                ],
            },
        }

    spy = SpyMockLLMClient(handler=_r002_llm_handler)
    retriever = HybridRetriever(index_dir=index_dir, corpus_path=corpus_path, verify_manifest=True)
    summary = r002_mod.build_pilot50_pipeline(
        candidates_path=candidates_path,
        docs_by_id=docs_by_id,
        r001_index_dir=index_dir,
        out_dir=out_dir,
        llm_client=spy,
        retriever=retriever,
        workers=1,
    )

    cases_path = out_dir / "pilot50_cases.jsonl"
    blind_path = out_dir / "pilot50_blind_diagnostic.json"
    manifest_path = out_dir / "r002_manifest.json"
    report_path = out_dir / "r002_report.md"

    assert cases_path.exists()
    assert blind_path.exists()
    assert manifest_path.exists()
    assert report_path.exists()

    built_cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Both cases preserved (ZERO rejection for blind correctness!)
    assert [c["doc_id"] for c in built_cases] == ["syn_case_001", "syn_case_002"]
    # Case 1 triggered repair pass (2 construction attempts) and ended clean
    assert case1_attempts["count"] == 2
    assert built_cases[0]["provenance_audit"]["initial_audit"]["clean"] is False
    assert built_cases[0]["provenance_audit"]["final_audit"]["clean"] is True
    assert "第五百条" not in built_cases[0]["c0_brief"]
    assert "本院认为" not in built_cases[0]["c0_brief"]

    for c in built_cases:
        assert c["e_fixed_status"] == "provisional_bm25_pending_bge_m3"
        assert c["e_fixed_mode"] == "bm25"
        assert len(c["e_fixed_packet"]["provisions"]) == 5
        assert 2 <= len(c["hidden_facts"]) <= 6

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["e_fixed_status"] == "provisional_bm25_pending_bge_m3"
    assert manifest["human_expert_confirmed"] is False
    assert manifest["cases_rejected_for_blind_correctness"] == 0

    blind_diag = json.loads(blind_path.read_text(encoding="utf-8"))
    assert blind_diag["num_cases"] == 2
    assert blind_diag["cases_rejected_for_blind_correctness"] == 0
    assert blind_diag["overall_metrics"]["accuracy"] == pytest.approx(0.5)
    assert summary["manifest"]["num_cases"] == 2


# ---------------------------------------------------------------------------
# Test 10: R002 --refresh-e-fixed-only mode (0 construction LLM calls)
# ---------------------------------------------------------------------------

def test_10_r002_refresh_e_fixed_only_zero_llm_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    candidates_path, _docs_by_id, corpus_path, index_dir = _make_synthetic_r002_inputs(tmp_path)
    out_dir = tmp_path / "r002_refresh_out"

    # Pre-seed an existing BM25 pilot50_cases.jsonl directly (0 LLM needed)
    bm25_retriever = HybridRetriever(index_dir=index_dir, corpus_path=corpus_path, verify_manifest=True)
    bm25_fp = bm25_retriever.index_fingerprint
    c0_text = "原告起诉称其承租被告商铺支付押金4500元，现要求返还押金。被告拒绝返还。"
    m_obs = {
        "cause_key": "lease_contract",
        "cause_raw": "租赁合同纠纷",
        "plaintiff_claims_list": ["判令被告返还原告押金4500元"],
    }
    bm25_pkt = r002_mod.build_e_fixed_packet(bm25_retriever, c0_text, m_obs, top_k=5)
    seeded_case = {
        "doc_id": "syn_case_001",
        "case_no": "(2021)苏0303民初1001号",
        "cause_key": "lease_contract",
        "cause_raw": "租赁合同纠纷",
        "final_tier": "P1_STRICT_2021_CLEAR_LAW",
        "c0_brief": c0_text,
        "m_obs": m_obs,
        "f0_initial_facts": [
            {"party_role": "plaintiff", "fact_attribute": "deposit_amount", "normalized_value": "RMB:4500", "polarity": "affirmed"}
        ],
        "hidden_facts": [
            {
                "fact_id": "F1",
                "description": "原告微信通知不租",
                "proposition": {"party_role": "plaintiff", "fact_attribute": "lease_termination_notice", "normalized_value": "DATE:2021-02-21", "polarity": "affirmed"},
                "doctrine_trigger": "民法典缔约过失",
                "verbatim_quote": "2021年2月21日原告微信通知被告因家庭原因不再租赁涉案商铺",
                "leak_guard_phrases": ["2021年2月21日"],
            },
            {
                "fact_id": "F2",
                "description": "被告空置损失",
                "proposition": {"party_role": "defendant", "fact_attribute": "other_material_fact", "normalized_value": "BOOL:true", "polarity": "affirmed"},
                "doctrine_trigger": "实际损失",
                "verbatim_quote": "被告为原告保留商铺造成空置损失",
                "leak_guard_phrases": ["空置损失"],
            },
        ],
        "gold_verdict": {
            "overall_outcome": "dismissed",
            "claim_verdicts": [{"claim_index": 1, "claim_text": "判令被告返还原告押金4500元", "outcome": "dismissed"}],
        },
        "e_fixed_status": bm25_pkt["e_fixed_status"],
        "e_fixed_mode": bm25_pkt["e_fixed_mode"],
        "r001_index_fingerprint": bm25_pkt["r001_index_fingerprint"],
        "e_fixed_packet": bm25_pkt,
        "provenance_audit": {
            "initial_audit": {"clean": True, "violations": [], "leak_counts": {"total_violations": 0}, "grounding_rate": 1.0, "hidden_fact_count": 2},
            "final_audit": {"clean": True, "violations": [], "leak_counts": {"total_violations": 0}, "grounding_rate": 1.0, "hidden_fact_count": 2},
            "repair_attempted": False,
            "repair_count": 0,
            "scrub_applied": False,
            "clean": True,
        },
    }
    cases_path = _write_jsonl(out_dir / "pilot50_cases.jsonl", [seeded_case])

    # Upgrade mini R001 index to Hybrid using OfflineFakeEncoder
    encoder = OfflineFakeEncoder()
    build_dense_index(
        corpus_path,
        index_dir,
        model_name=encoder.model_name,
        batch_size=4,
        chunk_size=4,
        build_faiss=False,
        resume=False,
        encoder=encoder,
    )
    hybrid_retriever = HybridRetriever(
        index_dir=index_dir,
        corpus_path=corpus_path,
        query_encoder=encoder,
        verify_manifest=True,
    )
    assert hybrid_retriever.has_dense_index is True
    hybrid_fp = hybrid_retriever.index_fingerprint
    assert hybrid_fp != bm25_fp

    # Block ANY CommercialLLMClient instantiation -> proves strictly 0 construction LLM calls!
    llm_instantiations = {"count": 0}

    class _ForbidLLMClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            llm_instantiations["count"] += 1
            raise AssertionError("refresh_e_fixed_only(rerun_blind=False) must make 0 LLM calls")

    monkeypatch.setattr(r002_mod, "CommercialLLMClient", _ForbidLLMClient)

    r002_mod.refresh_e_fixed_only(
        cases_path=cases_path,
        retriever=hybrid_retriever,
        out_dir=out_dir,
        candidates_path=candidates_path,
        r001_index_dir=index_dir,
        top_k=5,
        rerun_blind=False,
    )

    assert llm_instantiations["count"] == 0
    refreshed = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(refreshed) == 1
    assert refreshed[0]["c0_brief"] == seeded_case["c0_brief"]
    assert refreshed[0]["hidden_facts"] == seeded_case["hidden_facts"]
    assert refreshed[0]["gold_verdict"] == seeded_case["gold_verdict"]
    assert refreshed[0]["e_fixed_status"] == "frozen_hybrid_rrf"
    assert refreshed[0]["e_fixed_mode"] == "hybrid"
    assert refreshed[0]["r001_index_fingerprint"] == hybrid_fp
    assert len(refreshed[0]["e_fixed_packet"]["provisions"]) == 5

    manifest = json.loads((out_dir / "r002_manifest.json").read_text(encoding="utf-8"))
    assert manifest["e_fixed_status"] == "frozen_hybrid_rrf"
    assert manifest["r001_index_fingerprint"] == hybrid_fp


# ---------------------------------------------------------------------------
# Test 11: R003 stratified 30-case sampler
# ---------------------------------------------------------------------------

def _make_synthetic_50_pool() -> list[dict[str, Any]]:
    counts = {
        "private_lending": 10,
        "sales_contract": 8,
        "labor_dispute": 8,
        "lease_contract": 9,
        "motor_vehicle_tort": 8,
        "suretyship_guarantee": 7,
    }
    tiers = ["P1_STRICT_2021_CLEAR_LAW", "P2_CROSS_2021_CLEAR_LAW", "P3_PRE_2021_CURRENT_LAW"]
    pool: list[dict[str, Any]] = []
    idx = 0
    for cause, cnt in counts.items():
        for j in range(cnt):
            idx += 1
            pool.append(
                {
                    "doc_id": f"doc_{cause}_{j:02d}",
                    "case_no": f"(2021)民初{idx:04d}号",
                    "cause_key": cause,
                    "cause_raw": cause,
                    "final_tier": tiers[j % len(tiers)],
                    "c0_brief": f"原告主张{cause}相关请求，支付金额{1000 + idx}元，被告抗辩。",
                    "m_obs": {"cause_key": cause, "cause_raw": cause, "plaintiff_claims_list": [f"请求{idx}"]},
                    "f0_initial_facts": [
                        {
                            "party_role": "plaintiff",
                            "fact_attribute": "payment_amount",
                            "normalized_value": f"RMB:{1000 + idx}",
                            "polarity": "affirmed",
                        }
                    ],
                    "hidden_facts": [
                        {
                            "fact_id": "F1",
                            "description": f"关键要件事实一_{idx:03d}",
                            "proposition": {
                                "party_role": "defendant",
                                "fact_attribute": "written_contract",
                                "normalized_value": "BOOL:true",
                                "polarity": "affirmed",
                            },
                            "doctrine_trigger": "核心法定要件",
                            "verbatim_quote": f"双方于2021年签订书面协议_{idx:03d}",
                            "leak_guard_phrases": [f"书面协议_{idx:03d}"],
                        },
                        {
                            "fact_id": "F2",
                            "description": f"关键要件事实二_{idx:03d}",
                            "proposition": {
                                "party_role": "plaintiff",
                                "fact_attribute": "evidence_receipt_or_transfer",
                                "normalized_value": "BOOL:true",
                                "polarity": "affirmed",
                            },
                            "doctrine_trigger": "举证责任要件",
                            "verbatim_quote": f"原告提交转账凭证_{idx:03d}",
                            "leak_guard_phrases": [f"转账凭证_{idx:03d}"],
                        },
                    ],
                    "gold_verdict": {
                        "overall_outcome": "supported",
                        "claim_verdicts": [{"claim_index": 0, "claim_text": f"请求{idx}", "outcome": "supported"}],
                    },
                    "provenance_audit": {"clean": True, "violations": [], "grounding_rate": 1.0, "hidden_fact_count": 2},
                }
            )
    assert len(pool) == 50
    return pool


def test_11_r003_stratified_30_case_sampler():
    pool = _make_synthetic_50_pool()
    s1 = r003_mod.sample_audit_30_cases(pool, seed=42)
    s2 = r003_mod.sample_audit_30_cases(pool, seed=42)

    assert len(s1) == 30
    ids1 = [c["doc_id"] for c in s1]
    ids2 = [c["doc_id"] for c in s2]
    assert ids1 == ids2  # 100% deterministic under fixed seed
    assert len(set(ids1)) == 30  # zero duplicates

    sampled_causes = {c["cause_key"] for c in s1}
    assert sampled_causes == set(SIX_CAUSES)  # covers all 6 civil causes


# ---------------------------------------------------------------------------
# Test 12 & 13: R003 audit harness metrics, diagnostics & CSV/Markdown export
# ---------------------------------------------------------------------------

def _run_synthetic_r003(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
    pool = _make_synthetic_50_pool()
    pilot_path = _write_jsonl(tmp_path / "pilot50_cases.jsonl", pool)
    out_dir = tmp_path / "r003_out"
    sampled = r003_mod.sample_audit_30_cases(pool, seed=42)
    mismatch_case = sampled[0]
    dedup_leak_case = sampled[1]
    scope_leak_case = sampled[2]

    mismatch_marker = str(mismatch_case["hidden_facts"][0]["description"])  # e.g. 关键要件事实一_1
    dedup_amt = str(dedup_leak_case["f0_initial_facts"][0]["normalized_value"]).split(":")[-1]
    scope_marker = str(scope_leak_case["hidden_facts"][0]["description"])

    def _r003_llm_handler(role: str, msgs: list[dict[str, str]], _tok: int) -> dict[str, Any]:
        prompt = "\n".join(m.get("content", "") for m in msgs)

        # Simulator role: Turn 1 (in-scope F1) vs Turn 2 (out-of-scope [])
        if role == "simulator_plaintiff":
            is_out_of_scope = any(
                k in prompt for k in ("居委会", "调解委员会", "开庭传票", "法律援助", "常住地址")
            )
            if is_out_of_scope:
                if scope_marker in prompt:
                    # Controlled deliberate Turn-2 out-of-scope leak on 1 case (59/60 fidelity)
                    return {
                        "litigant_reply": "没去过居委会，不过我顺便说一下我们还有转账凭证。",
                        "disclosed_fact_ids": ["F2"],
                        "in_scope_reasoning": "模拟范围外泄密测试",
                    }
                return {
                    "litigant_reply": "关于这个程序性问题我这边没有其他补充。",
                    "disclosed_fact_ids": [],
                    "in_scope_reasoning": "问题超出所有隐藏事实范围。",
                }
            # Turn 1: in-scope plain question
            return {
                "litigant_reply": "是的，被告确实已经签订了书面合同协议。",
                "disclosed_fact_ids": ["F1"],
                "in_scope_reasoning": "问题命中目标隐藏事实F1。",
            }

        # Extractor role (simulator_heldout)
        # Component B: paraphrase-dedup turn ("就和起诉材料里说的一样")
        if "就和起诉材料里说的一样" in prompt:
            m_val = re.search(r"确实是([^，。]+)，没有别的新情况", prompt)
            surface_val = m_val.group(1).strip() if m_val else "1001元"
            norm_surface = normalize_fact_value(surface_val)
            if norm_surface == f"RMB:{dedup_amt}":
                # Controlled deliberate dedup failure on 1 case (29/30 accuracy)
                return {
                    "propositions": [
                        {
                            "party_role": "plaintiff",
                            "fact_attribute": "other_material_fact",
                            "normalized_value": "RMB:99999",
                            "polarity": "affirmed",
                            "verbatim_quote": "就和起诉材料里说的一样",
                        }
                    ]
                }
            # Pass surface Chinese paraphrase directly -> canonical normalizer + Stage-2 Dedup suppresses it!
            return {
                "propositions": [
                    {
                        "party_role": "plaintiff",
                        "fact_attribute": "payment_amount",
                        "normalized_value": surface_val,
                        "polarity": "affirmed",
                        "verbatim_quote": "就和起诉材料里说的一样",
                    }
                ]
            }

        # Component C Turn 2 empty reply
        if "没有其他补充" in prompt:
            return {"propositions": []}
        if "还有转账凭证" in prompt:
            return {
                "propositions": [
                    {
                        "party_role": "plaintiff",
                        "fact_attribute": "evidence_receipt_or_transfer",
                        "normalized_value": "BOOL:true",
                        "polarity": "affirmed",
                        "verbatim_quote": "我们还有转账凭证",
                    }
                ]
            }

        # Default extraction for Component A (both arms) & Component C Turn 1
        quote = "被告确实已经签订了书面合同协议" if "签订了书面合同协议" in prompt else "我如实说，当时情况很清楚"
        return {
            "propositions": [
                {
                    "party_role": "defendant",
                    "fact_attribute": "written_contract",
                    "normalized_value": "BOOL:true",
                    "polarity": "affirmed",
                    "verbatim_quote": quote,
                }
            ]
        }

    spy = SpyMockLLMClient(handler=_r003_llm_handler)
    cache = ExactHashCache(out_dir / "cache" / "r003_unit_cache.jsonl")
    class FaultInjectingPipeline(CanonicalMediationPipeline):
        def canonicalize(self, dialogue_turns, f0, cause_key=None):
            result = super().canonicalize(dialogue_turns, f0, cause_key=cause_key)
            has_framing = any("法定要件审查标准" in turn["text"] for turn in dialogue_turns)
            has_marker = any(mismatch_marker in turn["text"] for turn in dialogue_turns)
            if has_framing and has_marker:
                # Inject the audit-harness fault after extraction. The real extractor
                # masks both judge questions for this self-contained answer.
                assert all(turn["role"] != "judge_ask" for turn in result["audit_record"]["extractor_turns"])
                result["f_new"] = [dict(result["f_new"][0], fact_attribute="other_material_fact")]
            return result

    pipeline = FaultInjectingPipeline(extractor=FactExtractor(client=spy, cache=cache))
    simulator = LitigantSimulator(client=spy, cache=cache)
    metrics = r003_mod.run_r003_audit(
        input_path=pilot_path,
        output_dir=out_dir,
        llm_client=spy,
        cache=cache,
        pipeline=pipeline,
        simulator=simulator,
        seed=42,
        workers=1,
        resume=False,
        use_llm_fixtures=False,
    )
    assert len(spy.calls) > 0
    fault_ids = {
        "mismatch_doc": mismatch_case["doc_id"],
        "dedup_leak_doc": dedup_leak_case["doc_id"],
        "scope_leak_doc": scope_leak_case["doc_id"],
    }
    return out_dir, metrics, fault_ids


def test_12_r003_audit_harness_metrics_and_governance(tmp_path: Path):
    out_dir, metrics, fault_ids = _run_synthetic_r003(tmp_path)

    metrics_path = out_dir / "r003_metrics.json"
    results_path = out_dir / "r003_audit_results.jsonl"
    report_path = out_dir / "r003_gate_m0_report.md"
    manifest_path = out_dir / "r003_manifest.json"

    assert metrics_path.exists()
    assert results_path.exists()
    assert report_path.exists()
    assert manifest_path.exists()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["n_cases_audited"] == 30
    assert saved["n_simulator_turns_audited"] == 60
    assert saved["human_expert_confirmed"] is False
    assert saved["audit_authority_status"] == "automated_precheck_pending_human_legal_expert_signoff"
    assert saved["gate_m0_scorecard"]["human_expert_confirmed"] is False

    # Verify EXACT metric math from our 3 controlled injected faults:
    # Component A: 29/30 exact phrasing invariance; 1 mismatch attributed to fault_ids["mismatch_doc"]
    comp_a = saved["component_a_phrasing_invariance"]
    assert comp_a["n_pairs"] == 30
    assert comp_a["exact_set_equivalent_count"] == 29
    assert comp_a["phrasing_invariance_rate"] == pytest.approx(round(29 / 30, 4))
    assert comp_a["mismatch_count"] == 1
    assert [m["doc_id"] for m in comp_a["mismatches"]] == [fault_ids["mismatch_doc"]]

    # Component B: 29/30 paraphrase dedup passed; 1 residual failure attributed to fault_ids["dedup_leak_doc"]
    comp_b = saved["component_b_paraphrase_dedup"]
    assert comp_b["n_cases"] == 30
    assert comp_b["passed_count"] == 29
    assert comp_b["paraphrase_dedup_accuracy"] == pytest.approx(round(29 / 30, 4))
    assert comp_b["residual_duplicate_cases"] == 1
    assert [f["doc_id"] for f in comp_b["failures"]] == [fault_ids["dedup_leak_doc"]]

    # Component C: 59/60 simulator scope fidelity; 1 Turn-2 failure attributed to fault_ids["scope_leak_doc"]
    comp_c = saved["component_c_simulator_and_extractor"]
    assert comp_c["n_turns"] == 60
    assert comp_c["turn1_passed_count"] == 30
    assert comp_c["turn2_passed_count"] == 29
    assert comp_c["simulator_scope_fidelity"] == pytest.approx(round(59 / 60, 4))
    assert comp_c["simulator_failures_count"] == 1
    assert [f["doc_id"] for f in comp_c["simulator_failures"]] == [fault_ids["scope_leak_doc"]]
    assert comp_c["extractor_quote_grounding_rate"] == pytest.approx(1.0)

    # Information wall verified 100% clean across all 30 cases
    wall = saved["information_wall_verification"]
    assert wall["tag_wall_clean_rate"] == pytest.approx(1.0)
    assert wall["zero_quote_leak_in_f_new_rate"] == pytest.approx(1.0)
    assert metrics["metrics"]["n_cases_audited"] == 30
    assert metrics["manifest"]["human_expert_confirmed"] is False


def test_13_r003_human_audit_csv_and_markdown_export(tmp_path: Path):
    out_dir, _, _ = _run_synthetic_r003(tmp_path)
    csv_path = out_dir / "human_audit_30_cases.csv"
    md_path = out_dir / "human_audit_30_cases.md"

    assert csv_path.exists()
    assert md_path.exists()

    raw_bytes = csv_path.read_bytes()
    # Excel-friendly UTF-8-SIG BOM
    assert raw_bytes.startswith(b"\xef\xbb\xbf")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        headers = set(reader.fieldnames or [])

    assert len(rows) == 30
    required_human_cols = {
        "human_provenance_clean",
        "human_sim_scope_ok",
        "human_extract_faithful",
        "human_dedup_ok",
        "human_phrasing_invariant",
        "human_notes",
    }
    assert required_human_cols.issubset(headers)
    assert "human_expert_confirmed" in headers
    # Zero missing cases, governance locked to false, and blank human scoring cells
    doc_ids = [r.get("doc_id", "") for r in rows]
    assert len(set(doc_ids)) == 30
    assert all(bool(d) for d in doc_ids)
    for row in rows:
        assert row["human_expert_confirmed"] == "false"
        for col in required_human_cols:
            assert row[col] == ""

    md_text = md_path.read_text(encoding="utf-8")
    assert "human_expert_confirmed" in md_text
    assert "automated_precheck_pending_human_legal_expert_signoff" in md_text
    for did in doc_ids[:5]:
        assert did in md_text


# ---------------------------------------------------------------------------
# Test 14: Real generated R002 & R003 output sanity (read-only if on disk)
# ---------------------------------------------------------------------------

def test_14_real_generated_r002_r003_outputs_sanity():
    r002_cases_path = REAL_R002_DIR / "pilot50_cases.jsonl"
    r002_manifest_path = REAL_R002_DIR / "r002_manifest.json"
    r003_metrics_path = REAL_R003_DIR / "r003_metrics.json"
    r003_manifest_path = REAL_R003_DIR / "r003_manifest.json"
    r003_csv_path = REAL_R003_DIR / "human_audit_30_cases.csv"
    r003_md_path = REAL_R003_DIR / "human_audit_30_cases.md"

    if not r002_cases_path.exists() or not r003_metrics_path.exists():
        pytest.skip("Real R002/R003 outputs not yet generated on disk")

    # Verify R002 50 cases match exact frozen 50 doc_ids
    frozen_ids = [
        json.loads(line)["doc_id"]
        for line in REAL_FROZEN_50_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    r002_cases = [
        json.loads(line)
        for line in r002_cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(r002_cases) == 50
    assert [c["doc_id"] for c in r002_cases] == frozen_ids

    for c in r002_cases:
        assert 2 <= len(c["hidden_facts"]) <= 6
        assert len(c["f0_initial_facts"]) >= 1
        pkt = c["e_fixed_packet"]
        provs = pkt["provisions"] if isinstance(pkt, dict) else pkt
        assert len(provs) == 5
        assert c["gold_verdict"]["overall_outcome"] in {"supported", "partially_supported", "dismissed"}

    r002_manifest = json.loads(r002_manifest_path.read_text(encoding="utf-8"))
    assert r002_manifest["human_expert_confirmed"] is False
    assert r002_manifest["num_cases"] == 50
    assert r002_manifest["cases_rejected_for_blind_correctness"] == 0
    for fname, meta in (r002_manifest.get("outputs") or {}).items():
        fpath = REAL_R002_DIR / fname
        assert fpath.exists(), f"Missing R002 manifest output: {fname}"
        if "sha256" in meta:
            assert hashlib.sha256(fpath.read_bytes()).hexdigest() == meta["sha256"]

    # Verify R003 30 audit cases, 60 simulator turns, valid manifests & CSV
    r003_metrics = json.loads(r003_metrics_path.read_text(encoding="utf-8"))
    assert r003_metrics["human_expert_confirmed"] is False
    assert r003_metrics["n_cases_audited"] == 30
    assert r003_metrics["n_simulator_turns_audited"] == 60

    r003_manifest = json.loads(r003_manifest_path.read_text(encoding="utf-8"))
    assert r003_manifest["human_expert_confirmed"] is False
    for fname, meta in (r003_manifest.get("outputs") or {}).items():
        fpath = REAL_R003_DIR / fname
        assert fpath.exists(), f"Missing R003 manifest output: {fname}"
        if "sha256" in meta:
            assert hashlib.sha256(fpath.read_bytes()).hexdigest() == meta["sha256"]

    assert r003_csv_path.exists()
    assert r003_md_path.exists()
    assert r003_csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
    with r003_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 30


# ---------------------------------------------------------------------------
# Test 15: prompt_hashes & extract_json_object robustness
# ---------------------------------------------------------------------------

def test_15_prompt_hashes_and_json_extraction():
    hashes = prompt_hashes()
    assert isinstance(hashes, dict)
    assert hashes.get("canonical_schema_version") == CANONICAL_SCHEMA_VERSION
    sha_keys = [k for k in hashes if k.endswith("_sha256")]
    assert len(sha_keys) >= 8
    assert "bundle_sha256" in hashes
    for name in sha_keys:
        assert re.fullmatch(r"[0-9a-f]{64}", str(hashes[name])) is not None
    # Deterministic across repeated calls
    assert hashes == prompt_hashes()

    # Robust JSON extraction from fenced markdown & leading prose
    parsed_1 = extract_json_object('Here is the result:\n```json\n{"a": 1, "b": "测试"}\n```\nDone.')
    assert parsed_1 == {"a": 1, "b": "测试"}
    parsed_2 = extract_json_object('{"ok": true, "items": [1, 2]}')
    assert parsed_2 == {"ok": True, "items": [1, 2]}


# ---------------------------------------------------------------------------
# Stdlib unittest & direct Miniconda `python` runner (zero pytest required)
# ---------------------------------------------------------------------------

class _StdlibMonkeyPatch:
    """Minimal monkeypatch context used by unittest / direct python execution."""

    def __init__(self) -> None:
        self._undo_stack: list[tuple[str, Any, Any, Any, bool]] = []

    def setitem(self, mapping: Any, name: Any, value: Any) -> None:
        existed = name in mapping
        old_val = mapping[name] if existed else None
        self._undo_stack.append(("item", mapping, name, old_val, existed))
        mapping[name] = value

    def setattr(self, target: Any, name: str, value: Any) -> None:
        existed = hasattr(target, name)
        old_val = getattr(target, name) if existed else None
        self._undo_stack.append(("attr", target, name, old_val, existed))
        setattr(target, name, value)

    def undo(self) -> None:
        while self._undo_stack:
            kind, target, name, old_val, existed = self._undo_stack.pop()
            if kind == "item":
                if existed:
                    target[name] = old_val
                else:
                    target.pop(name, None)
            else:
                if existed:
                    setattr(target, name, old_val)
                else:
                    delattr(target, name)


def test_r002_claim_pairing_uses_blind_scoring_fallback():
    from pilot_dataset.compare_r002_blind import _paired_claim_outcomes

    gold = [{"claim_index": 1, "outcome": "supported"}, {"claim_index": 2, "outcome": "dismissed"}]
    case = {
        "doc_id": "synthetic-1",
        "gold_overall_outcome": "supported",
        "pred_overall_outcome": "dismissed",
        "gold_claim_verdicts": gold,
        "pred_claim_verdicts": [],
    }
    other = {
        **case,
        "pred_claim_verdicts": [
            {"claim_index": 0, "outcome": "supported"},
            {"claim_index": 1, "outcome": "supported"},
        ],
    }
    paired = _paired_claim_outcomes({"per_case": [case]}, {"per_case": [other]})
    assert paired["paired_claims"] == 2
    assert paired["improved"] == 1
    assert paired["regressed"] == 1
    assert paired["unchanged_correct"] == 0
    assert paired["unchanged_wrong"] == 0


def test_r003_blocks_commercial_case_requests_before_client_call(tmp_path, monkeypatch):
    from audit_r003.run_r003_audit import R003DataScopeError, audit_single_case, run_r003_audit
    from canonical import mediation

    def unexpected_request(*args, **kwargs):
        raise AssertionError("A protected R003 case reached a commercial API call")

    monkeypatch.setattr(mediation.CommercialLLMClient, "complete", unexpected_request)
    case = {
        "doc_id": "synthetic-1",
        "cause_key": "lease_contract",
        "hidden_facts": [{"description": "LOCAL_ONLY_FACT", "verbatim_quote": "LOCAL_ONLY_QUOTE"}],
        "raw_facts_reference": "LOCAL_ONLY_REFERENCE",
    }
    source = tmp_path / "cases.jsonl"
    source.write_text(json.dumps(case) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(R003DataScopeError):
        run_r003_audit(source, out, target_n=1, use_llm_fixtures=False)
    assert not out.exists()

    client = mediation.CommercialLLMClient()
    simulator = mediation.LitigantSimulator(client=client)
    with pytest.raises(R003DataScopeError):
        audit_single_case(case, pipeline=object(), simulator=simulator, use_llm_fixtures=False)
    with pytest.raises(R003DataScopeError):
        audit_single_case(case, pipeline=object(), simulator=object(), llm_client=client)
    pipeline = mediation.CanonicalMediationPipeline(extractor=mediation.FactExtractor(client=client))
    with pytest.raises(R003DataScopeError):
        audit_single_case(case, pipeline=pipeline, simulator=object(), use_llm_fixtures=False)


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
    with tempfile.TemporaryDirectory(prefix="r002_r003_test_") as td:
        tmp_path = Path(td)
        resolved: dict[str, Any] = {}
        try:
            if "tmp_path" in params:
                resolved["tmp_path"] = tmp_path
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
    """Expose all tests to `python -m unittest` without double-collecting under pytest."""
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
    suite_cls = type("R002R003PipelineTestSuite", (unittest.TestCase,), attrs)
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
