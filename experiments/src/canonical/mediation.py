"""Two-stage canonical factual-mediation pipeline, scope-based litigant simulator,
frozen adjudicator, injectable LLM client abstraction, and exact-input hash cache.

Strictly implements FMOC-AWR's Conditional Factual-Mediation Interface:
- Hard Information Wall in ``FactExtractor``: strips ``<think>``, ``<retrieve>``,
  and ``<evidence>`` blocks and exposes ONLY stripped ``<ask>``/``<litigant>``
  turns plus the closed cause attribute vocabulary (NEVER ``f0``, ``hidden_facts``,
  or ``y_star``).
- Exact-input SHA-256 caching (zero fuzzy state merging).
- Lazy commercial API initialization (zero network calls at import time).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from .schema import (
    CANONICAL_SCHEMA_VERSION,
    VALID_VERDICT_OUTCOMES,
    dedup_propositions,
    extract_json_object,
    get_allowed_attributes,
    normalize_proposition,
    normalize_verdict_outcome,
    quote_in_text,
    split_proposition_and_quote,
    strip_non_factual_tags,
)

# ---------------------------------------------------------------------------
# Concise Chinese Attribute Glossary (anchors phrasing-invariant mapping)
# ---------------------------------------------------------------------------

ATTRIBUTE_GLOSSARY: Dict[str, str] = {
    "written_contract": "书面合同/借条/欠条/微信协议是否签订或成立",
    "contract_effective_date": "合同/借款/交易签订或生效日期",
    "principal_amount": "借款本金或主债权本金金额",
    "fund_disbursement_verified": "借款款项是否实际交付/出借转账",
    "interest_rate": "约定利率/年利率/月息标准",
    "pre_deducted_interest": "是否预先扣除利息（砍头息）",
    "repayment_deadline": "约定还款期限或到期日",
    "repayment_made": "已偿还/归还金额或还款事实",
    "payment_overdue": "货款/借款逾期未还或尚欠金额",
    "loan_purpose_or_legality": "借款用途或资金来源合法性（如转贷）",
    "joint_marital_debt": "是否属夫妻共同债务或配偶签字追认",
    "subject_goods_and_price": "买卖标的物名称/数量/单价或总价款",
    "delivery_completed": "货物是否完成交付或签收",
    "delivery_date_or_delay": "交货日期或逾期交货事实",
    "inspection_period_agreed": "双方约定的货物检验期间",
    "quality_defect_notice": "质量瑕疵/质量异议及通知时间",
    "payment_amount": "已支付或应付的款项/货款金额",
    "invoice_or_reconciliation": "开具发票或对账结算单确认情况",
    "deposit_amount": "押金/定金/保证金/预付款金额",
    "deposit_refund_condition": "押金/定金退还或扣留约定及因单方毁约导致扣留情况",
    "lease_term": "租赁期限或起止时间",
    "rent_amount_and_schedule": "租金标准及支付周期",
    "rent_arrears": "欠付/拖欠租金事实及金额",
    "premises_handover_status": "房屋/商铺交付或腾退返还状态",
    "lease_termination_notice": "提前退租/解约通知及解约原因",
    "sublease_or_consent": "转租事实及出租人是否同意",
    "renovation_or_property_damage": "装修损失/房屋损坏或物业水电费",
    "labor_relationship": "劳动关系是否成立及用工主体",
    "written_labor_contract": "是否签订书面劳动合同",
    "employment_start_or_end_date": "入职日期或离职日期",
    "wage_standard": "工资标准或月薪约定",
    "wage_arrears": "拖欠工资/未发薪资事实及金额",
    "overtime_or_leave": "加班事实/加班费或未休年假情况",
    "termination_reason": "解除/终止劳动合同原因及提出方",
    "termination_procedure_notice": "解除通知送达/通知工会/辞职程序",
    "economic_compensation_or_indemnity": "经济补偿金/违法解除赔偿金/双倍工资",
    "social_insurance_status": "社会保险缴纳情况",
    "work_injury_recognition": "工伤认定/伤残等级/停工留薪期",
    "arbitration_filing_date": "申请劳动仲裁时间",
    "accident_date": "交通事故发生日期",
    "accident_fault_ratio": "交警认定的事故责任比例（全责/主责/同责/次责/无责）",
    "driver_and_owner_status": "驾驶人身份/无证/未成年/车主关系或职务行为",
    "compulsory_insurance_coverage": "交强险投保及理赔限额情况",
    "commercial_insurance_coverage": "商业三者险投保/限额/承保情况",
    "insurer_exclusion_notice": "保险公司对免责条款是否履行提示与明确说明义务",
    "medical_or_repair_loss": "医疗费/车辆维修费/评估费金额及票据",
    "operating_loss_or_wages": "误工费/营运停运损失天数及日标准",
    "disability_or_nursing_loss": "伤残赔偿金/护理费/营养费/住院天数",
    "vehicle_ownership_or_operation": "车辆所有权人或合法营运资质",
    "advance_payment_made": "侵权方或保险方已垫付/先行赔付金额",
    "settlement_agreement": "调解协议/和解协议/一次性解决协议及履行情况",
    "guarantee_contract": "保证合同/担保条款是否签订及签字效力",
    "guarantee_mode": "保证方式（一般保证或连带责任保证）",
    "guarantee_period": "约定或法定保证期间",
    "guarantee_scope": "保证担保范围（本金/利息/违约金等）",
    "principal_debt_default": "主债务到期未清偿/违约事实",
    "creditor_demand_within_period": "债权人是否在保证期间内主张权利/起诉/催告",
    "debt_modification_consent": "主合同变更/延期/转让是否经保证人书面同意",
    "corporate_guarantee_resolution": "公司对外担保决议及债权人审查情况",
    "subrogation_payment": "保证人代偿金额及追偿事实",
    "limitation_interruption": "诉讼/仲裁时效中断或催收记录",
    "evidence_receipt_or_transfer": "转账凭证/收据/微信记录/送货单/发票等证据事实",
    "breach_or_default_notice": "违约通知或解除合同通知",
    "liquidated_damages_or_penalty": "违约金/逾期利息/律师费约定或金额",
    "other_material_fact": "上述词表无法归类的其他实质要件事实",
}

# ---------------------------------------------------------------------------
# Prompt Templates (Frozen & SHA-256 Tracked via prompt_hashes())
# ---------------------------------------------------------------------------

FACT_EXTRACTOR_SYSTEM_PROMPT = """你是一个严格遵守信息隔离墙的司法庭审事实规范化抽取器（Stage-1 Extractor）。
你的唯一任务是：仅依据当事人（<litigant>）明确陈述、确认、否认或表示存在争议的客观事实，输出严格规范的 4 元组。

【绝对红线（违反即失效）】
1. 当事人原话唯一来源原则：仅抽取 <litigant> 明确陈述、确认或否认的客观事实！若输入中未提供 <judge_ask>，仅凭 <litigant> 抽取；若为消解简短省略回答而提供了 <judge_ask>，严禁抄录 <judge_ask> 中的法律术语、法条推论或假设措辞。
2. 措辞不变性原则（核心要求）：只要 <litigant> 陈述的客观事实相同，输出的 4 元组（party_role, fact_attribute, normalized_value, polarity）必须完全一致！
3. 主体角色 party_role 严格绑定 <litigant> 中的语法动作/责任主体：
   - 动作或责任明确指向被告（如“被告发合同”“被告欠款”“交警认定被告负主责”）-> defendant；
   - 动作或权利明确指向原告（如“原告转款”“我方支付押金”“原告入职”）-> plaintiff；
   - 双方共同实施或签署（如“双方签订合同”“双方协商”“双方达成调解协议”）-> mutual；
   - 保险公司承保/赔付/提示说明 -> insurer；保证人担保/代偿 -> guarantor；第三人 -> third_party；仅当无具体责任方、纯描述机关程序行为时用 authority；
   - 严禁随问句角度随意在 plaintiff 与 defendant 之间摇摆！
4. 属性 fact_attribute 必须严格从给定允许词表中精确选择一个，绝不自造属性名。
5. 规范值 normalized_value 必须严格优先采用规范类型值，且严禁对同一 (party_role, fact_attribute) 同时输出 BOOL 与冗余自由文本总结两条记录：
   - 日期：DATE:YYYY-MM-DD（无具体日用 DATE:YYYY-MM，如 2021年2月19日 -> DATE:2021-02-19）
   - 金额：RMB:<纯数字>（统一换算为元，如 四千五百元 / 0.45万元 -> RMB:4500）
   - 利率/比例：PCT:<纯数字>（月息1分按年化12%记为 PCT:12，百分之十 -> PCT:10）
   - 时长：DAYS:<数> / MONTHS:<数> / YEARS:<数>（如 15天 -> DAYS:15，6个月 -> MONTHS:6）
   - 事故责任：FAULT:full / FAULT:major / FAULT:equal / FAULT:minor / FAULT:none
   - 保证方式：MODE:general_guarantee（一般保证） / MODE:joint_guarantee（连带责任保证）
   - 是非/有无类状态（如书面合同、调解协议、交货、免责说明义务、交强险/商业险、保证合同等）：肯定存在/已履行仅输出 1 条 normalized_value="BOOL:true" 且 polarity="affirmed"；否定不存在/未履行仅输出 1 条 normalized_value="BOOL:false" 且 polarity="denied"，绝不追加第二条自由文本总结！
   - 仅当事实无法用上述规范类型表示时，用 2–10 个直接取自 <litigant> 原话的最简客观词。
6. 极性 polarity 仅限：affirmed（确认/存在）、denied（否认/不存在）、disputed（存在争议）、unknown（无法确定）。
7. 原文依据：每条命题必须附带直接逐字复制自 <litigant> 发言的 verbatim_quote（绝不从 <judge_ask> 复制）。若当事人未提供任何实质事实（仅称“不清楚/无话可说”），输出空数组 []。
8. 仅输出一个合法 JSON 对象，不要包含任何解释性文字。"""

FACT_EXTRACTOR_USER_TEMPLATE = """案由类别：{cause_key}

允许使用的 fact_attribute 封闭词表（必须严格从中选择）：
{allowed_attributes_block}

已剥离非事实标签的庭审问答记录：
{dialogue_block}

请仅输出 JSON：
{{
  "propositions": [
    {{
      "party_role": "plaintiff | defendant | mutual | insurer | guarantor | third_party | authority | ...",
      "fact_attribute": "必须严格选自上方封闭词表",
      "normalized_value": "DATE:... | RMB:... | PCT:... | DAYS:... | MONTHS:... | YEARS:... | BOOL:true | BOOL:false | FAULT:... | MODE:... | 最简客观短语",
      "polarity": "affirmed | denied | disputed | unknown",
      "verbatim_quote": "逐字复制自 <litigant> 发言的原文短句"
    }}
  ]
}}"""

LITIGANT_SIMULATOR_SYSTEM_PROMPT = """你是中国民事庭审调查中的当事人模拟器（Litigant Simulator）。
你将收到本案的庭前基本案情（c_0）、本案隐藏的实质要件事实列表（F*，每条带有 fact_id 如 F1, F2...）、必要时的原始事实参考，以及法官的当前提问。

【严格范围忠实原则（Scope Fidelity）】
1. 范围命中即如实披露：只要法官当前提问的事实范围涉及 F* 中某条或多条隐藏事实（包括大白话问法、日常同义表述或合理的概括性事实追问），你必须自然、如实地披露对应的隐藏事实核心内容（含关键金额、日期、是否履行等客观细节），并将已披露的准确 fact_id 填入 disclosed_fact_ids。
2. 严禁越界泄密：对于 F* 中与法官当前提问毫无关系、超出提问范围的其他隐藏事实，绝不主动提及、绝不暗示、绝不提前剧透！
3. 范围外提问处理：若法官的提问未命中任何隐藏事实（例如询问无关细节或重复已知基本背景），请结合 c_0 简洁自然地回应（如“具体情况以诉状/答辩意见为准”“这个问题我方不清楚/与本案争议无关”），不要编造 F* 之外的新要件事实，且 disclosed_fact_ids 必须为空数组 []。
4. 自然庭审口吻：用 1–3 句简洁、自然的民事当事人中文口语回答。严禁引用具体法条号、严禁使用“隐藏事实”“F1”“判决书认定”等元标签词汇。
5. 仅输出合法 JSON 对象。"""

LITIGANT_SIMULATOR_USER_TEMPLATE = """【案由与诉请元信息】
{m_obs_block}

【庭前已知案情 c_0】
{c0_block}

【本案隐藏事实库 F*（仅在法官提问命中其事实范围时披露对应项）】
{hidden_facts_block}

【原始事实参考（仅供保持客观细节一致，严禁越界泄露未问到的 F*）】
{raw_facts_block}

【此前庭审问答历史】
{history_block}

【法官当前提问】
{question}

请严格按范围忠实原则回复并仅输出 JSON：
{{
  "litigant_reply": "当事人自然简洁的1-3句中文回答",
  "disclosed_fact_ids": ["仅列出本轮回答中实际披露的F*编号，未披露则为空数组[]"],
  "in_scope_reasoning": "1句话简述法官问题命中或未命中哪些F*事实范围"
}}"""

ADJUDICATOR_CANONICAL_SYSTEM_PROMPT = """你是一个冻结的民事案件裁判评判器（Frozen Adjudicator · Canonical Mode）。
你仅根据以下四项结构化输入作出裁判预测：
1. 案由与原告诉讼请求（m_obs）
2. 庭前已知规范事实（F_0）
3. 庭审查明的新增规范事实（F_new）
4. 案件固定参考法条包（E_fixed）

【裁决原则】
1. 严格以 F_0 ∪ F_new 中已查明的事实为依据；若关键要件事实缺失（尚未查明），按举证责任分配与现行民法典规则谨慎判断，不得臆造未出现的事实。
2. 对每一项诉讼请求给出独立结论（supported / partially_supported / dismissed），并给出案件整体裁判结果 overall_outcome（supported=全部支持核心诉请，partially_supported=部分支持，dismissed=全部驳回）。
3. 理由简明扼要（不超过 150 字），仅输出一个合法 JSON 对象。"""

ADJUDICATOR_CANONICAL_USER_TEMPLATE = """【案由与诉请 m_obs】
{m_obs_block}

【庭前已知事实 F_0（规范4元组）】
{f0_block}

【庭审新增事实 F_new（规范4元组）】
{f_new_block}

【固定参考法条包 E_fixed】
{e_fixed_block}

请仅输出 JSON：
{{
  "overall_outcome": "supported | partially_supported | dismissed",
  "claim_verdicts": [
    {{"claim_index": 0, "claim_text": "诉请文本", "outcome": "supported | partially_supported | dismissed"}}
  ],
  "rationale": "不超过150字的简明裁判依据"
}}"""

ADJUDICATOR_RAW_SYSTEM_PROMPT = """你是一个冻结的民事案件裁判评判器（Frozen Adjudicator · Raw Transcript Control Mode）。
你仅根据案由与原告诉讼请求（m_obs）、庭前已知事实（F_0）、庭审问答记录（raw_h_fact）以及案件固定参考法条包（E_fixed）作出裁判预测。
严格以已知事实与当事人回答为依据，不得臆造未出现的事实。理由不超过 150 字，仅输出一个合法 JSON 对象。"""

ADJUDICATOR_RAW_USER_TEMPLATE = """【案由与诉请 m_obs】
{m_obs_block}

【庭前已知事实 F_0（规范4元组）】
{f0_block}

【庭审问答记录 raw_h_fact】
{raw_h_fact_block}

【固定参考法条包 E_fixed】
{e_fixed_block}

请仅输出 JSON：
{{
  "overall_outcome": "supported | partially_supported | dismissed",
  "claim_verdicts": [
    {{"claim_index": 0, "claim_text": "诉请文本", "outcome": "supported | partially_supported | dismissed"}}
  ],
  "rationale": "不超过150字的简明裁判依据"
}}"""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def prompt_hashes() -> Dict[str, str]:
    """Return deterministic SHA-256 hashes of all canonical mediation prompt templates."""
    hashes = {
        "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
        "fact_extractor_system_sha256": _sha256_text(FACT_EXTRACTOR_SYSTEM_PROMPT),
        "fact_extractor_user_sha256": _sha256_text(FACT_EXTRACTOR_USER_TEMPLATE),
        "litigant_simulator_system_sha256": _sha256_text(LITIGANT_SIMULATOR_SYSTEM_PROMPT),
        "litigant_simulator_user_sha256": _sha256_text(LITIGANT_SIMULATOR_USER_TEMPLATE),
        "adjudicator_canonical_system_sha256": _sha256_text(ADJUDICATOR_CANONICAL_SYSTEM_PROMPT),
        "adjudicator_canonical_user_sha256": _sha256_text(ADJUDICATOR_CANONICAL_USER_TEMPLATE),
        "adjudicator_raw_system_sha256": _sha256_text(ADJUDICATOR_RAW_SYSTEM_PROMPT),
        "adjudicator_raw_user_sha256": _sha256_text(ADJUDICATOR_RAW_USER_TEMPLATE),
    }
    hashes["bundle_sha256"] = hashlib.sha256(_canonical_json_bytes(hashes)).hexdigest()
    return hashes


# ---------------------------------------------------------------------------
# Injectable LLM Client Protocol & Commercial Wrapper
# ---------------------------------------------------------------------------

@runtime_checkable
class LLMClient(Protocol):
    """Protocol for injectable LLM completion backends (live or mock)."""

    def complete(
        self,
        role: str,
        messages: List[Dict[str, str]],
        max_output_tokens: int = 1200,
    ) -> Dict[str, Any]:
        """Return dict with keys: text, role, provider, requested_model,
        response_model, completion_id, usage.
        """
        ...


def _extract_token_counts(usage: Any) -> Dict[str, int]:
    if not isinstance(usage, Mapping):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    tt = int(usage.get("total_tokens") or (pt + ct))
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}


class CommercialLLMClient:
    """Lazy thread-safe wrapper around the public ``CommercialAPI`` runtime class.

    - Performs ZERO network calls and ZERO ``CommercialAPI`` construction at import
      or ``__init__`` time.
    - Adds bounded exponential backoff retry on transient errors.
    - Optionally writes a thread-safe JSONL call ledger (tokens, latency, cache hits, errors).
    """

    def __init__(
        self,
        *,
        ledger_path: Optional[str | Path] = None,
        max_retries: int = 3,
        base_backoff_s: float = 1.5,
        max_backoff_s: float = 10.0,
    ) -> None:
        self.ledger_path: Optional[Path] = Path(ledger_path) if ledger_path is not None else None
        self.max_retries = max(1, int(max_retries))
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)

        self._api: Any = None
        self._api_err_cls: type[BaseException] = Exception
        self._init_lock = threading.Lock()
        self._ledger_lock = threading.Lock()
        self._ledger_entries: List[Dict[str, Any]] = []

    def _get_api(self) -> Tuple[Any, type[BaseException]]:
        if self._api is not None:
            return self._api, self._api_err_cls
        with self._init_lock:
            if self._api is None:
                src_dir = Path(__file__).resolve().parents[1]
                if str(src_dir) not in sys.path:
                    sys.path.insert(0, str(src_dir))
                from commercial_api import CommercialAPI, CommercialAPIError  # noqa: E402

                self._api = CommercialAPI()
                self._api_err_cls = CommercialAPIError
        return self._api, self._api_err_cls

    def _append_ledger(self, record: Dict[str, Any]) -> None:
        with self._ledger_lock:
            self._ledger_entries.append(record)
            if self.ledger_path is not None:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def record_cache_hit(
        self,
        *,
        component: str,
        role: str,
        input_hash: str,
        response_model: Optional[str] = None,
    ) -> None:
        """Record an exact-hash cache hit into the ledger without making an API call."""
        self._append_ledger({
            "timestamp_utc": _utc_now_iso(),
            "component": component,
            "role": role,
            "provider": "cache",
            "requested_model": None,
            "response_model": response_model,
            "completion_id": None,
            "elapsed_ms": 0.0,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "cache_hit": True,
            "input_hash": input_hash,
            "attempts": 0,
            "error": None,
        })

    def complete(
        self,
        role: str,
        messages: List[Dict[str, str]],
        max_output_tokens: int = 1200,
    ) -> Dict[str, Any]:
        api, api_err_cls = self._get_api()
        last_err: Optional[BaseException] = None
        t0 = time.perf_counter()

        for attempt in range(1, self.max_retries + 1):
            try:
                comp = api.complete(role, messages, max_output_tokens=max_output_tokens)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                usage = comp.usage if isinstance(comp.usage, Mapping) else {}
                result: Dict[str, Any] = {
                    "text": comp.text,
                    "role": comp.role,
                    "provider": comp.provider,
                    "requested_model": comp.requested_model,
                    "response_model": comp.response_model,
                    "completion_id": comp.completion_id,
                    "usage": dict(usage),
                }
                self._append_ledger({
                    "timestamp_utc": _utc_now_iso(),
                    "component": "commercial_api",
                    "role": comp.role,
                    "provider": comp.provider,
                    "requested_model": comp.requested_model,
                    "response_model": comp.response_model,
                    "completion_id": comp.completion_id,
                    "elapsed_ms": elapsed_ms,
                    "tokens": _extract_token_counts(usage),
                    "cache_hit": False,
                    "attempts": attempt,
                    "error": None,
                })
                return result
            except (api_err_cls, TimeoutError, OSError, RuntimeError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    sleep_s = min(self.base_backoff_s * (2 ** (attempt - 1)), self.max_backoff_s)
                    time.sleep(sleep_s)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_msg = f"{type(last_err).__name__}: {last_err}" if last_err else "unknown_error"
        self._append_ledger({
            "timestamp_utc": _utc_now_iso(),
            "component": "commercial_api",
            "role": role,
            "provider": None,
            "requested_model": None,
            "response_model": None,
            "completion_id": None,
            "elapsed_ms": elapsed_ms,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "cache_hit": False,
            "attempts": self.max_retries,
            "error": err_msg,
        })
        raise RuntimeError(f"CommercialLLMClient({role}) failed after {self.max_retries} attempts: {err_msg}")

    def ledger_summary(self) -> Dict[str, Any]:
        """Aggregate in-memory call, token, latency, cache-hit, and error metrics."""
        with self._ledger_lock:
            entries = list(self._ledger_entries)
        live_calls = [e for e in entries if not e.get("cache_hit") and e.get("error") is None]
        cache_hits = [e for e in entries if e.get("cache_hit")]
        errors = [e for e in entries if e.get("error") is not None]
        prompt_tokens = sum(int(e.get("tokens", {}).get("prompt_tokens", 0)) for e in live_calls)
        completion_tokens = sum(int(e.get("tokens", {}).get("completion_tokens", 0)) for e in live_calls)
        total_tokens = sum(int(e.get("tokens", {}).get("total_tokens", 0)) for e in live_calls)
        total_ms = sum(float(e.get("elapsed_ms", 0.0)) for e in live_calls)
        by_role: Dict[str, Dict[str, Any]] = {}
        for e in live_calls:
            r = str(e.get("role") or "unknown")
            bucket = by_role.setdefault(
                r,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "elapsed_ms": 0.0},
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += int(e.get("tokens", {}).get("prompt_tokens", 0))
            bucket["completion_tokens"] += int(e.get("tokens", {}).get("completion_tokens", 0))
            bucket["total_tokens"] += int(e.get("tokens", {}).get("total_tokens", 0))
            bucket["elapsed_ms"] = round(bucket["elapsed_ms"] + float(e.get("elapsed_ms", 0.0)), 2)

        return {
            "total_events": len(entries),
            "live_calls": len(live_calls),
            "cache_hits": len(cache_hits),
            "errors": len(errors),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "avg_elapsed_ms": round(total_ms / len(live_calls), 2) if live_calls else 0.0,
            "by_role": by_role,
        }


# ---------------------------------------------------------------------------
# Thread-Safe Exact-Input SHA-256 Cache
# ---------------------------------------------------------------------------

class ExactHashCache:
    """Thread-safe exact-input hash cache (JSONL or JSON backed, zero fuzzy merging).

    Keys are SHA-256 digests of canonical JSON over
    ``{"component": ..., "role": ..., "prompt_sha256": ..., "input_payload": ...}``.
    """

    def __init__(self, cache_path: Optional[str | Path] = None) -> None:
        self.cache_path: Optional[Path] = Path(cache_path) if cache_path is not None else None
        self._lock = threading.Lock()
        self._store: Dict[str, Dict[str, Any]] = {}
        self._hits = 0
        self._misses = 0
        if self.cache_path is not None and self.cache_path.exists():
            self._load()

    @staticmethod
    def make_key(
        component: str,
        role: str,
        prompt_sha256: str,
        input_payload: Any,
    ) -> str:
        envelope = {
            "component": component,
            "role": role,
            "prompt_sha256": prompt_sha256,
            "input_payload": input_payload,
        }
        return hashlib.sha256(_canonical_json_bytes(envelope)).hexdigest()

    def _load(self) -> None:
        assert self.cache_path is not None
        if self.cache_path.suffix.lower() == ".json":
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        self._store[str(k)] = v
            return
        with self.cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and "key" in rec and isinstance(rec.get("value"), dict):
                    self._store[str(rec["key"])] = rec["value"]

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._hits += 1
                return copy.deepcopy(val)
            self._misses += 1
            return None

    def set(self, key: str, value: Dict[str, Any]) -> None:
        stored = copy.deepcopy(value)
        with self._lock:
            self._store[key] = stored
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                if self.cache_path.suffix.lower() == ".json":
                    tmp = self.cache_path.with_name(f".{self.cache_path.name}.tmp.{os.getpid()}")
                    tmp.write_text(
                        json.dumps(self._store, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    os.replace(tmp, self.cache_path)
                else:
                    entry = {"key": key, "value": stored, "saved_at_utc": _utc_now_iso()}
                    with self.cache_path.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._store),
                "hit_rate": round(self._hits / total, 6) if total > 0 else 0.0,
            }


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _notify_cache_hit(
    client: Optional[LLMClient],
    *,
    component: str,
    role: str,
    input_hash: str,
    response_model: Optional[str] = None,
) -> None:
    if client is not None and hasattr(client, "record_cache_hit"):
        try:
            client.record_cache_hit(
                component=component,
                role=role,
                input_hash=input_hash,
                response_model=response_model,
            )
        except Exception:
            pass


def _call_json_llm(
    client: LLMClient,
    role: str,
    messages: List[Dict[str, str]],
    *,
    max_output_tokens: int,
    max_parse_retries: int = 2,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Call an injectable ``LLMClient`` strictly via the 3-arg protocol and parse JSON."""
    last_err: Optional[Exception] = None
    for attempt in range(1, max(1, max_parse_retries) + 1):
        resp = client.complete(role, messages, max_output_tokens=max_output_tokens)
        text = str(resp.get("text") or "")
        try:
            parsed = extract_json_object(text)
            meta = {
                "role": resp.get("role", role),
                "provider": resp.get("provider"),
                "requested_model": resp.get("requested_model"),
                "response_model": resp.get("response_model"),
                "completion_id": resp.get("completion_id"),
                "usage": dict(resp.get("usage") or {}) if isinstance(resp.get("usage"), Mapping) else {},
                "parse_attempts": attempt,
            }
            return parsed, meta
        except ValueError as exc:
            last_err = exc
            if attempt >= max_parse_retries:
                raise ValueError(f"Failed to parse JSON from role={role}: {exc}") from exc
    raise ValueError(f"Failed to parse JSON from role={role}: {last_err}")


def _format_allowed_attributes(cause_key: Optional[str]) -> str:
    attrs = get_allowed_attributes(cause_key)
    lines = []
    for attr in attrs:
        desc = ATTRIBUTE_GLOSSARY.get(attr, "")
        lines.append(f"- {attr}: {desc}" if desc else f"- {attr}")
    return "\n".join(lines)


def _format_dialogue_turns(turns: Sequence[Mapping[str, str]]) -> str:
    if not turns:
        return "（无问答记录）"
    lines = []
    for idx, turn in enumerate(turns, start=1):
        tag = "judge_ask" if turn.get("role") == "judge_ask" else "litigant"
        lines.append(f"[{idx}] <{tag}>{turn.get('text', '')}</{tag}>")
    return "\n".join(lines)


def _format_propositions_compact(props: Sequence[Mapping[str, Any]]) -> str:
    if not props:
        return "[]"
    compact = [
        {
            "party_role": p["party_role"],
            "fact_attribute": p["fact_attribute"],
            "normalized_value": p["normalized_value"],
            "polarity": p["polarity"],
        }
        for p in props
    ]
    return json.dumps(compact, ensure_ascii=False, sort_keys=True)


def _format_e_fixed_compact(
    e_fixed: Sequence[Mapping[str, Any]],
    *,
    max_chars_per_prov: int = 420,
) -> Tuple[str, List[Dict[str, str]]]:
    """Deterministically serialize $E_{\\text{fixed}}$ bit-for-bit identically across
    canonical and raw_h_fact adjudicator modes while keeping prompt tokens bounded.
    """
    normalized_items: List[Dict[str, str]] = []
    lines: List[str] = []
    for idx, prov in enumerate(e_fixed or [], start=1):
        pid = str(prov.get("provision_id") or f"P{idx}").strip()
        law = str(prov.get("law_title") or prov.get("law_name") or "").strip()
        art = str(prov.get("article_label") or prov.get("article") or "").strip()
        text = str(prov.get("text") or prov.get("content") or "").strip()
        if len(text) > max_chars_per_prov:
            text = text[:max_chars_per_prov].rstrip() + "…"
        normalized_items.append({
            "provision_id": pid,
            "law_title": law,
            "article_label": art,
            "text": text,
        })
        header = f"《{law}》{art}" if law else (art or pid)
        lines.append(f"[{idx}] {header}（{pid}）：{text}")
    block = "\n".join(lines) if lines else "（无法条）"
    return block, normalized_items


def _normalize_m_obs(m_obs: Mapping[str, Any]) -> Dict[str, Any]:
    claims_raw = (
        m_obs.get("plaintiff_claims_list")
        or m_obs.get("claims")
        or m_obs.get("plaintiff_claims")
        or []
    )
    if isinstance(claims_raw, str):
        claims = [claims_raw.strip()] if claims_raw.strip() else []
    elif isinstance(claims_raw, Sequence):
        claims = [str(c).strip() for c in claims_raw if str(c).strip()]
    else:
        claims = []
    return {
        "cause_key": str(m_obs.get("cause_key") or "general").strip(),
        "cause_raw": str(m_obs.get("cause_raw") or m_obs.get("cause") or "").strip(),
        "plaintiff_claims_list": claims,
    }


# ---------------------------------------------------------------------------
# Stage 1 Information-Wall Pre-Filter (Self-Contained Gating & Statute Scrub)
# ---------------------------------------------------------------------------

_CORE_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_ANAPHORA_CUES = (
    "是的", "对的", "没错", "属实", "确实", "没有", "不是", "不认可", "同意", "不同意",
    "该", "这个", "那个", "上述", "前述", "那天", "那次", "那笔", "此事", "如此", "这样", "那样",
)
_CONCRETE_DOMAIN_CUES = (
    "合同", "协议", "借条", "欠条", "押金", "定金", "租金", "房租", "本金", "利息", "利率",
    "月息", "货款", "交货", "质量", "工资", "薪资", "加班", "社保", "离职", "辞退", "仲裁",
    "事故", "交警", "主责", "次责", "全责", "同责", "交强险", "商业险", "免责", "维修",
    "医疗", "误工", "营运", "调解", "和解", "保证", "担保", "代偿", "转账", "微信", "发票",
    "元", "万元", "年", "月", "日", "天", "%",
)
_STATUTE_CITE_PHRASE_RE = re.compile(
    r"(?:根据|依照|依据|按照|参照)?\s*"
    r"(?:《[^》\n]{2,60}》|(?:中华人民共和国)?(?:民法典|劳动合同法|劳动法|道路交通安全法|保险法|司法解释))"
    r"(?:\s*第[一二三四五六七八九十百千零〇两0-9]+条(?:第[一二三四五六七八九十0-9]+款)?(?:第[一二三四五六七八九十0-9]+项)?)?"
    r"(?:(?:、|和|及)第[一二三四五六七八九十百千零〇两0-9]+条(?:第[一二三四五六七八九十0-9]+款)?)*"
    r"(?:(?:关于[^，,。？?；;\n]{1,24})?(?:之|的)?规定)?[，,：:]?"
)


def _is_elliptical_litigant_reply(text: str) -> bool:
    """Return True iff a litigant reply is brief/anaphoric and needs <judge_ask>
    context to resolve its factual antecedent.
    """
    s = str(text or "").strip()
    n_core = len(_CORE_CHAR_RE.findall(s))
    if n_core < 15:
        return True
    if n_core < 28:
        has_anaphora = any(cue in s for cue in _ANAPHORA_CUES)
        concrete_hits = sum(1 for cue in _CONCRETE_DOMAIN_CUES if cue in s)
        if has_anaphora and concrete_hits < 2:
            return True
    return False


def _scrub_statutory_framing(ask_text: str) -> str:
    """Remove statutory citation boilerplate from <judge_ask> retained for ellipsis resolution."""
    cleaned = _STATUTE_CITE_PHRASE_RE.sub("", str(ask_text or ""))
    cleaned = re.sub(r"^[，,、；;：:\s]+", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
    return cleaned if cleaned else str(ask_text or "").strip()


def _build_extractor_turns(
    stripped_turns: Sequence[Mapping[str, str]],
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    """Apply deterministic self-contained litigant gating so judge wording cannot
    contaminate Stage-1 fact extraction on self-contained replies, while retaining
    statute-scrubbed <judge_ask> strictly for elliptical replies.
    """
    extractor_turns: List[Dict[str, str]] = []
    gating_log: List[Dict[str, Any]] = []
    n = len(stripped_turns)
    i = 0
    while i < n:
        turn = stripped_turns[i]
        role = turn.get("role", "")
        text = turn.get("text", "")
        if role == "judge_ask":
            # Look ahead for immediately following litigant reply
            if i + 1 < n and stripped_turns[i + 1].get("role") == "litigant":
                lit_text = stripped_turns[i + 1].get("text", "")
                if _is_elliptical_litigant_reply(lit_text):
                    scrubbed_ask = _scrub_statutory_framing(text)
                    extractor_turns.append({"role": "judge_ask", "text": scrubbed_ask})
                    gating_log.append({
                        "turn_index": i,
                        "judge_ask_included": True,
                        "reason": "elliptical_litigant_reply_statute_scrubbed",
                    })
                else:
                    gating_log.append({
                        "turn_index": i,
                        "judge_ask_included": False,
                        "reason": "self_contained_litigant_reply_masked_judge_ask",
                    })
            else:
                gating_log.append({
                    "turn_index": i,
                    "judge_ask_included": False,
                    "reason": "orphan_judge_ask_without_litigant_reply",
                })
        elif role == "litigant":
            extractor_turns.append({"role": "litigant", "text": text})
        i += 1
    return extractor_turns, gating_log


# ---------------------------------------------------------------------------
# Stage 1 Extractor (Strict Information Wall)
# ---------------------------------------------------------------------------

class FactExtractor:
    """Stage-1 Fact Extractor $\\mathrm{Extract}(h_{\\text{fact}})$.

    HARD INFORMATION WALL:
    - Always runs ``strip_non_factual_tags`` first to eliminate ``<think>``,
      ``<retrieve>``, ``<evidence>``, and all non-factual metadata.
    - Applies deterministic self-contained litigant gating: masks ``<judge_ask>``
      on self-contained litigant replies and scrubs statutory citations on
      elliptical replies so judge phrasing cannot contaminate factual extraction.
    - Prompt contains ONLY gated dialogue turns and the closed cause attribute
      vocabulary (ZERO access to ``f0``, ``hidden_facts``, or ``y_star``).
    - Keeps ``verbatim_quotes`` exclusively inside ``audit_record``, NEVER inside
      the returned canonical 4-tuple list.
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        *,
        role: str = "simulator_heldout",
        cache: Optional[ExactHashCache] = None,
        max_output_tokens: int = 1200,
        max_parse_retries: int = 2,
    ) -> None:
        self.client: LLMClient = client if client is not None else CommercialLLMClient()
        self.role = role
        self.cache = cache if cache is not None else ExactHashCache()
        self.max_output_tokens = int(max_output_tokens)
        self.max_parse_retries = int(max_parse_retries)
        self._prompt_sha = _sha256_text(
            FACT_EXTRACTOR_SYSTEM_PROMPT + "\n---\n" + FACT_EXTRACTOR_USER_TEMPLATE
        )

    def extract(
        self,
        dialogue_turns: Sequence[Mapping[str, Any]],
        cause_key: Optional[str] = None,
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        stripped_turns = strip_non_factual_tags(dialogue_turns)
        litigant_texts = [t["text"] for t in stripped_turns if t["role"] == "litigant"]
        litigant_corpus = "\n".join(litigant_texts)
        extractor_turns, ellipsis_gating = _build_extractor_turns(stripped_turns)

        effective_cause = cause_key if cause_key else "general"
        allowed_attrs = list(get_allowed_attributes(cause_key))
        input_payload = {
            "schema_version": CANONICAL_SCHEMA_VERSION,
            "cause_key": effective_cause,
            "allowed_attributes": allowed_attrs,
            "extractor_turns": extractor_turns,
        }
        input_hash = ExactHashCache.make_key(
            "fact_extractor", self.role, self._prompt_sha, input_payload
        )

        # Deterministic short-circuit if no litigant utterance exists at all
        if not litigant_texts:
            audit_empty: Dict[str, Any] = {
                "component": "fact_extractor",
                "role": self.role,
                "cause_key": effective_cause,
                "stripped_turns": stripped_turns,
                "extractor_turns": extractor_turns,
                "ellipsis_gating": ellipsis_gating,
                "verbatim_quotes": [],
                "grounding_checks": [],
                "grounding_rate": 1.0,
                "raw_model_json": {"propositions": []},
                "input_hash": input_hash,
                "cache_hit": False,
                "short_circuited": True,
                "usage": {},
                "model_meta": {},
            }
            return [], audit_empty

        cached = self.cache.get(input_hash)
        if cached is not None:
            _notify_cache_hit(
                self.client,
                component="fact_extractor",
                role=self.role,
                input_hash=input_hash,
                response_model=cached.get("audit_record", {}).get("model_meta", {}).get("response_model"),
            )
            audit = dict(cached["audit_record"])
            audit["stripped_turns"] = stripped_turns
            audit["ellipsis_gating"] = ellipsis_gating
            audit["cache_hit"] = True
            return list(cached["f_raw"]), audit

        user_prompt = FACT_EXTRACTOR_USER_TEMPLATE.format(
            cause_key=effective_cause,
            allowed_attributes_block=_format_allowed_attributes(cause_key),
            dialogue_block=_format_dialogue_turns(extractor_turns),
        )
        messages = [
            {"role": "system", "content": FACT_EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        parsed, model_meta = _call_json_llm(
            self.client,
            self.role,
            messages,
            max_output_tokens=self.max_output_tokens,
            max_parse_retries=self.max_parse_retries,
        )

        raw_items = parsed.get("propositions")
        if raw_items is None and isinstance(parsed.get("facts"), list):
            raw_items = parsed.get("facts")
        if not isinstance(raw_items, list):
            raw_items = []

        f_raw_normalized: List[Dict[str, str]] = []
        verbatim_quotes: List[Optional[str]] = []
        grounding_checks: List[Dict[str, Any]] = []

        for idx, item in enumerate(raw_items):
            if not isinstance(item, Mapping):
                continue
            prop, quote = split_proposition_and_quote(item, cause_key=cause_key)
            f_raw_normalized.append(prop)
            verbatim_quotes.append(quote)
            grounded, match_type = quote_in_text(quote, litigant_corpus)
            grounding_checks.append({
                "index": idx,
                "proposition": prop,
                "verbatim_quote": quote,
                "grounded_in_litigant": grounded,
                "match_type": match_type,
            })

        total_q = len(grounding_checks)
        matched_q = sum(1 for c in grounding_checks if c["grounded_in_litigant"])
        grounding_rate = round(matched_q / total_q, 6) if total_q > 0 else 1.0

        audit_record: Dict[str, Any] = {
            "component": "fact_extractor",
            "role": self.role,
            "cause_key": effective_cause,
            "stripped_turns": stripped_turns,
            "extractor_turns": extractor_turns,
            "ellipsis_gating": ellipsis_gating,
            "verbatim_quotes": verbatim_quotes,
            "grounding_checks": grounding_checks,
            "grounding_rate": grounding_rate,
            "raw_model_json": parsed,
            "input_hash": input_hash,
            "cache_hit": False,
            "short_circuited": False,
            "usage": model_meta.get("usage", {}),
            "model_meta": model_meta,
        }

        self.cache.set(
            input_hash,
            {"f_raw": f_raw_normalized, "audit_record": audit_record},
        )
        return f_raw_normalized, audit_record


# ---------------------------------------------------------------------------
# Combined Two-Stage Canonical Mediation Pipeline (Dedup o Extract)
# ---------------------------------------------------------------------------

class CanonicalMediationPipeline:
    """Two-stage canonicalization pipeline $\\mathrm{Dedup}(\\mathrm{Extract}(h_{\\text{fact}}), F_0(c_0))$.

    Guarantees:
    - Stage 1 (``FactExtractor``) NEVER receives ``f0``;
    - Stage 2 (``dedup_propositions``) deterministically removes internal & ``f0``
      duplicates and canonically sorts ``f_new``;
    - ``f_new`` contains ONLY strict 4-tuple dicts (ZERO verbatim quotes leaked into $I_{\\text{judge}}$).
    """

    def __init__(
        self,
        extractor: Optional[FactExtractor] = None,
        *,
        client: Optional[LLMClient] = None,
        extractor_role: str = "simulator_heldout",
        cache: Optional[ExactHashCache] = None,
    ) -> None:
        if extractor is not None:
            self.extractor = extractor
        else:
            self.extractor = FactExtractor(
                client=client,
                role=extractor_role,
                cache=cache,
            )

    def canonicalize(
        self,
        dialogue_turns: Sequence[Mapping[str, Any]],
        f0: Sequence[Mapping[str, Any]],
        cause_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Hard separation: f0 is NEVER passed into Stage-1 Extractor
        f_raw, audit_record = self.extractor.extract(dialogue_turns, cause_key=cause_key)
        f_new, dedup_stats = dedup_propositions(f_raw, f0, cause_key=cause_key)
        return {
            "f_raw": f_raw,
            "f_new": f_new,
            "dedup_stats": dedup_stats,
            "audit_record": audit_record,
        }


# ---------------------------------------------------------------------------
# Scope-Based Litigant Simulator
# ---------------------------------------------------------------------------

class LitigantSimulator:
    """Stateless deterministic (T=0) scope-based civil litigant simulator."""

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        *,
        role: str = "simulator_plaintiff",
        cache: Optional[ExactHashCache] = None,
        max_output_tokens: int = 800,
        max_parse_retries: int = 2,
    ) -> None:
        self.client: LLMClient = client if client is not None else CommercialLLMClient()
        self.role = role
        self.cache = cache if cache is not None else ExactHashCache()
        self.max_output_tokens = int(max_output_tokens)
        self.max_parse_retries = int(max_parse_retries)
        self._prompt_sha = _sha256_text(
            LITIGANT_SIMULATOR_SYSTEM_PROMPT + "\n---\n" + LITIGANT_SIMULATOR_USER_TEMPLATE
        )

    def respond(
        self,
        case_record: Mapping[str, Any],
        h_fact: Sequence[Mapping[str, Any]],
        question: str,
    ) -> Dict[str, Any]:
        c0 = str(
            case_record.get("c0_brief")
            or case_record.get("c0")
            or case_record.get("c_0")
            or ""
        ).strip()
        m_obs = _normalize_m_obs(case_record.get("m_obs") or {
            "cause_key": case_record.get("cause_key", "general"),
            "cause_raw": case_record.get("cause_raw", ""),
            "plaintiff_claims_list": case_record.get("plaintiff_claims_list", []),
        })
        cause_key = m_obs["cause_key"] or None

        raw_hidden = case_record.get("hidden_facts")
        if raw_hidden is None:
            raw_hidden = case_record.get("f_star") or []

        hidden_items: List[Dict[str, Any]] = []
        valid_fact_ids: List[str] = []
        for idx, hf in enumerate(raw_hidden):
            if not isinstance(hf, Mapping):
                continue
            fid = str(hf.get("fact_id") or f"F{idx + 1}").strip()
            valid_fact_ids.append(fid)
            prop = normalize_proposition(hf, cause_key=cause_key)
            hidden_items.append({
                "fact_id": fid,
                "description": str(hf.get("description") or "").strip(),
                "proposition": prop,
                "verbatim_quote": str(hf.get("verbatim_quote") or "").strip(),
            })

        raw_facts_ref = str(
            case_record.get("raw_facts_reference")
            or case_record.get("court_facts")
            or case_record.get("raw_facts")
            or ""
        ).strip()
        if len(raw_facts_ref) > 1200:
            raw_facts_ref = raw_facts_ref[:1200].rstrip() + "…"

        stripped_history = strip_non_factual_tags(h_fact or [])
        q_clean = str(question or "").strip()

        input_payload = {
            "schema_version": CANONICAL_SCHEMA_VERSION,
            "c0": c0,
            "m_obs": m_obs,
            "hidden_facts": hidden_items,
            "raw_facts_reference": raw_facts_ref,
            "h_fact": stripped_history,
            "question": q_clean,
        }
        input_hash = ExactHashCache.make_key(
            "litigant_simulator", self.role, self._prompt_sha, input_payload
        )

        cached = self.cache.get(input_hash)
        if cached is not None:
            _notify_cache_hit(
                self.client,
                component="litigant_simulator",
                role=self.role,
                input_hash=input_hash,
                response_model=cached.get("model_meta", {}).get("response_model"),
            )
            out = dict(cached)
            out["cache_hit"] = True
            return out

        hf_lines = []
        for item in hidden_items:
            p = item["proposition"]
            desc = item["description"] or f"{p['party_role']}.{p['fact_attribute']}={p['normalized_value']}({p['polarity']})"
            quote_part = f" | 原文参考：{item['verbatim_quote']}" if item["verbatim_quote"] else ""
            hf_lines.append(
                f"- [{item['fact_id']}] {desc} "
                f"({p['party_role']}, {p['fact_attribute']}, {p['normalized_value']}, {p['polarity']}){quote_part}"
            )

        user_prompt = LITIGANT_SIMULATOR_USER_TEMPLATE.format(
            m_obs_block=json.dumps(m_obs, ensure_ascii=False),
            c0_block=c0 or "（无庭前案情）",
            hidden_facts_block="\n".join(hf_lines) if hf_lines else "（无隐藏事实）",
            raw_facts_block=raw_facts_ref or "（无补充原始参考）",
            history_block=_format_dialogue_turns(stripped_history),
            question=q_clean,
        )
        messages = [
            {"role": "system", "content": LITIGANT_SIMULATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        parsed, model_meta = _call_json_llm(
            self.client,
            self.role,
            messages,
            max_output_tokens=self.max_output_tokens,
            max_parse_retries=self.max_parse_retries,
        )

        reply = str(parsed.get("litigant_reply") or parsed.get("reply") or "").strip()
        raw_ids = parsed.get("disclosed_fact_ids")
        if not isinstance(raw_ids, list):
            raw_ids = []
        valid_id_set = set(valid_fact_ids)
        disclosed_ids: List[str] = []
        seen_ids: set[str] = set()
        for rid in raw_ids:
            sid = str(rid).strip()
            if sid in valid_id_set and sid not in seen_ids:
                seen_ids.add(sid)
                disclosed_ids.append(sid)

        result: Dict[str, Any] = {
            "litigant_reply": reply,
            "disclosed_fact_ids": disclosed_ids,
            "in_scope_reasoning": str(parsed.get("in_scope_reasoning") or "").strip(),
            "input_hash": input_hash,
            "cache_hit": False,
            "usage": model_meta.get("usage", {}),
            "model_meta": model_meta,
        }
        self.cache.set(input_hash, result)
        return result


# ---------------------------------------------------------------------------
# Frozen Adjudicator (Canonical & Raw-h_fact Control Modes)
# ---------------------------------------------------------------------------

class FrozenAdjudicator:
    """Frozen LLM adjudicator $\\mathcal{J}_{\\text{ref}}(I_{\\text{judge}})$.

    - ``mode="canonical"`` (default): reads strictly ``(F_0, F_new, E_fixed, m_obs)``
      with ZERO dialogue transcript, ZERO verbatim quotes, and ZERO mid-trial ``<evidence>``.
    - ``mode="raw_h_fact"`` (Block B3a control): reads ``(F_0, stripped raw_h_fact, E_fixed, m_obs)``
      with bit-for-bit identical ``E_fixed`` serialization.
    - Transparently logs ``fallback_used=True`` if primary role fails and ``fallback_role`` is used.
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        *,
        role: str = "judge",
        fallback_role: Optional[str] = "simulator_heldout",
        cache: Optional[ExactHashCache] = None,
        max_output_tokens: int = 1000,
        max_parse_retries: int = 2,
    ) -> None:
        self.client: LLMClient = client if client is not None else CommercialLLMClient()
        self.role = role
        self.fallback_role = fallback_role
        self.cache = cache if cache is not None else ExactHashCache()
        self.max_output_tokens = int(max_output_tokens)
        self.max_parse_retries = int(max_parse_retries)
        self._canon_prompt_sha = _sha256_text(
            ADJUDICATOR_CANONICAL_SYSTEM_PROMPT + "\n---\n" + ADJUDICATOR_CANONICAL_USER_TEMPLATE
        )
        self._raw_prompt_sha = _sha256_text(
            ADJUDICATOR_RAW_SYSTEM_PROMPT + "\n---\n" + ADJUDICATOR_RAW_USER_TEMPLATE
        )

    def adjudicate(
        self,
        f0: Sequence[Mapping[str, Any]],
        f_new: Sequence[Mapping[str, Any]],
        e_fixed: Sequence[Mapping[str, Any]],
        m_obs: Mapping[str, Any],
        *,
        mode: str = "canonical",
        raw_h_fact: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if mode not in ("canonical", "raw_h_fact"):
            raise ValueError(f"Unsupported adjudicator mode: {mode!r} (expected 'canonical' or 'raw_h_fact')")

        m_obs_norm = _normalize_m_obs(m_obs or {})
        cause_key = m_obs_norm["cause_key"] or None

        # Strip strictly to canonical 4-tuples (zero verbatim_quote leakage!)
        f0_clean = [normalize_proposition(p, cause_key=cause_key) for p in (f0 or [])]
        e_fixed_block, e_fixed_items = _format_e_fixed_compact(e_fixed or [])

        if mode == "canonical":
            f_new_clean = [normalize_proposition(p, cause_key=cause_key) for p in (f_new or [])]
            prompt_sha = self._canon_prompt_sha
            input_payload: Dict[str, Any] = {
                "schema_version": CANONICAL_SCHEMA_VERSION,
                "mode": "canonical",
                "m_obs": m_obs_norm,
                "f0": f0_clean,
                "f_new": f_new_clean,
                "e_fixed": e_fixed_items,
            }
            system_prompt = ADJUDICATOR_CANONICAL_SYSTEM_PROMPT
            user_prompt = ADJUDICATOR_CANONICAL_USER_TEMPLATE.format(
                m_obs_block=json.dumps(m_obs_norm, ensure_ascii=False),
                f0_block=_format_propositions_compact(f0_clean),
                f_new_block=_format_propositions_compact(f_new_clean),
                e_fixed_block=e_fixed_block,
            )
        else:
            stripped_raw = strip_non_factual_tags(raw_h_fact or [])
            prompt_sha = self._raw_prompt_sha
            input_payload = {
                "schema_version": CANONICAL_SCHEMA_VERSION,
                "mode": "raw_h_fact",
                "m_obs": m_obs_norm,
                "f0": f0_clean,
                "raw_h_fact": stripped_raw,
                "e_fixed": e_fixed_items,
            }
            system_prompt = ADJUDICATOR_RAW_SYSTEM_PROMPT
            user_prompt = ADJUDICATOR_RAW_USER_TEMPLATE.format(
                m_obs_block=json.dumps(m_obs_norm, ensure_ascii=False),
                f0_block=_format_propositions_compact(f0_clean),
                raw_h_fact_block=_format_dialogue_turns(stripped_raw),
                e_fixed_block=e_fixed_block,
            )

        input_hash = ExactHashCache.make_key(
            f"frozen_adjudicator:{mode}", self.role, prompt_sha, input_payload
        )
        cached = self.cache.get(input_hash)
        if cached is not None:
            _notify_cache_hit(
                self.client,
                component=f"frozen_adjudicator:{mode}",
                role=self.role,
                input_hash=input_hash,
                response_model=cached.get("model_meta", {}).get("response_model"),
            )
            out = dict(cached)
            out["cache_hit"] = True
            return out

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        fallback_used = False
        primary_error: Optional[str] = None
        try:
            parsed, model_meta = _call_json_llm(
                self.client,
                self.role,
                messages,
                max_output_tokens=self.max_output_tokens,
                max_parse_retries=self.max_parse_retries,
            )
        except Exception as exc:
            primary_error = f"{type(exc).__name__}: {exc}"
            if self.fallback_role and self.fallback_role != self.role:
                parsed, model_meta = _call_json_llm(
                    self.client,
                    self.fallback_role,
                    messages,
                    max_output_tokens=self.max_output_tokens,
                    max_parse_retries=self.max_parse_retries,
                )
                fallback_used = True
                model_meta["primary_role_attempted"] = self.role
                model_meta["primary_error"] = primary_error
            else:
                raise

        overall_outcome = normalize_verdict_outcome(parsed.get("overall_outcome"))
        if overall_outcome not in VALID_VERDICT_OUTCOMES:
            overall_outcome = "dismissed"

        raw_claims = parsed.get("claim_verdicts")
        claims_from_obs = m_obs_norm["plaintiff_claims_list"]
        claim_verdicts: List[Dict[str, Any]] = []

        if isinstance(raw_claims, list) and raw_claims:
            for idx, cv in enumerate(raw_claims):
                if not isinstance(cv, Mapping):
                    continue
                c_idx = int(cv.get("claim_index", idx))
                c_text = str(
                    cv.get("claim_text")
                    or (claims_from_obs[c_idx] if 0 <= c_idx < len(claims_from_obs) else "")
                ).strip()
                c_out = normalize_verdict_outcome(cv.get("outcome", overall_outcome))
                claim_verdicts.append({
                    "claim_index": c_idx,
                    "claim_text": c_text,
                    "outcome": c_out,
                })
        elif claims_from_obs:
            for idx, c_text in enumerate(claims_from_obs):
                claim_verdicts.append({
                    "claim_index": idx,
                    "claim_text": c_text,
                    "outcome": overall_outcome,
                })
        else:
            claim_verdicts.append({
                "claim_index": 0,
                "claim_text": "原告全部诉讼请求",
                "outcome": overall_outcome,
            })

        result: Dict[str, Any] = {
            "overall_outcome": overall_outcome,
            "claim_verdicts": claim_verdicts,
            "rationale": str(parsed.get("rationale") or "").strip(),
            "mode": mode,
            "input_hash": input_hash,
            "cache_hit": False,
            "model_meta": model_meta,
            "usage": model_meta.get("usage", {}),
            "fallback_used": fallback_used,
        }
        self.cache.set(input_hash, result)
        return result
