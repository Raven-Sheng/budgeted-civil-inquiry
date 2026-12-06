"""Canonical 4-tuple fact schema, deterministic normalizers, Stage-2 deduplicator,
information-wall tag stripper, and scoring utilities for FMOC-AWR.

Strictly implements the two-stage Conditional Factual-Mediation Interface
($\\mathrm{Dedup} \\circ \\mathrm{Extract}$) defined in ``refine-logs/FINAL_PROPOSAL.md``
and ``refine-logs/EXPERIMENT_PLAN.md`` with zero network or LLM calls.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CANONICAL_SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Closed Controlled Vocabularies
# ---------------------------------------------------------------------------

VALID_PARTY_ROLES: Tuple[str, ...] = (
    "plaintiff",
    "defendant",
    "third_party",
    "insurer",
    "guarantor",
    "employer",
    "employee",
    "lessor",
    "lessee",
    "lender",
    "borrower",
    "buyer",
    "seller",
    "driver",
    "victim",
    "authority",
    "mutual",
    "other",
)
_VALID_PARTY_ROLE_SET = frozenset(VALID_PARTY_ROLES)

# Exact alias lookup (checked after lowercasing & stripping whitespace/punctuation)
PARTY_ROLE_ALIAS_MAP: Dict[str, str] = {
    # English / canonical
    "plaintiff": "plaintiff",
    "claimant": "plaintiff",
    "applicant": "plaintiff",
    "creditor_plaintiff": "plaintiff",
    "defendant": "defendant",
    "respondent": "defendant",
    "third_party": "third_party",
    "thirdparty": "third_party",
    "outsider": "third_party",
    "insurer": "insurer",
    "insurance_company": "insurer",
    "insurance": "insurer",
    "guarantor": "guarantor",
    "surety": "guarantor",
    "employer": "employer",
    "company": "employer",
    "employee": "employee",
    "worker": "employee",
    "laborer": "employee",
    "lessor": "lessor",
    "landlord": "lessor",
    "lessee": "lessee",
    "tenant": "lessee",
    "lender": "lender",
    "creditor": "lender",
    "borrower": "borrower",
    "debtor": "borrower",
    "buyer": "buyer",
    "purchaser": "buyer",
    "seller": "seller",
    "vendor": "seller",
    "supplier": "seller",
    "driver": "driver",
    "victim": "victim",
    "injured": "victim",
    "authority": "authority",
    "police": "authority",
    "traffic_police": "authority",
    "arbitration": "authority",
    "court": "authority",
    "mutual": "mutual",
    "both": "mutual",
    "both_parties": "mutual",
    "parties": "mutual",
    "other": "other",
    # Chinese exact aliases
    "原告": "plaintiff",
    "原告方": "plaintiff",
    "申请人": "plaintiff",
    "起诉人": "plaintiff",
    "上诉人": "plaintiff",
    "反诉被告": "plaintiff",
    "被告": "defendant",
    "被告方": "defendant",
    "被申请人": "defendant",
    "被上诉人": "defendant",
    "反诉原告": "defendant",
    "第三人": "third_party",
    "案外人": "third_party",
    "第三方": "third_party",
    "保险公司": "insurer",
    "保险人": "insurer",
    "承保公司": "insurer",
    "承保保险公司": "insurer",
    "交强险保险公司": "insurer",
    "商业险保险公司": "insurer",
    "财险公司": "insurer",
    "人保": "insurer",
    "担保人": "guarantor",
    "保证人": "guarantor",
    "连带保证人": "guarantor",
    "一般保证人": "guarantor",
    "连带责任保证人": "guarantor",
    "担保方": "guarantor",
    "用人单位": "employer",
    "雇主": "employer",
    "用工单位": "employer",
    "单位": "employer",
    "劳动者": "employee",
    "员工": "employee",
    "职工": "employee",
    "雇员": "employee",
    "工人": "employee",
    "出租人": "lessor",
    "出租方": "lessor",
    "房东": "lessor",
    "甲方出租人": "lessor",
    "承租人": "lessee",
    "承租方": "lessee",
    "租客": "lessee",
    "租户": "lessee",
    "出借人": "lender",
    "出借方": "lender",
    "债权人": "lender",
    "贷款人": "lender",
    "放贷人": "lender",
    "借款人": "borrower",
    "借款方": "borrower",
    "债务人": "borrower",
    "主债务人": "borrower",
    "买方": "buyer",
    "买受人": "buyer",
    "购买方": "buyer",
    "购货方": "buyer",
    "需方": "buyer",
    "采购方": "buyer",
    "卖方": "seller",
    "出卖人": "seller",
    "供货方": "seller",
    "供方": "seller",
    "销售方": "seller",
    "驾驶人": "driver",
    "驾驶员": "driver",
    "司机": "driver",
    "肇事司机": "driver",
    "肇事驾驶人": "driver",
    "侵权人": "driver",
    "受害人": "victim",
    "伤者": "victim",
    "被侵权人": "victim",
    "死者": "victim",
    "交警部门": "authority",
    "交警大队": "authority",
    "交警": "authority",
    "交通警察": "authority",
    "公安交警": "authority",
    "公安机关": "authority",
    "派出所": "authority",
    "劳动仲裁委": "authority",
    "仲裁委": "authority",
    "仲裁委员会": "authority",
    "人社局": "authority",
    "行政机关": "authority",
    "鉴定机构": "authority",
    "双方": "mutual",
    "双方当事人": "mutual",
    "原被告": "mutual",
    "原被告双方": "mutual",
    "原、被告": "mutual",
    "原、被告双方": "mutual",
    "甲乙双方": "mutual",
    "各方": "mutual",
    "共同": "mutual",
    "其他": "other",
}

# Ordered substring match rules for free-form party strings like "原告张荣" or "被告保险公司"
_PARTY_ROLE_SUBSTRING_RULES: Tuple[Tuple[str, str], ...] = (
    ("原被告", "mutual"),
    ("原、被告", "mutual"),
    ("双方", "mutual"),
    ("甲乙双方", "mutual"),
    ("交警", "authority"),
    ("仲裁委", "authority"),
    ("人社", "authority"),
    ("鉴定机构", "authority"),
    ("公安", "authority"),
    ("保险", "insurer"),
    ("财险", "insurer"),
    ("交强险", "insurer"),
    ("商业险", "insurer"),
    ("保证人", "guarantor"),
    ("担保人", "guarantor"),
    ("担保方", "guarantor"),
    ("第三人", "third_party"),
    ("案外人", "third_party"),
    ("用人单位", "employer"),
    ("用工单位", "employer"),
    ("雇主", "employer"),
    ("劳动者", "employee"),
    ("员工", "employee"),
    ("职工", "employee"),
    ("出租人", "lessor"),
    ("出租方", "lessor"),
    ("房东", "lessor"),
    ("承租人", "lessee"),
    ("承租方", "lessee"),
    ("租客", "lessee"),
    ("出借人", "lender"),
    ("出借方", "lender"),
    ("借款人", "borrower"),
    ("主债务人", "borrower"),
    ("买受人", "buyer"),
    ("买方", "buyer"),
    ("购货方", "buyer"),
    ("出卖人", "seller"),
    ("卖方", "seller"),
    ("供货方", "seller"),
    ("驾驶人", "driver"),
    ("驾驶员", "driver"),
    ("司机", "driver"),
    ("受害人", "victim"),
    ("被侵权人", "victim"),
    ("原告", "plaintiff"),
    ("申请人", "plaintiff"),
    ("被告", "defendant"),
    ("被申请人", "defendant"),
)

VALID_POLARITIES: Tuple[str, ...] = ("affirmed", "denied", "disputed", "unknown")
_VALID_POLARITY_SET = frozenset(VALID_POLARITIES)

POLARITY_ALIAS_MAP: Dict[str, str] = {
    "affirmed": "affirmed",
    "affirm": "affirmed",
    "confirmed": "affirmed",
    "confirm": "affirmed",
    "true": "affirmed",
    "yes": "affirmed",
    "positive": "affirmed",
    "established": "affirmed",
    "admitted": "affirmed",
    "肯定": "affirmed",
    "确认": "affirmed",
    "认可": "affirmed",
    "属实": "affirmed",
    "成立": "affirmed",
    "存在": "affirmed",
    "承认": "affirmed",
    "是": "affirmed",
    "事实成立": "affirmed",
    "denied": "denied",
    "deny": "denied",
    "false": "denied",
    "no": "denied",
    "negative": "denied",
    "refuted": "denied",
    "rejected": "denied",
    "absent": "denied",
    "否定": "denied",
    "否认": "denied",
    "不认可": "denied",
    "不属实": "denied",
    "不存在": "denied",
    "未发生": "denied",
    "未成立": "denied",
    "拒绝": "denied",
    "否": "denied",
    "无": "denied",
    "disputed": "disputed",
    "dispute": "disputed",
    "contested": "disputed",
    "conflicting": "disputed",
    "争议": "disputed",
    "有争议": "disputed",
    "存在争议": "disputed",
    "存疑": "disputed",
    "各执一词": "disputed",
    "存在分歧": "disputed",
    "未达成一致": "disputed",
    "unknown": "unknown",
    "unclear": "unknown",
    "unmentioned": "unknown",
    "not_stated": "unknown",
    "none": "unknown",
    "null": "unknown",
    "未知": "unknown",
    "不明": "unknown",
    "不清楚": "unknown",
    "未说明": "unknown",
    "无法确定": "unknown",
}

VALID_VERDICT_OUTCOMES: Tuple[str, ...] = (
    "supported",
    "partially_supported",
    "dismissed",
)
_VALID_VERDICT_OUTCOME_SET = frozenset(VALID_VERDICT_OUTCOMES)

VERDICT_OUTCOME_ALIAS_MAP: Dict[str, str] = {
    "supported": "supported",
    "fully_supported": "supported",
    "full_support": "supported",
    "granted": "supported",
    "upheld": "supported",
    "支持": "supported",
    "全部支持": "supported",
    "予以支持": "supported",
    "支持诉讼请求": "supported",
    "partially_supported": "partially_supported",
    "partial_support": "partially_supported",
    "partial": "partially_supported",
    "partially_granted": "partially_supported",
    "部分支持": "partially_supported",
    "部分予以支持": "partially_supported",
    "dismissed": "dismissed",
    "rejected": "dismissed",
    "denied": "dismissed",
    "unsupported": "dismissed",
    "驳回": "dismissed",
    "全部驳回": "dismissed",
    "予以驳回": "dismissed",
    "驳回诉讼请求": "dismissed",
    "不予支持": "dismissed",
    "不支持": "dismissed",
}

# ---------------------------------------------------------------------------
# Closed Cause-Indexed Attribute Vocabulary (6 Causes + General)
# ---------------------------------------------------------------------------

CAUSE_ATTRIBUTE_VOCAB: Dict[str, Tuple[str, ...]] = {
    "general": (
        "written_contract",
        "contract_effective_date",
        "payment_amount",
        "payment_overdue",
        "settlement_agreement",
        "limitation_interruption",
        "evidence_receipt_or_transfer",
        "breach_or_default_notice",
        "liquidated_damages_or_penalty",
        "other_material_fact",
    ),
    "private_lending": (
        "written_contract",
        "contract_effective_date",
        "principal_amount",
        "fund_disbursement_verified",
        "interest_rate",
        "pre_deducted_interest",
        "repayment_deadline",
        "repayment_made",
        "payment_overdue",
        "loan_purpose_or_legality",
        "joint_marital_debt",
        "liquidated_damages_or_penalty",
        "limitation_interruption",
        "evidence_receipt_or_transfer",
        "other_material_fact",
    ),
    "sales_contract": (
        "written_contract",
        "contract_effective_date",
        "subject_goods_and_price",
        "delivery_completed",
        "delivery_date_or_delay",
        "inspection_period_agreed",
        "quality_defect_notice",
        "payment_amount",
        "payment_overdue",
        "invoice_or_reconciliation",
        "deposit_amount",
        "liquidated_damages_or_penalty",
        "limitation_interruption",
        "evidence_receipt_or_transfer",
        "other_material_fact",
    ),
    "labor_dispute": (
        "labor_relationship",
        "written_labor_contract",
        "employment_start_or_end_date",
        "wage_standard",
        "wage_arrears",
        "overtime_or_leave",
        "termination_reason",
        "termination_procedure_notice",
        "economic_compensation_or_indemnity",
        "social_insurance_status",
        "work_injury_recognition",
        "arbitration_filing_date",
        "settlement_agreement",
        "limitation_interruption",
        "evidence_receipt_or_transfer",
        "other_material_fact",
    ),
    "lease_contract": (
        "written_contract",
        "contract_effective_date",
        "lease_term",
        "rent_amount_and_schedule",
        "rent_arrears",
        "deposit_amount",
        "deposit_refund_condition",
        "premises_handover_status",
        "lease_termination_notice",
        "sublease_or_consent",
        "renovation_or_property_damage",
        "liquidated_damages_or_penalty",
        "settlement_agreement",
        "evidence_receipt_or_transfer",
        "other_material_fact",
    ),
    "motor_vehicle_tort": (
        "accident_date",
        "accident_fault_ratio",
        "driver_and_owner_status",
        "compulsory_insurance_coverage",
        "commercial_insurance_coverage",
        "insurer_exclusion_notice",
        "medical_or_repair_loss",
        "operating_loss_or_wages",
        "disability_or_nursing_loss",
        "vehicle_ownership_or_operation",
        "advance_payment_made",
        "settlement_agreement",
        "limitation_interruption",
        "evidence_receipt_or_transfer",
        "other_material_fact",
    ),
    "suretyship_guarantee": (
        "guarantee_contract",
        "contract_effective_date",
        "principal_amount",
        "guarantee_mode",
        "guarantee_period",
        "guarantee_scope",
        "principal_debt_default",
        "creditor_demand_within_period",
        "debt_modification_consent",
        "corporate_guarantee_resolution",
        "subrogation_payment",
        "repayment_made",
        "limitation_interruption",
        "evidence_receipt_or_transfer",
        "other_material_fact",
    ),
}

ALL_CANONICAL_ATTRIBUTES: frozenset[str] = frozenset(
    attr for attrs in CAUSE_ATTRIBUTE_VOCAB.values() for attr in attrs
)

# Rich Chinese/English exact synonym alias map -> canonical attribute
ATTRIBUTE_ALIAS_MAP: Dict[str, str] = {
    # Written contract & effective date
    "written_agreement": "written_contract",
    "contract_signed": "written_contract",
    "contract_exists": "written_contract",
    "iou_exists": "written_contract",
    "书面合同": "written_contract",
    "合同签订": "written_contract",
    "签订合同": "written_contract",
    "借条": "written_contract",
    "欠条": "written_contract",
    "借款协议": "written_contract",
    "借款合同": "written_contract",
    "买卖合同": "written_contract",
    "购销合同": "written_contract",
    "租赁合同": "written_contract",
    "书面协议": "written_contract",
    "电子合同": "written_contract",
    "微信合同": "written_contract",
    "合同成立": "written_contract",
    "contract_date": "contract_effective_date",
    "signing_date": "contract_effective_date",
    "loan_date": "contract_effective_date",
    "合同日期": "contract_effective_date",
    "签订日期": "contract_effective_date",
    "签约日期": "contract_effective_date",
    "合同生效日期": "contract_effective_date",
    "借款日期": "contract_effective_date",
    "出借日期": "contract_effective_date",
    "交易日期": "contract_effective_date",
    # Private lending
    "loan_amount": "principal_amount",
    "loan_principal": "principal_amount",
    "principal": "principal_amount",
    "debt_principal": "principal_amount",
    "借款本金": "principal_amount",
    "本金": "principal_amount",
    "借款金额": "principal_amount",
    "出借金额": "principal_amount",
    "主债权金额": "principal_amount",
    "主债权本金": "principal_amount",
    "fund_delivery": "fund_disbursement_verified",
    "actual_disbursement": "fund_disbursement_verified",
    "实际出借": "fund_disbursement_verified",
    "款项交付": "fund_disbursement_verified",
    "借款交付": "fund_disbursement_verified",
    "实际放款": "fund_disbursement_verified",
    "现金交付": "fund_disbursement_verified",
    "loan_interest_rate": "interest_rate",
    "agreed_interest_rate": "interest_rate",
    "interest": "interest_rate",
    "利率": "interest_rate",
    "年利率": "interest_rate",
    "月利率": "interest_rate",
    "月息": "interest_rate",
    "利息约定": "interest_rate",
    "约定利率": "interest_rate",
    "利息标准": "interest_rate",
    "砍头息": "pre_deducted_interest",
    "预先扣除利息": "pre_deducted_interest",
    "预扣利息": "pre_deducted_interest",
    "due_date": "repayment_deadline",
    "maturity_date": "repayment_deadline",
    "还款期限": "repayment_deadline",
    "还款日期": "repayment_deadline",
    "到期日": "repayment_deadline",
    "约定还款日": "repayment_deadline",
    "借款期限": "repayment_deadline",
    "repaid_amount": "repayment_made",
    "repayment_amount": "repayment_made",
    "partial_repayment": "repayment_made",
    "已还款": "repayment_made",
    "还款金额": "repayment_made",
    "已偿还": "repayment_made",
    "已归还": "repayment_made",
    "已还本息": "repayment_made",
    "还款事实": "repayment_made",
    "借款用途": "loan_purpose_or_legality",
    "资金来源": "loan_purpose_or_legality",
    "套取金融机构贷款转贷": "loan_purpose_or_legality",
    "职业放贷": "loan_purpose_or_legality",
    "夫妻共同债务": "joint_marital_debt",
    "配偶追认": "joint_marital_debt",
    "家庭日常生活需要": "joint_marital_debt",
    # Sales contract
    "goods_price": "subject_goods_and_price",
    "contract_price": "subject_goods_and_price",
    "标的物": "subject_goods_and_price",
    "货物名称": "subject_goods_and_price",
    "货物单价": "subject_goods_and_price",
    "合同总价": "subject_goods_and_price",
    "货款总额": "subject_goods_and_price",
    "goods_delivered": "delivery_completed",
    "delivery_status": "delivery_completed",
    "货物交付": "delivery_completed",
    "交货完成": "delivery_completed",
    "已交货": "delivery_completed",
    "已送货": "delivery_completed",
    "签收货物": "delivery_completed",
    "交货时间": "delivery_date_or_delay",
    "逾期交货": "delivery_date_or_delay",
    "迟延交货": "delivery_date_or_delay",
    "检验期间": "inspection_period_agreed",
    "验收期限": "inspection_period_agreed",
    "quality_objection": "quality_defect_notice",
    "defect_notice": "quality_defect_notice",
    "quality_issue": "quality_defect_notice",
    "质量异议": "quality_defect_notice",
    "质量问题": "quality_defect_notice",
    "质量瑕疵": "quality_defect_notice",
    "瑕疵通知": "quality_defect_notice",
    "质量不合格": "quality_defect_notice",
    "paid_amount": "payment_amount",
    "amount_paid": "payment_amount",
    "已付货款": "payment_amount",
    "付款金额": "payment_amount",
    "支付金额": "payment_amount",
    "已付款": "payment_amount",
    "货款金额": "payment_amount",
    "unpaid_amount": "payment_overdue",
    "overdue_payment": "payment_overdue",
    "欠付货款": "payment_overdue",
    "尚欠货款": "payment_overdue",
    "逾期付款": "payment_overdue",
    "逾期未还": "payment_overdue",
    "欠款金额": "payment_overdue",
    "对账单": "invoice_or_reconciliation",
    "结算单": "invoice_or_reconciliation",
    "开具发票": "invoice_or_reconciliation",
    "增值税发票": "invoice_or_reconciliation",
    # Lease contract
    "security_deposit": "deposit_amount",
    "deposit": "deposit_amount",
    "押金": "deposit_amount",
    "押金金额": "deposit_amount",
    "保证金": "deposit_amount",
    "租赁押金": "deposit_amount",
    "定金": "deposit_amount",
    "定金金额": "deposit_amount",
    "预付款": "deposit_amount",
    "deposit_refund": "deposit_refund_condition",
    "refund_condition": "deposit_refund_condition",
    "押金退还": "deposit_refund_condition",
    "押金退还条件": "deposit_refund_condition",
    "退还押金": "deposit_refund_condition",
    "押金不退": "deposit_refund_condition",
    "押金扣留": "deposit_refund_condition",
    "缔约过失": "deposit_refund_condition",
    "lease_duration": "lease_term",
    "rental_period": "lease_term",
    "租期": "lease_term",
    "租赁期限": "lease_term",
    "租赁期间": "lease_term",
    "rent_standard": "rent_amount_and_schedule",
    "monthly_rent": "rent_amount_and_schedule",
    "租金标准": "rent_amount_and_schedule",
    "月租金": "rent_amount_and_schedule",
    "年租金": "rent_amount_and_schedule",
    "租金支付方式": "rent_amount_and_schedule",
    "unpaid_rent": "rent_arrears",
    "overdue_rent": "rent_arrears",
    "欠租": "rent_arrears",
    "欠付租金": "rent_arrears",
    "拖欠租金": "rent_arrears",
    "租金欠款": "rent_arrears",
    "房屋交付": "premises_handover_status",
    "腾退房屋": "premises_handover_status",
    "交还房屋": "premises_handover_status",
    "交还钥匙": "premises_handover_status",
    "搬离房屋": "premises_handover_status",
    "占用房屋": "premises_handover_status",
    "termination_notice": "lease_termination_notice",
    "early_termination": "lease_termination_notice",
    "退租通知": "lease_termination_notice",
    "解除租赁通知": "lease_termination_notice",
    "提前退租": "lease_termination_notice",
    "提前解约": "lease_termination_notice",
    "不再租赁": "lease_termination_notice",
    "转租": "sublease_or_consent",
    "同意转租": "sublease_or_consent",
    "装修损失": "renovation_or_property_damage",
    "装饰装修": "renovation_or_property_damage",
    "房屋损坏": "renovation_or_property_damage",
    "物业费水电费": "renovation_or_property_damage",
    # Labor dispute
    "employment_relationship": "labor_relationship",
    "劳动关系": "labor_relationship",
    "事实劳动关系": "labor_relationship",
    "存在劳动关系": "labor_relationship",
    "用工关系": "labor_relationship",
    "labor_contract": "written_labor_contract",
    "written_employment_contract": "written_labor_contract",
    "书面劳动合同": "written_labor_contract",
    "签订劳动合同": "written_labor_contract",
    "未签劳动合同": "written_labor_contract",
    "入职日期": "employment_start_or_end_date",
    "离职日期": "employment_start_or_end_date",
    "入职时间": "employment_start_or_end_date",
    "离职时间": "employment_start_or_end_date",
    "工资标准": "wage_standard",
    "月薪": "wage_standard",
    "薪资标准": "wage_standard",
    "unpaid_wages": "wage_arrears",
    "salary_arrears": "wage_arrears",
    "欠薪": "wage_arrears",
    "拖欠工资": "wage_arrears",
    "未发工资": "wage_arrears",
    "工资差额": "wage_arrears",
    "欠发工资": "wage_arrears",
    "overtime": "overtime_or_leave",
    "annual_leave": "overtime_or_leave",
    "加班": "overtime_or_leave",
    "加班费": "overtime_or_leave",
    "未休年假": "overtime_or_leave",
    "年休假": "overtime_or_leave",
    "dismissal_reason": "termination_reason",
    "resignation_reason": "termination_reason",
    "解除原因": "termination_reason",
    "离职原因": "termination_reason",
    "辞退原因": "termination_reason",
    "违法解除": "termination_reason",
    "被迫离职": "termination_reason",
    "解除通知": "termination_procedure_notice",
    "通知工会": "termination_procedure_notice",
    "辞职申请": "termination_procedure_notice",
    "经济补偿金": "economic_compensation_or_indemnity",
    "赔偿金": "economic_compensation_or_indemnity",
    "双倍工资": "economic_compensation_or_indemnity",
    "二倍工资": "economic_compensation_or_indemnity",
    "social_security": "social_insurance_status",
    "social_insurance": "social_insurance_status",
    "社会保险": "social_insurance_status",
    "社保": "social_insurance_status",
    "缴纳社保": "social_insurance_status",
    "工伤认定": "work_injury_recognition",
    "伤残等级": "work_injury_recognition",
    "停工留薪期": "work_injury_recognition",
    "申请仲裁时间": "arbitration_filing_date",
    "劳动仲裁": "arbitration_filing_date",
    # Motor vehicle tort
    "crash_date": "accident_date",
    "incident_date": "accident_date",
    "事故日期": "accident_date",
    "事故时间": "accident_date",
    "事故发生时间": "accident_date",
    "交通事故时间": "accident_date",
    "fault_ratio": "accident_fault_ratio",
    "liability_ratio": "accident_fault_ratio",
    "事故责任": "accident_fault_ratio",
    "责任认定": "accident_fault_ratio",
    "责任比例": "accident_fault_ratio",
    "责任划分": "accident_fault_ratio",
    "驾驶人身份": "driver_and_owner_status",
    "无证驾驶": "driver_and_owner_status",
    "酒驾": "driver_and_owner_status",
    "未成年人驾驶": "driver_and_owner_status",
    "职务行为": "driver_and_owner_status",
    "compulsory_insurance": "compulsory_insurance_coverage",
    "交强险": "compulsory_insurance_coverage",
    "交强险承保": "compulsory_insurance_coverage",
    "交强险赔付": "compulsory_insurance_coverage",
    "交强险限额": "compulsory_insurance_coverage",
    "commercial_insurance": "commercial_insurance_coverage",
    "商业险": "commercial_insurance_coverage",
    "商业三者险": "commercial_insurance_coverage",
    "商业第三者责任险": "commercial_insurance_coverage",
    "商业险限额": "commercial_insurance_coverage",
    "免责条款": "insurer_exclusion_notice",
    "免责提示": "insurer_exclusion_notice",
    "明确说明义务": "insurer_exclusion_notice",
    "提示说明义务": "insurer_exclusion_notice",
    "medical_expense": "medical_or_repair_loss",
    "repair_cost": "medical_or_repair_loss",
    "repair_loss": "medical_or_repair_loss",
    "医疗费": "medical_or_repair_loss",
    "维修费": "medical_or_repair_loss",
    "修车费": "medical_or_repair_loss",
    "车辆维修费": "medical_or_repair_loss",
    "评估费": "medical_or_repair_loss",
    "车辆损失": "medical_or_repair_loss",
    "operating_loss": "operating_loss_or_wages",
    "lost_wages": "operating_loss_or_wages",
    "营运损失": "operating_loss_or_wages",
    "停运损失": "operating_loss_or_wages",
    "误工费": "operating_loss_or_wages",
    "停运天数": "operating_loss_or_wages",
    "伤残赔偿金": "disability_or_nursing_loss",
    "护理费": "disability_or_nursing_loss",
    "营养费": "disability_or_nursing_loss",
    "住院天数": "disability_or_nursing_loss",
    "精神损害抚慰金": "disability_or_nursing_loss",
    "车辆所有权": "vehicle_ownership_or_operation",
    "营运资质": "vehicle_ownership_or_operation",
    "网约车资格": "vehicle_ownership_or_operation",
    "已垫付费用": "advance_payment_made",
    "垫付医疗费": "advance_payment_made",
    "先行赔付": "advance_payment_made",
    # Settlement (shared across causes)
    "mediation_agreement": "settlement_agreement",
    "compromise_agreement": "settlement_agreement",
    "调解协议": "settlement_agreement",
    "和解协议": "settlement_agreement",
    "一次性解决": "settlement_agreement",
    "一次性赔偿协议": "settlement_agreement",
    "私了协议": "settlement_agreement",
    "结算协议": "settlement_agreement",
    # Suretyship / guarantee
    "surety_contract": "guarantee_contract",
    "担保合同": "guarantee_contract",
    "保证合同": "guarantee_contract",
    "担保条款": "guarantee_contract",
    "签字担保": "guarantee_contract",
    "保证人签字": "guarantee_contract",
    "guarantee_type": "guarantee_mode",
    "surety_mode": "guarantee_mode",
    "保证方式": "guarantee_mode",
    "担保方式": "guarantee_mode",
    "一般保证": "guarantee_mode",
    "连带责任保证": "guarantee_mode",
    "连带保证": "guarantee_mode",
    "surety_period": "guarantee_period",
    "保证期间": "guarantee_period",
    "担保期间": "guarantee_period",
    "担保期限": "guarantee_period",
    "保证期限": "guarantee_period",
    "保证范围": "guarantee_scope",
    "担保范围": "guarantee_scope",
    "principal_default": "principal_debt_default",
    "debtor_default": "principal_debt_default",
    "主债务违约": "principal_debt_default",
    "主债务逾期": "principal_debt_default",
    "未按期还款": "principal_debt_default",
    "保证期间内催收": "creditor_demand_within_period",
    "保证期间内起诉": "creditor_demand_within_period",
    "主张保证责任": "creditor_demand_within_period",
    "要求承担保证责任": "creditor_demand_within_period",
    "主合同变更": "debt_modification_consent",
    "债务转让同意": "debt_modification_consent",
    "延期还款同意": "debt_modification_consent",
    "公司担保决议": "corporate_guarantee_resolution",
    "股东会决议": "corporate_guarantee_resolution",
    "董事会决议": "corporate_guarantee_resolution",
    "对外担保审查": "corporate_guarantee_resolution",
    "subrogation": "subrogation_payment",
    "guarantor_payment": "subrogation_payment",
    "保证人代偿": "subrogation_payment",
    "代偿金额": "subrogation_payment",
    "担保追偿": "subrogation_payment",
    "代为清偿": "subrogation_payment",
    # General shared
    "statute_of_limitations": "limitation_interruption",
    "limitation_period": "limitation_interruption",
    "诉讼时效": "limitation_interruption",
    "时效中断": "limitation_interruption",
    "催收记录": "limitation_interruption",
    "催款通知": "limitation_interruption",
    "催告": "limitation_interruption",
    "transfer_receipt": "evidence_receipt_or_transfer",
    "payment_proof": "evidence_receipt_or_transfer",
    "bank_transfer": "evidence_receipt_or_transfer",
    "转账凭证": "evidence_receipt_or_transfer",
    "转账记录": "evidence_receipt_or_transfer",
    "微信转账": "evidence_receipt_or_transfer",
    "银行流水": "evidence_receipt_or_transfer",
    "收据": "evidence_receipt_or_transfer",
    "收条": "evidence_receipt_or_transfer",
    "送货单": "evidence_receipt_or_transfer",
    "维修发票": "evidence_receipt_or_transfer",
    "违约通知": "breach_or_default_notice",
    "解除合同通知": "breach_or_default_notice",
    "催告通知": "breach_or_default_notice",
    "违约金": "liquidated_damages_or_penalty",
    "违约金约定": "liquidated_damages_or_penalty",
    "逾期利息": "liquidated_damages_or_penalty",
    "律师费": "liquidated_damages_or_penalty",
    "其他": "other_material_fact",
    "其他关键事实": "other_material_fact",
}

# Ordered keyword fallback rules for free-form Chinese/English attribute names
_ATTR_KEYWORD_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("交强险", "强制保险"), "compulsory_insurance_coverage"),
    (("商业险", "商业三者", "第三者责任险"), "commercial_insurance_coverage"),
    (("免责条款", "免赔提示", "说明义务"), "insurer_exclusion_notice"),
    (("事故责任", "责任比例", "责任认定", "主责", "次责"), "accident_fault_ratio"),
    (("事故时间", "事故日期", "事故发生"), "accident_date"),
    (("营运损失", "停运损失", "误工费"), "operating_loss_or_wages"),
    (("医疗费", "维修费", "修车费", "评估费", "车损"), "medical_or_repair_loss"),
    (("伤残", "护理费", "营养费", "住院"), "disability_or_nursing_loss"),
    (("调解协议", "和解协议", "一次性解决", "私了"), "settlement_agreement"),
    (("保证方式", "担保方式", "一般保证", "连带保证", "连带责任保证"), "guarantee_mode"),
    (("保证期间", "担保期间", "保证期限", "担保期限"), "guarantee_period"),
    (("保证范围", "担保范围"), "guarantee_scope"),
    (("代偿", "追偿", "代为清偿"), "subrogation_payment"),
    (("股东会决议", "董事会决议", "公司担保"), "corporate_guarantee_resolution"),
    (("保证合同", "担保合同", "签字担保", "担保条款"), "guarantee_contract"),
    (("主债务", "到期未还", "主合同违约"), "principal_debt_default"),
    (("保证期间内", "主张保证", "要求担保人"), "creditor_demand_within_period"),
    (("书面劳动合同", "签劳动合同", "未签劳动合同"), "written_labor_contract"),
    (("劳动关系", "用工关系"), "labor_relationship"),
    (("拖欠工资", "欠薪", "未发工资", "工资差额"), "wage_arrears"),
    (("工资标准", "月薪", "底薪"), "wage_standard"),
    (("加班", "年假", "年休假"), "overtime_or_leave"),
    (("社保", "社会保险"), "social_insurance_status"),
    (("工伤", "停工留薪"), "work_injury_recognition"),
    (("经济补偿", "双倍工资", "二倍工资", "违法解除赔偿"), "economic_compensation_or_indemnity"),
    (("解除原因", "离职原因", "辞退"), "termination_reason"),
    (("劳动仲裁", "申请仲裁"), "arbitration_filing_date"),
    (("退还押金", "押金退还", "押金不退", "缔约过失"), "deposit_refund_condition"),
    (("押金", "保证金", "定金"), "deposit_amount"),
    (("欠租", "欠付租金", "拖欠租金"), "rent_arrears"),
    (("租期", "租赁期限", "租赁期间"), "lease_term"),
    (("退租", "提前解约", "不再租赁"), "lease_termination_notice"),
    (("腾退", "交还房屋", "交房", "搬离"), "premises_handover_status"),
    (("转租",), "sublease_or_consent"),
    (("装修", "房屋损坏", "物业费", "水电费"), "renovation_or_property_damage"),
    (("月租金", "租金标准"), "rent_amount_and_schedule"),
    (("质量异议", "质量问题", "质量瑕疵", "瑕疵"), "quality_defect_notice"),
    (("交货", "送货", "货物交付", "签收"), "delivery_completed"),
    (("检验期间", "验收期"), "inspection_period_agreed"),
    (("发票", "对账", "结算单"), "invoice_or_reconciliation"),
    (("砍头息", "预扣利息"), "pre_deducted_interest"),
    (("利率", "月息", "年息", "利息"), "interest_rate"),
    (("还款期限", "还款日期", "到期日"), "repayment_deadline"),
    (("已还", "偿还", "归还", "还款"), "repayment_made"),
    (("本金", "借款金额", "出借金额"), "principal_amount"),
    (("实际出借", "实际放款", "交付借款"), "fund_disbursement_verified"),
    (("夫妻共同", "配偶"), "joint_marital_debt"),
    (("时效", "催收", "催款"), "limitation_interruption"),
    (("违约金", "逾期利息", "律师费"), "liquidated_damages_or_penalty"),
    (("逾期", "欠款", "未付", "尚欠"), "payment_overdue"),
    (("付款", "支付金额", "已付"), "payment_amount"),
    (("转账", "收据", "收条", "流水", "凭证", "发票"), "evidence_receipt_or_transfer"),
    (("签订日期", "签约日期", "生效日期", "借款日期"), "contract_effective_date"),
    (("书面合同", "借条", "欠条", "合同", "协议"), "written_contract"),
)


def get_allowed_attributes(cause_key: Optional[str] = None) -> Tuple[str, ...]:
    """Return ordered closed attribute list for a given cause (plus general shared attrs)."""
    if cause_key and cause_key in CAUSE_ATTRIBUTE_VOCAB:
        seen: set[str] = set()
        merged: List[str] = []
        for attr in (*CAUSE_ATTRIBUTE_VOCAB[cause_key], *CAUSE_ATTRIBUTE_VOCAB["general"]):
            if attr not in seen:
                seen.add(attr)
                merged.append(attr)
        return tuple(merged)
    seen_all: set[str] = set()
    ordered: List[str] = []
    for attrs in CAUSE_ATTRIBUTE_VOCAB.values():
        for attr in attrs:
            if attr not in seen_all:
                seen_all.add(attr)
                ordered.append(attr)
    return tuple(ordered)


# ---------------------------------------------------------------------------
# Chinese Number Parsing & Value Normalization
# ---------------------------------------------------------------------------

_ZH_NUM_DIGITS: Dict[str, int] = {
    "零": 0, "〇": 0, "O": 0, "o": 0,
    "一": 1, "壹": 1,
    "二": 2, "贰": 2, "两": 2, "兩": 2,
    "三": 3, "叁": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陆": 6, "陸": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
}

_ZH_SMALL_UNITS: Dict[str, int] = {
    "十": 10, "拾": 10,
    "百": 100, "佰": 100,
    "千": 1000, "仟": 1000,
}

_ZH_BIG_UNITS: Dict[str, int] = {
    "万": 10_000, "萬": 10_000,
    "亿": 100_000_000, "億": 100_000_000,
}

_ZH_YEAR_TRANS = str.maketrans("零〇一二三四五六七八九Oo壹贰叁肆伍陆柒捌玖两", "00123456789001234567892")


def _format_decimal(val: Decimal) -> str:
    """Format Decimal cleanly without trailing zeros or scientific notation."""
    try:
        # Round tiny precision artifacts to 6 decimal places then strip trailing zeros
        q = val.quantize(Decimal("0.000001"))
    except InvalidOperation:
        q = val
    s = format(q.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        return "0"
    return s


def parse_chinese_number(text: str) -> Optional[Decimal]:
    """Parse Chinese numerals (e.g. '四千五百', '一万五千', '十五', '十二点五', '1.5万', '4,500.00')."""
    if not text:
        return None
    s = unicodedata.normalize("NFKC", str(text)).strip()
    s = s.replace(",", "").replace("，", "").replace(" ", "")
    if not s:
        return None

    # Pure Arabic with optional 万/亿/千/百 suffix (e.g. 0.45万, 1.5万, 4500)
    m_mix = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*([百千万萬亿億])?", s)
    if m_mix:
        num = Decimal(m_mix.group(1))
        unit = m_mix.group(2)
        if unit:
            mult = _ZH_SMALL_UNITS.get(unit) or _ZH_BIG_UNITS.get(unit) or 1
            num *= Decimal(mult)
        return num

    # Hybrid like "1万5千" or "2万3" -> handle Chinese numeral parser if all chars valid
    if "点" in s or "點" in s:
        parts = re.split(r"[点點]", s, maxsplit=1)
        int_part = parse_chinese_number(parts[0]) if parts[0] else Decimal(0)
        if int_part is None:
            return None
        frac_digits = []
        for ch in parts[1]:
            if ch.isdigit():
                frac_digits.append(ch)
            elif ch in _ZH_NUM_DIGITS:
                frac_digits.append(str(_ZH_NUM_DIGITS[ch]))
            else:
                return None
        if not frac_digits:
            return int_part
        return Decimal(f"{_format_decimal(int_part)}.{''.join(frac_digits)}")

    # Support Chinese numeral with optional Arabic digits mixed before units (e.g., "4千5百")
    valid_chars = set(_ZH_NUM_DIGITS) | set(_ZH_SMALL_UNITS) | set(_ZH_BIG_UNITS) | set("0123456789")
    if not all(ch in valid_chars for ch in s):
        return None

    # Handle Chinese colloquial tail unit omission like "四千五" -> 4500, "一万五" -> 15000
    total = Decimal(0)
    section = Decimal(0)
    number = Decimal(0)
    has_digit = False
    last_unit = 0

    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            number = Decimal(s[i:j])
            has_digit = True
            i = j
            continue
        if ch in _ZH_NUM_DIGITS:
            d = _ZH_NUM_DIGITS[ch]
            if d == 0:
                last_unit = 0
                has_digit = True
            else:
                number = Decimal(d)
                has_digit = True
            i += 1
            continue
        if ch in _ZH_SMALL_UNITS:
            unit = _ZH_SMALL_UNITS[ch]
            if not has_digit and unit == 10:
                number = Decimal(1)
            section += number * Decimal(unit)
            number = Decimal(0)
            has_digit = False
            last_unit = unit
            i += 1
            continue
        if ch in _ZH_BIG_UNITS:
            unit = _ZH_BIG_UNITS[ch]
            section = (section + number) * Decimal(unit)
            total += section
            section = Decimal(0)
            number = Decimal(0)
            has_digit = False
            last_unit = unit
            i += 1
            continue
        return None

    # Tail shorthand: e.g. "一万五" -> 15000, "四千五" -> 4500 (when last char is 1..9 right after a unit >= 100 and no preceding 零)
    if number > 0 and last_unit >= 100 and len(s) >= 2 and s[-2] in (set(_ZH_SMALL_UNITS) | set(_ZH_BIG_UNITS)):
        section += number * Decimal(last_unit // 10)
    else:
        section += number

    return total + section


def _parse_int_small(token: str) -> Optional[int]:
    val = parse_chinese_number(token)
    if val is None:
        return None
    try:
        iv = int(val)
        return iv if Decimal(iv) == val else None
    except (ValueError, OverflowError):
        return None


# Precompiled patterns for normalize_fact_value
_CANON_DATE_RE = re.compile(r"^DATE:(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?$", re.IGNORECASE)
_CANON_RMB_RE = re.compile(r"^RMB:([+-]?\d+(?:\.\d+)?)$", re.IGNORECASE)
_CANON_PCT_RE = re.compile(r"^PCT:([+-]?\d+(?:\.\d+)?)$", re.IGNORECASE)
_CANON_DUR_RE = re.compile(r"^(DAYS|MONTHS|YEARS):([+-]?\d+(?:\.\d+)?)$", re.IGNORECASE)
_CANON_BOOL_RE = re.compile(r"^BOOL:(true|false)$", re.IGNORECASE)
_CANON_FAULT_RE = re.compile(r"^FAULT:(full|major|equal|minor|none)$", re.IGNORECASE)
_CANON_MODE_RE = re.compile(r"^MODE:(general_guarantee|joint_guarantee)$", re.IGNORECASE)

_ZH_DATE_FULL_RE = re.compile(
    r"([12][09]\d{2}|[二〇零一三四五六七八九Oo]{4})\s*年\s*"
    r"([一二三四五六七八九十0-9]{1,3})\s*月\s*"
    r"([一二三四五六七八九十0-9]{1,3})\s*[日号]"
)
_ZH_DATE_YM_RE = re.compile(
    r"([12][09]\d{2}|[二〇零一三四五六七八九Oo]{4})\s*年\s*"
    r"([一二三四五六七八九十0-9]{1,3})\s*月(?:初|中旬|下旬|底|左右|前后|份)?"
)
_ZH_DATE_Y_RE = re.compile(r"^([12][09]\d{2}|[二〇零一三四五六七八九Oo]{4})\s*年(?:初|中|底|度)?$")
_ISO_DATE_FULL_RE = re.compile(r"^(19\d{2}|20\d{2})[-./](\d{1,2})[-./](\d{1,2})(?:[T\s].*)?$")
_ISO_DATE_YM_RE = re.compile(r"^(19\d{2}|20\d{2})[-./](\d{1,2})$")

# Monthly folk interest rate: e.g. 月息1分, 月息一分五, 月息5厘, 月利率1%
_MONTHLY_FEN_RE = re.compile(
    r"(?:月息|月利率)\s*([0-9一二三四五六七八九十百两零〇点.]+)\s*(分|厘|%)"
)
_ANNUAL_PCT_RE = re.compile(
    r"(?:年利率|年息|利率|占比|比例|折扣|违约金比例)?\s*([0-9一二三四五六七八九十百两零〇点.]+)\s*%"
)
_ZH_PCT_RE = re.compile(
    r"(?:年利率|年息|利率|占比|比例)?\s*百分之\s*([0-9一二三四五六七八九十百两零〇点.]+)"
)

# Currency patterns: match explicit RMB / 元 / 圆 / 块 / 万(元)
_RMB_EXPLICIT_RE = re.compile(
    r"^(?:约|大约|共计|合计|总计|约计|人民币|rmb|cny|¥|￥|\s)*"
    r"([0-9,，.]+(?:\s*[百千万萬亿億])?|[零〇一二三四五六七八九十百千万亿两壹贰叁肆伍陆柒捌玖拾佰仟萬億点]+)"
    r"\s*(?:(?:元|圆|块钱|块)(?:人民币|整|正)?|(?<=[万萬亿億])(?:人民币|整|正)?)$",
    re.IGNORECASE,
)
_RMB_PREFIX_NUM_RE = re.compile(
    r"^(?:人民币|rmb|cny|¥|￥)\s*([0-9,，.]+(?:\s*[百千万萬亿億])?|[零〇一二三四五六七八九十百千万亿两壹贰叁肆伍陆柒捌玖拾佰仟萬億点]+)\s*(?:元|圆|整|正)?$",
    re.IGNORECASE,
)

# Durations
_DUR_DAYS_RE = re.compile(r"^(?:约|共计|合计)?\s*([0-9.]+|[零〇一二三四五六七八九十百千两]+)\s*(?:天|日|days?)$", re.IGNORECASE)
_DUR_MONTHS_RE = re.compile(r"^(?:约|共计|合计)?\s*([0-9.]+|[零〇一二三四五六七八九十百千两]+)\s*(?:个月|月|months?)$", re.IGNORECASE)
_DUR_YEARS_RE = re.compile(r"^(?:约|共计|合计)?\s*([0-9.]+|[零〇一二三四五六七八九十百千两]+)\s*(?:周年|年|years?)$", re.IGNORECASE)

_FAULT_MAP: Dict[str, str] = {
    "全责": "FAULT:full",
    "全部责任": "FAULT:full",
    "负全部责任": "FAULT:full",
    "full": "FAULT:full",
    "full_fault": "FAULT:full",
    "主责": "FAULT:major",
    "主要责任": "FAULT:major",
    "负主要责任": "FAULT:major",
    "major": "FAULT:major",
    "major_fault": "FAULT:major",
    "同责": "FAULT:equal",
    "同等责任": "FAULT:equal",
    "负同等责任": "FAULT:equal",
    "equal": "FAULT:equal",
    "equal_fault": "FAULT:equal",
    "次责": "FAULT:minor",
    "次要责任": "FAULT:minor",
    "负次要责任": "FAULT:minor",
    "minor": "FAULT:minor",
    "minor_fault": "FAULT:minor",
    "无责": "FAULT:none",
    "无责任": "FAULT:none",
    "不负责任": "FAULT:none",
    "没有责任": "FAULT:none",
    "no_fault": "FAULT:none",
}

_MODE_MAP: Dict[str, str] = {
    "一般保证": "MODE:general_guarantee",
    "一般担保": "MODE:general_guarantee",
    "general_guarantee": "MODE:general_guarantee",
    "连带责任保证": "MODE:joint_guarantee",
    "连带保证": "MODE:joint_guarantee",
    "连带担保": "MODE:joint_guarantee",
    "连带责任担保": "MODE:joint_guarantee",
    "joint_guarantee": "MODE:joint_guarantee",
    "joint_and_several": "MODE:joint_guarantee",
}

_BOOL_TRUE_SET = frozenset({
    "true", "yes", "y", "是", "有", "存在", "已支付", "已付款", "已签订", "已签署",
    "已交付", "已送货", "已履行", "已偿还", "已归还", "已通知", "已告知", "已提示",
    "已投保", "已缴纳", "已达成", "已确认", "确认", "认可", "属实", "成立", "同意",
})
_BOOL_FALSE_SET = frozenset({
    "false", "no", "n", "否", "无", "没有", "不存在", "未支付", "未付款", "未签订",
    "未签署", "未交付", "未送货", "未履行", "未偿还", "未归还", "未通知", "未告知",
    "未提示", "未投保", "未缴纳", "未达成", "否认", "不认可", "不属实", "不成立",
    "不同意", "拒绝",
})

_PUNCT_STRIP_RE = re.compile(r"[\s,，。、；;：:！!？?\"'“”‘’（）()【】\[\]《》<>·—\-_]+")


def normalize_fact_value(raw_value: Any) -> str:
    """Deterministically normalize a proposition value into canonical form."""
    if raw_value is None:
        return "UNKNOWN"
    if isinstance(raw_value, bool):
        return "BOOL:true" if raw_value else "BOOL:false"
    if isinstance(raw_value, (int, float, Decimal)):
        return _format_decimal(Decimal(str(raw_value)))

    s = unicodedata.normalize("NFKC", str(raw_value)).strip()
    if not s:
        return "UNKNOWN"

    # 1. Already canonical typed formats
    m = _CANON_DATE_RE.match(s)
    if m:
        y = int(m.group(1))
        mo = int(m.group(2)) if m.group(2) else None
        d = int(m.group(3)) if m.group(3) else None
        if mo is not None and d is not None and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"DATE:{y:04d}-{mo:02d}-{d:02d}"
        if mo is not None and 1 <= mo <= 12:
            return f"DATE:{y:04d}-{mo:02d}"
        return f"DATE:{y:04d}"

    m = _CANON_RMB_RE.match(s)
    if m:
        return f"RMB:{_format_decimal(Decimal(m.group(1)))}"

    m = _CANON_PCT_RE.match(s)
    if m:
        return f"PCT:{_format_decimal(Decimal(m.group(1)))}"

    m = _CANON_DUR_RE.match(s)
    if m:
        return f"{m.group(1).upper()}:{_format_decimal(Decimal(m.group(2)))}"

    m = _CANON_BOOL_RE.match(s)
    if m:
        return f"BOOL:{m.group(1).lower()}"

    m = _CANON_FAULT_RE.match(s)
    if m:
        return f"FAULT:{m.group(1).lower()}"

    m = _CANON_MODE_RE.match(s)
    if m:
        return f"MODE:{m.group(1).lower()}"

    compact = re.sub(r"\s+", "", s)
    compact_lower = compact.lower()

    # 2. Fault ratios & Guarantee modes
    if compact_lower in _FAULT_MAP:
        return _FAULT_MAP[compact_lower]
    if compact_lower in _MODE_MAP:
        return _MODE_MAP[compact_lower]

    # 3. Booleans (exact token match)
    if compact_lower in _BOOL_TRUE_SET:
        return "BOOL:true"
    if compact_lower in _BOOL_FALSE_SET:
        return "BOOL:false"

    # 4. Dates (check ISO & Chinese calendar dates BEFORE durations!)
    m_iso_full = _ISO_DATE_FULL_RE.match(s)
    if m_iso_full:
        y, mo, d = int(m_iso_full.group(1)), int(m_iso_full.group(2)), int(m_iso_full.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"DATE:{y:04d}-{mo:02d}-{d:02d}"

    m_iso_ym = _ISO_DATE_YM_RE.match(s)
    if m_iso_ym:
        y, mo = int(m_iso_ym.group(1)), int(m_iso_ym.group(2))
        if 1 <= mo <= 12:
            return f"DATE:{y:04d}-{mo:02d}"

    m_zh_full = _ZH_DATE_FULL_RE.search(s)
    if m_zh_full and len(compact) <= 24:
        y_str = m_zh_full.group(1).translate(_ZH_YEAR_TRANS)
        mo = _parse_int_small(m_zh_full.group(2))
        d = _parse_int_small(m_zh_full.group(3))
        if y_str.isdigit() and mo is not None and d is not None and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"DATE:{int(y_str):04d}-{mo:02d}-{d:02d}"

    m_zh_ym = _ZH_DATE_YM_RE.search(s)
    if m_zh_ym and len(compact) <= 18:
        y_str = m_zh_ym.group(1).translate(_ZH_YEAR_TRANS)
        mo = _parse_int_small(m_zh_ym.group(2))
        if y_str.isdigit() and mo is not None and 1 <= mo <= 12:
            return f"DATE:{int(y_str):04d}-{mo:02d}"

    m_zh_y = _ZH_DATE_Y_RE.match(compact)
    if m_zh_y:
        y_str = m_zh_y.group(1).translate(_ZH_YEAR_TRANS)
        if y_str.isdigit():
            return f"DATE:{int(y_str):04d}"

    # 5. Percentages & Interest Rates
    m_mfen = _MONTHLY_FEN_RE.fullmatch(compact)
    if m_mfen:
        base = parse_chinese_number(m_mfen.group(1))
        unit = m_mfen.group(2)
        if base is not None:
            if unit == "分":
                # 月息1分 = 1%/month = 12%/year
                annual = base * Decimal("12")
            elif unit == "厘":
                # 月息1厘 = 0.1%/month = 1.2%/year
                annual = base * Decimal("1.2")
            else:
                # 月利率1% = 12%/year
                annual = base * Decimal("12")
            return f"PCT:{_format_decimal(annual)}"

    m_pct = _ANNUAL_PCT_RE.fullmatch(compact)
    if m_pct:
        val = parse_chinese_number(m_pct.group(1))
        if val is not None:
            return f"PCT:{_format_decimal(val)}"

    m_zh_pct = _ZH_PCT_RE.fullmatch(compact)
    if m_zh_pct:
        val = parse_chinese_number(m_zh_pct.group(1))
        if val is not None:
            return f"PCT:{_format_decimal(val)}"

    # 6. Currency / RMB Amounts
    # Check explicit currency prefix or suffix
    m_rmb = _RMB_PREFIX_NUM_RE.match(s) or _RMB_EXPLICIT_RE.match(s)
    if m_rmb:
        num_str = m_rmb.group(1)
        # Ensure pure Arabic without unit/currency isn't misclassified here
        has_currency_cue = bool(
            re.search(r"(?:人民币|rmb|cny|¥|￥|元|圆|块|万|萬|亿|億)", s, re.IGNORECASE)
        )
        if has_currency_cue:
            val = parse_chinese_number(num_str)
            if val is not None:
                return f"RMB:{_format_decimal(val)}"

    # 7. Durations
    if compact in ("半年", "半年度"):
        return "MONTHS:6"
    m_days = _DUR_DAYS_RE.match(compact)
    if m_days:
        val = parse_chinese_number(m_days.group(1))
        if val is not None:
            return f"DAYS:{_format_decimal(val)}"
    m_months = _DUR_MONTHS_RE.match(compact)
    if m_months:
        val = parse_chinese_number(m_months.group(1))
        if val is not None:
            return f"MONTHS:{_format_decimal(val)}"
    m_years = _DUR_YEARS_RE.match(compact)
    if m_years:
        val = parse_chinese_number(m_years.group(1))
        if val is not None and val < Decimal("1900"):
            return f"YEARS:{_format_decimal(val)}"

    # 8. General string normalization: NFKC, lowercase ASCII, strip punct/whitespace/fillers
    cleaned = unicodedata.normalize("NFKC", s).lower()
    cleaned = _PUNCT_STRIP_RE.sub("", cleaned)
    # Collapse common leading/trailing Chinese filler words
    cleaned = re.sub(r"^(?:约|大约|共计|合计|总计|人民币)", "", cleaned)
    cleaned = re.sub(r"(?:左右|上下|整|正)$", "", cleaned)
    return cleaned if cleaned else "UNKNOWN"


# ---------------------------------------------------------------------------
# Field Normalizers & CanonicalFact Dataclass
# ---------------------------------------------------------------------------

def normalize_party_role(raw_role: Any) -> str:
    """Normalize party role string into closed VALID_PARTY_ROLES enum."""
    if raw_role is None:
        return "other"
    s = unicodedata.normalize("NFKC", str(raw_role)).strip().lower()
    if not s:
        return "other"
    if s in _VALID_PARTY_ROLE_SET:
        return s
    compact = re.sub(r"[\s\-/（）()【】\[\]：:，,。]+", "", s)
    snake = re.sub(r"[\s\-]+", "_", s)
    if snake in _VALID_PARTY_ROLE_SET:
        return snake
    if snake in PARTY_ROLE_ALIAS_MAP:
        return PARTY_ROLE_ALIAS_MAP[snake]
    if compact in PARTY_ROLE_ALIAS_MAP:
        return PARTY_ROLE_ALIAS_MAP[compact]
    for substr, canonical in _PARTY_ROLE_SUBSTRING_RULES:
        if substr in compact:
            return canonical
    return "other"


def normalize_polarity(raw_polarity: Any) -> str:
    """Normalize polarity string into closed VALID_POLARITIES enum."""
    if raw_polarity is None:
        return "unknown"
    if isinstance(raw_polarity, bool):
        return "affirmed" if raw_polarity else "denied"
    s = unicodedata.normalize("NFKC", str(raw_polarity)).strip().lower()
    if not s:
        return "unknown"
    if s in _VALID_POLARITY_SET:
        return s
    compact = re.sub(r"[\s\-_]+", "", s)
    if s in POLARITY_ALIAS_MAP:
        return POLARITY_ALIAS_MAP[s]
    if compact in POLARITY_ALIAS_MAP:
        return POLARITY_ALIAS_MAP[compact]
    if any(k in compact for k in ("争议", "分歧", "存疑", "disput", "contest")):
        return "disputed"
    if any(k in compact for k in ("否认", "否定", "不认可", "不存在", "未", "den", "fals", "negat")):
        return "denied"
    if any(k in compact for k in ("确认", "认可", "肯定", "属实", "成立", "affirm", "confirm", "true")):
        return "affirmed"
    return "unknown"


def normalize_fact_attribute(raw_attr: Any, cause_key: Optional[str] = None) -> str:
    """Normalize raw attribute name into closed CAUSE_ATTRIBUTE_VOCAB."""
    if raw_attr is None:
        return "other_material_fact"
    s = unicodedata.normalize("NFKC", str(raw_attr)).strip().lower()
    if not s:
        return "other_material_fact"

    allowed = set(get_allowed_attributes(cause_key))
    snake = re.sub(r"[\s\-/]+", "_", s).strip("_")
    compact = re.sub(r"[\s\-_/（）()【】\[\]：:，,。]+", "", s)

    # 1. Direct match in cause-allowed vocab or global canonical vocab
    if snake in allowed:
        return snake
    if snake in ALL_CANONICAL_ATTRIBUTES:
        return snake

    # 2. Exact alias map lookup
    for candidate in (snake, compact, s):
        if candidate in ATTRIBUTE_ALIAS_MAP:
            mapped = ATTRIBUTE_ALIAS_MAP[candidate]
            if mapped in allowed or cause_key is None or mapped in ALL_CANONICAL_ATTRIBUTES:
                return mapped

    # 3. Ordered keyword fallback — prefer attributes in the cause-specific allowed set first
    first_global_match: Optional[str] = None
    for keywords, target_attr in _ATTR_KEYWORD_RULES:
        if any(kw in compact or kw in snake for kw in keywords):
            if target_attr in allowed:
                return target_attr
            if first_global_match is None:
                first_global_match = target_attr

    if first_global_match is not None:
        return first_global_match
    return "other_material_fact"


def normalize_verdict_outcome(raw_outcome: Any) -> str:
    """Normalize verdict outcome into {'supported', 'partially_supported', 'dismissed'}."""
    if raw_outcome is None:
        return "dismissed"
    s = unicodedata.normalize("NFKC", str(raw_outcome)).strip().lower()
    snake = re.sub(r"[\s\-]+", "_", s)
    if snake in _VALID_VERDICT_OUTCOME_SET:
        return snake
    if snake in VERDICT_OUTCOME_ALIAS_MAP:
        return VERDICT_OUTCOME_ALIAS_MAP[snake]
    compact = re.sub(r"[\s\-_，,。]+", "", s)
    if compact in VERDICT_OUTCOME_ALIAS_MAP:
        return VERDICT_OUTCOME_ALIAS_MAP[compact]
    if "部分" in compact or "partial" in compact:
        return "partially_supported"
    if "驳回" in compact or "不支持" in compact or "不予支持" in compact or "dismiss" in compact:
        return "dismissed"
    if "支持" in compact or "support" in compact:
        return "supported"
    return "dismissed"


@dataclass(frozen=True)
class CanonicalFact:
    """Canonical 4-tuple fact proposition for $I_{\\text{judge}}$."""

    party_role: str
    fact_attribute: str
    normalized_value: str
    polarity: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "party_role": self.party_role,
            "fact_attribute": self.fact_attribute,
            "normalized_value": self.normalized_value,
            "polarity": self.polarity,
        }

    def key(self) -> Tuple[str, str, str, str]:
        return (
            self.party_role,
            self.fact_attribute,
            self.normalized_value,
            self.polarity,
        )

    @classmethod
    def from_raw(
        cls,
        raw: Mapping[str, Any],
        cause_key: Optional[str] = None,
    ) -> "CanonicalFact":
        d = normalize_proposition(raw, cause_key=cause_key)
        return cls(
            party_role=d["party_role"],
            fact_attribute=d["fact_attribute"],
            normalized_value=d["normalized_value"],
            polarity=d["polarity"],
        )


def _unwrap_proposition_dict(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap R002 hidden_fact wrapper dicts that store the 4-tuple under 'proposition'."""
    if (
        isinstance(raw.get("proposition"), Mapping)
        and "fact_attribute" not in raw
        and "attribute" not in raw
    ):
        return raw["proposition"]
    return raw


def normalize_proposition(
    raw: Mapping[str, Any],
    cause_key: Optional[str] = None,
) -> Dict[str, str]:
    """Return a strict canonical 4-tuple dict (NEVER includes verbatim_quote or metadata)."""
    src = _unwrap_proposition_dict(raw)
    raw_role = src.get("party_role", src.get("party", src.get("subject", src.get("role"))))
    raw_attr = src.get("fact_attribute", src.get("attribute", src.get("attr")))
    raw_val = src.get("normalized_value", src.get("value", src.get("fact_value")))
    raw_pol = src.get("polarity", src.get("stance", "affirmed"))

    return {
        "party_role": normalize_party_role(raw_role),
        "fact_attribute": normalize_fact_attribute(raw_attr, cause_key=cause_key),
        "normalized_value": normalize_fact_value(raw_val),
        "polarity": normalize_polarity(raw_pol),
    }


def split_proposition_and_quote(
    raw: Mapping[str, Any],
    cause_key: Optional[str] = None,
) -> Tuple[Dict[str, str], Optional[str]]:
    """Split a raw extractor output item into (strict 4-tuple, audit-only verbatim_quote)."""
    prop = normalize_proposition(raw, cause_key=cause_key)
    quote_raw = raw.get("verbatim_quote", raw.get("quote"))
    quote = str(quote_raw).strip() if quote_raw is not None and str(quote_raw).strip() else None
    return prop, quote


def proposition_key(
    prop: Mapping[str, Any],
    cause_key: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    """Return canonical 4-tuple key (idempotent on already-normalized dicts)."""
    norm = normalize_proposition(prop, cause_key=cause_key)
    return (
        norm["party_role"],
        norm["fact_attribute"],
        norm["normalized_value"],
        norm["polarity"],
    )


# ---------------------------------------------------------------------------
# Value Equivalence & Stage-2 Deterministic Deduplicator
# ---------------------------------------------------------------------------

_TYPED_VALUE_PREFIXES = ("DATE:", "RMB:", "PCT:", "DAYS:", "MONTHS:", "YEARS:", "BOOL:", "FAULT:", "MODE:")

_OPPOSITE_PARTY_ROLE_PAIRS = frozenset({
    frozenset(("plaintiff", "defendant")),
    frozenset(("lessor", "lessee")),
    frozenset(("lender", "borrower")),
    frozenset(("buyer", "seller")),
    frozenset(("employer", "employee")),
    frozenset(("driver", "victim")),
})

_DOMAIN_TRANSACTION_ROLES = frozenset({
    "lessor", "lessee", "lender", "borrower", "buyer", "seller",
    "employer", "employee", "driver", "victim",
})

_AUTHORITY_DETERMINATION_ATTRS = frozenset({
    "accident_fault_ratio",
    "accident_date",
    "work_injury_recognition",
    "arbitration_filing_date",
})

_BILATERAL_EVENT_ATTRS = frozenset({
    "written_contract",
    "written_labor_contract",
    "contract_effective_date",
    "lease_term",
    "settlement_agreement",
    "interest_rate",
    "repayment_deadline",
    "inspection_period_agreed",
    "guarantee_contract",
    "guarantee_mode",
    "guarantee_period",
    "labor_relationship",
    "accident_date",
})

_PROCEDURAL_PREFERRED_ROLES = frozenset({
    "plaintiff", "defendant", "mutual", "insurer", "guarantor", "third_party", "authority",
})


def _roles_compatible_for_dedup(r1: str, r2: str, fact_attribute: str) -> bool:
    """Return True iff two party roles can refer to the same factual assertion
    on ``fact_attribute`` without ever merging adversarial opposite parties.
    """
    if r1 == r2:
        return True
    pair = frozenset((r1, r2))
    if pair in _OPPOSITE_PARTY_ROLE_PAIRS:
        return False
    # Official determinations (e.g. traffic police fault attribution) may be tagged
    # as 'authority' in F0 and as the attributed party ('defendant'/'driver') in Extract.
    if "authority" in pair and fact_attribute in _AUTHORITY_DETERMINATION_ATTRS:
        return True
    # Bilateral contracts / settlements / shared dates may be tagged 'mutual' vs a single party.
    if "mutual" in pair and fact_attribute in _BILATERAL_EVENT_ATTRS:
        return True
    # Procedural role (plaintiff/defendant) vs domain transaction role (lessee/lender/etc.)
    if (r1 in ("plaintiff", "defendant") and r2 in _DOMAIN_TRANSACTION_ROLES) or (
        r2 in ("plaintiff", "defendant") and r1 in _DOMAIN_TRANSACTION_ROLES
    ):
        return True
    return False


def _is_typed_value(val: str) -> bool:
    return any(val.startswith(p) for p in _TYPED_VALUE_PREFIXES)


def _split_typed(val: str) -> Tuple[Optional[str], str]:
    for p in _TYPED_VALUE_PREFIXES:
        if val.startswith(p):
            return p[:-1], val[len(p):]
    return None, val


def _values_equivalent(
    v1: str,
    v2: str,
    *,
    fact_attribute: Optional[str] = None,
) -> bool:
    """Return True iff two normalized values are clean numeric/date/BOOL/substring equivalents."""
    if v1 == v2:
        return True
    if not v1 or not v2 or v1 == "UNKNOWN" or v2 == "UNKNOWN":
        return False

    t1, b1 = _split_typed(v1)
    t2, b2 = _split_typed(v2)

    # Both typed
    if t1 is not None and t2 is not None:
        if t1 == t2:
            if t1 in ("RMB", "PCT", "DAYS", "MONTHS", "YEARS"):
                try:
                    return Decimal(b1) == Decimal(b2)
                except InvalidOperation:
                    return b1 == b2
            if t1 == "DATE":
                # Allow month-precision containment: DATE:2021-02 <-> DATE:2021-02-19
                parts1 = b1.split("-")
                parts2 = b2.split("-")
                if len(parts1) >= 2 and len(parts2) >= 2:
                    return parts1[0] == parts2[0] and parts1[1] == parts2[1] and (
                        len(parts1) == 2 or len(parts2) == 2 or parts1[2] == parts2[2]
                    )
                return b1 == b2
            return b1 == b2
        # Cross-unit exact duration equivalence: YEARS:1 <-> MONTHS:12
        if {t1, t2} == {"YEARS", "MONTHS"}:
            try:
                y = Decimal(b1 if t1 == "YEARS" else b2)
                m = Decimal(b1 if t1 == "MONTHS" else b2)
                return y * Decimal(12) == m
            except InvalidOperation:
                return False
        return False

    # Collapse redundant free-text prose gloss when a canonical BOOL already exists
    # on the same (party_role, fact_attribute, polarity), except for generic other_material_fact.
    if fact_attribute != "other_material_fact":
        if (t1 == "BOOL" and t2 is None) or (t2 == "BOOL" and t1 is None):
            return True

    # One typed numeric and one untyped string containing the exact same number
    if t1 in ("RMB", "PCT", "DAYS", "MONTHS", "YEARS") and t2 is None:
        return bool(b1) and b1 in b2 and len(b1) >= 2
    if t2 in ("RMB", "PCT", "DAYS", "MONTHS", "YEARS") and t1 is None:
        return bool(b2) and b2 in b1 and len(b2) >= 2

    # Both general untyped strings: clean substring containment (min length 2)
    if t1 is None and t2 is None:
        shorter, longer = (v1, v2) if len(v1) <= len(v2) else (v2, v1)
        if len(shorter) >= 2 and shorter in longer:
            return True
    return False


def _specificity_sort_key(prop: Dict[str, str]) -> Tuple[int, int, int, Tuple[str, str, str, str]]:
    """Order-invariant preference key favoring typed values and procedural roles during internal dedup."""
    val = prop["normalized_value"]
    typed_rank = 0 if _is_typed_value(val) else 1
    role_rank = 0 if prop["party_role"] in _PROCEDURAL_PREFERRED_ROLES else 1
    # Prefer more specific date (YYYY-MM-DD > YYYY-MM > YYYY) and longer informative strings
    length_rank = -len(val)
    return (typed_rank, role_rank, length_rank, proposition_key(prop))


def dedup_propositions(
    f_raw: Sequence[Mapping[str, Any]],
    f0: Sequence[Mapping[str, Any]],
    cause_key: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Stage-2 deterministic deduplicator: $\\mathrm{Dedup}(F_{\\text{raw}}, F_0(c_0))$.

    - Normalizes both ``f_raw`` and ``f0`` into strict 4-tuples;
    - Removes exact and normalized-equivalent duplicates internally (order-invariantly)
      and against ``f0`` (including BOOL-vs-prose collapse and compatible non-adversarial
      role aliases such as authority vs party on fault determinations);
    - Sorts ``f_new`` canonically by ``proposition_key``.
    """
    norm_f0 = [normalize_proposition(p, cause_key=cause_key) for p in (f0 or [])]
    f0_exact_keys = {proposition_key(p) for p in norm_f0}
    f0_by_attr_pol: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for p in norm_f0:
        f0_by_attr_pol.setdefault((p["fact_attribute"], p["polarity"]), []).append(
            (p["party_role"], p["normalized_value"])
        )

    norm_raw = [normalize_proposition(p, cause_key=cause_key) for p in (f_raw or [])]
    raw_count = len(norm_raw)

    # Sort deterministically before dedup so internal equivalence collapsing is 100% order-invariant!
    sorted_raw = sorted(norm_raw, key=_specificity_sort_key)

    kept: List[Dict[str, str]] = []
    kept_exact_keys: set[Tuple[str, str, str, str]] = set()
    kept_by_attr_pol: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}

    f0_exact_dups = 0
    f0_equiv_dups = 0
    internal_exact_dups = 0
    internal_equiv_dups = 0

    for prop in sorted_raw:
        pkey = proposition_key(prop)
        role = prop["party_role"]
        attr = prop["fact_attribute"]
        val = prop["normalized_value"]
        pol = prop["polarity"]
        bucket_key = (attr, pol)

        # 1. Check against F0
        if pkey in f0_exact_keys:
            f0_exact_dups += 1
            continue
        if any(
            _roles_compatible_for_dedup(role, r0, attr)
            and _values_equivalent(val, v0, fact_attribute=attr)
            for r0, v0 in f0_by_attr_pol.get(bucket_key, ())
        ):
            f0_equiv_dups += 1
            continue

        # 2. Check against already-kept items in F_raw
        if pkey in kept_exact_keys:
            internal_exact_dups += 1
            continue
        if any(
            _roles_compatible_for_dedup(role, rk, attr)
            and _values_equivalent(val, vk, fact_attribute=attr)
            for rk, vk in kept_by_attr_pol.get(bucket_key, ())
        ):
            internal_equiv_dups += 1
            continue

        kept.append(prop)
        kept_exact_keys.add(pkey)
        kept_by_attr_pol.setdefault(bucket_key, []).append((role, val))

    # Final canonical sort by proposition_key
    kept.sort(key=proposition_key)

    stats: Dict[str, int] = {
        "raw_count": raw_count,
        "internal_dups_removed": internal_exact_dups + internal_equiv_dups,
        "f0_dups_removed": f0_exact_dups + f0_equiv_dups,
        "kept_count": len(kept),
        "internal_exact_dups_removed": internal_exact_dups,
        "internal_equiv_dups_removed": internal_equiv_dups,
        "f0_exact_dups_removed": f0_exact_dups,
        "f0_equiv_dups_removed": f0_equiv_dups,
    }
    return kept, stats


# ---------------------------------------------------------------------------
# Information-Wall Tag Stripper
# ---------------------------------------------------------------------------

_STRIP_TAG_BLOCKS_RE = re.compile(
    r"<(?P<tag>think|retrieve|evidence|conclude)\b[^>]*>.*?</(?P=tag)\s*>|"
    r"<(?:think|retrieve|evidence|conclude)\b[^>]*/\s*>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_STRIP_TAG_RE = re.compile(
    r"<(?:think|retrieve|evidence)\b[^>]*>.*?(?=<(?:ask|litigant)\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_ASK_BLOCK_RE = re.compile(r"<ask\b[^>]*>(.*?)</ask\s*>", re.IGNORECASE | re.DOTALL)
_LITIGANT_BLOCK_RE = re.compile(r"<litigant\b[^>]*>(.*?)</litigant\s*>", re.IGNORECASE | re.DOTALL)
_WRAPPER_TAG_RE = re.compile(r"</?(?:ask|litigant)\b[^>]*>", re.IGNORECASE)

_JUDGE_TURN_ROLES = frozenset({"judge_ask", "judge", "assistant", "ask", "question", "interrogator"})
_LITIGANT_TURN_ROLES = frozenset({"litigant", "user", "party", "plaintiff", "defendant", "witness", "simulator"})
_DROP_TURN_ROLES = frozenset({"retrieve", "evidence", "think", "tool", "system", "retrieval", "statute"})


def _strip_tags_from_text(text: str, role: str) -> str:
    s = str(text or "")
    # Remove complete and unclosed non-factual blocks FIRST
    s = _STRIP_TAG_BLOCKS_RE.sub("", s)
    s = _UNCLOSED_STRIP_TAG_RE.sub("", s)

    if role == "judge_ask":
        ask_matches = _ASK_BLOCK_RE.findall(s)
        if ask_matches:
            s = "\n".join(m.strip() for m in ask_matches if m.strip())
    elif role == "litigant":
        lit_matches = _LITIGANT_BLOCK_RE.findall(s)
        if lit_matches:
            s = "\n".join(m.strip() for m in lit_matches if m.strip())

    s = _WRAPPER_TAG_RE.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def strip_non_factual_tags(
    dialogue_turns: Sequence[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    """Information-wall sanitizer: strips <think>/<retrieve>/<evidence>/<conclude>
    and drops all non-factual metadata fields.

    Returns ONLY clean ``[{"role": "judge_ask" | "litigant", "text": "..."}]`` turns.
    """
    cleaned_turns: List[Dict[str, str]] = []
    for turn in dialogue_turns or []:
        if not isinstance(turn, Mapping):
            continue
        raw_role = str(turn.get("role", "")).strip().lower()
        if raw_role in _DROP_TURN_ROLES:
            continue
        if raw_role in _JUDGE_TURN_ROLES:
            norm_role = "judge_ask"
        elif raw_role in _LITIGANT_TURN_ROLES:
            norm_role = "litigant"
        else:
            continue

        raw_text = turn.get("text")
        if raw_text is None:
            raw_text = turn.get("content", turn.get("utterance", turn.get("message", "")))
        cleaned_text = _strip_tags_from_text(str(raw_text or ""), norm_role)
        if not cleaned_text:
            continue
        cleaned_turns.append({"role": norm_role, "text": cleaned_text})
    return cleaned_turns


# ---------------------------------------------------------------------------
# Verbatim Quote Grounding Helper
# ---------------------------------------------------------------------------

_PUNCT_NORM_MAP = str.maketrans({
    "，": ",", "。": ".", "；": ";", "：": ":", "！": "!", "？": "?",
    "（": "(", "）": ")", "【": "[", "】": "]", "“": "\"", "”": "\"",
    "‘": "'", "’": "'", "、": ",", "—": "-", "－": "-",
})


def _compact_ws(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))


def _loose_compact(text: str) -> str:
    return _compact_ws(text).translate(_PUNCT_NORM_MAP)


def quote_in_text(quote: Optional[str], source_text: str) -> Tuple[bool, str]:
    """Deterministically verify whether a verbatim quote is grounded in ``source_text``."""
    if not quote or len(str(quote).strip()) < 2:
        return False, "empty_or_too_short"
    if not source_text:
        return False, "empty_source"
    q_clean = str(quote).strip().strip("“”\"'「」『』")
    if len(q_clean) < 2:
        return False, "empty_or_too_short"
    if q_clean in source_text:
        return True, "exact_match"
    if _compact_ws(q_clean) in _compact_ws(source_text):
        return True, "whitespace_normalized_match"
    if _loose_compact(q_clean) in _loose_compact(source_text):
        return True, "punctuation_normalized_match"
    if "..." in q_clean or "……" in q_clean:
        segs = [seg.strip() for seg in re.split(r"\.{3,}|…+", q_clean) if len(seg.strip()) >= 4]
        if segs:
            hay = _loose_compact(source_text)
            pos = 0
            for seg in segs:
                idx = hay.find(_loose_compact(seg), pos)
                if idx == -1:
                    return False, "not_found_in_source"
                pos = idx + len(_loose_compact(seg))
            return True, "ellipsis_segments_in_order_match"
    return False, "not_found_in_source"


# ---------------------------------------------------------------------------
# Scoring Helpers (MFR & Claim-Level Verdict Metrics)
# ---------------------------------------------------------------------------

def match_fact_against_set(
    target_fact: Mapping[str, Any],
    candidate_facts: Sequence[Mapping[str, Any]],
    cause_key: Optional[str] = None,
) -> bool:
    """Return True if ``target_fact`` matches any proposition in ``candidate_facts``."""
    t_norm = normalize_proposition(target_fact, cause_key=cause_key)
    t_key = proposition_key(t_norm)
    t_role = t_norm["party_role"]
    t_attr = t_norm["fact_attribute"]
    t_val = t_norm["normalized_value"]
    t_pol = t_norm["polarity"]

    for cand in candidate_facts or []:
        c_norm = normalize_proposition(cand, cause_key=cause_key)
        if proposition_key(c_norm) == t_key:
            return True
        if (
            c_norm["fact_attribute"] == t_attr
            and c_norm["polarity"] == t_pol
            and _roles_compatible_for_dedup(t_role, c_norm["party_role"], t_attr)
            and _values_equivalent(t_val, c_norm["normalized_value"], fact_attribute=t_attr)
        ):
            return True
    return False


def compute_mfr(
    f0: Sequence[Mapping[str, Any]],
    f_new: Sequence[Mapping[str, Any]],
    hidden_facts: Sequence[Mapping[str, Any]],
    cause_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute Material-Fact Recall (MFR): counts each atomic fact in $F^*$ at most once
    against $F_0 \\cup F_{\\text{new}}$.
    """
    norm_f0 = [normalize_proposition(p, cause_key=cause_key) for p in (f0 or [])]
    norm_f_new = [normalize_proposition(p, cause_key=cause_key) for p in (f_new or [])]
    combined = norm_f0 + norm_f_new

    total = len(hidden_facts or [])
    matched_ids: List[str] = []
    unmatched_ids: List[str] = []
    matched_from_f0 = 0
    matched_from_f_new_only = 0
    seen_target_keys: set[Tuple[str, str, str, str]] = set()
    unique_total = 0

    for idx, hf in enumerate(hidden_facts or []):
        fid = str(hf.get("fact_id") or f"F{idx + 1}")
        t_key = proposition_key(hf, cause_key=cause_key)
        if t_key in seen_target_keys:
            continue
        seen_target_keys.add(t_key)
        unique_total += 1

        in_f0 = match_fact_against_set(hf, norm_f0, cause_key=cause_key)
        in_combined = in_f0 or match_fact_against_set(hf, combined, cause_key=cause_key)
        if in_combined:
            matched_ids.append(fid)
            if in_f0:
                matched_from_f0 += 1
            else:
                matched_from_f_new_only += 1
        else:
            unmatched_ids.append(fid)

    mfr = round(len(matched_ids) / unique_total, 6) if unique_total > 0 else 0.0
    return {
        "mfr": mfr,
        "matched_count": len(matched_ids),
        "total_hidden_facts": unique_total,
        "raw_hidden_facts_len": total,
        "matched_from_f0_count": matched_from_f0,
        "matched_from_f_new_only_count": matched_from_f_new_only,
        "matched_fact_ids": matched_ids,
        "unmatched_fact_ids": unmatched_ids,
    }


def compute_claim_verdict_metrics(
    pred_outcomes: Sequence[str],
    gold_outcomes: Sequence[str],
) -> Dict[str, Any]:
    """Compute exact accuracy, Macro-F1, per-class F1, and confusion matrix across
    ``{'supported', 'partially_supported', 'dismissed'}``.
    """
    if len(pred_outcomes) != len(gold_outcomes):
        raise ValueError(
            f"Length mismatch: pred_outcomes ({len(pred_outcomes)}) != gold_outcomes ({len(gold_outcomes)})"
        )
    n = len(gold_outcomes)
    if n == 0:
        return {
            "count": 0,
            "exact_accuracy": 0.0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "macro_f1_all_3_classes": 0.0,
            "per_class": {
                cls: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0, "predicted": 0}
                for cls in VALID_VERDICT_OUTCOMES
            },
            "confusion_matrix": {
                g: {p: 0 for p in VALID_VERDICT_OUTCOMES} for g in VALID_VERDICT_OUTCOMES
            },
        }

    preds = [normalize_verdict_outcome(x) for x in pred_outcomes]
    golds = [normalize_verdict_outcome(x) for x in gold_outcomes]

    cm: Dict[str, Dict[str, int]] = {
        g: {p: 0 for p in VALID_VERDICT_OUTCOMES} for g in VALID_VERDICT_OUTCOMES
    }
    correct = 0
    for p, g in zip(preds, golds):
        cm[g][p] += 1
        if p == g:
            correct += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    present_f1s: List[float] = []
    all_f1s: List[float] = []

    for cls in VALID_VERDICT_OUTCOMES:
        tp = cm[cls][cls]
        fp = sum(cm[g][cls] for g in VALID_VERDICT_OUTCOMES if g != cls)
        fn = sum(cm[cls][p] for p in VALID_VERDICT_OUTCOMES if p != cls)
        support = tp + fn
        predicted = tp + fp
        precision = tp / predicted if predicted > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[cls] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
            "predicted": predicted,
        }
        all_f1s.append(f1)
        if support > 0 or predicted > 0:
            present_f1s.append(f1)

    acc = round(correct / n, 6)
    macro_f1 = round(sum(present_f1s) / len(present_f1s), 6) if present_f1s else 0.0
    macro_f1_all = round(sum(all_f1s) / len(all_f1s), 6)
    return {
        "count": n,
        "correct": correct,
        "exact_accuracy": acc,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_f1_all_3_classes": macro_f1_all,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


# ---------------------------------------------------------------------------
# Robust JSON Extraction
# ---------------------------------------------------------------------------

_THINK_PREFIX_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from LLM text output, stripping <think> blocks,
    Markdown code fences, or surrounding prose.
    """
    cleaned = _THINK_PREFIX_RE.sub("", text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    # Also handle embedded fenced JSON block
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.IGNORECASE | re.DOTALL)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = cleaned.find("{", idx)
        if start == -1:
            break
        try:
            obj, _ = decoder.raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        idx = start + 1

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start: end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM response did not contain a valid JSON object.")
