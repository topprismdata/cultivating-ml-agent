"""tests/kb_fixtures.py — 合法最小链（真数据：store-sales ffill 教训，2024-08-15）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))


def claim_ffill():
    return {"id": "CLM:store-sales:ffill-fix", "type": "Claim", "created_at": "2024-08-15",
            "statement": "v1→v3 ffill 修复使 Public LB 从 2.67192 改善至 1.90248（-0.77）",
            "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
            "limitations": "单一竞赛单一提交时刻的公开榜分数；未含 Private 复核",
            "lifecycle_status": "ACTIVE", "support_state": "SUPPORTED",
            "epistemic_status": "SELF_REVIEWED"}


def claim_zero_fill():
    return {"id": "CLM:store-sales:zero-fill", "type": "Claim", "created_at": "2024-08-15",
            "statement": "用 sales=0 填充 lag 特征可改善 LB",
            "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
            "limitations": "仅 v2 单次对照", "lifecycle_status": "RETRACTED",
            "support_state": "REFUTED", "epistemic_status": "SELF_REVIEWED"}


def scope_entity():
    return {"id": "SCP:store-sales:ffill-fix", "type": "Scope",
            "applicability": "Kaggle 时序竞赛的 lag 特征管线",
            "exclusions": "非时序表格任务；test 集无滞后真值的场景"}


def metric_def():
    return {"id": "MET:store-sales:rmsle", "type": "MetricDefinition", "name": "RMSLE",
            "direction": "minimize", "aggregation": "mean", "failure_policy": "error"}


def val_protocol():
    return {"id": "VAL:store-sales:public-lb", "type": "ValidationProtocol",
            "split_strategy": "official_public_lb", "folds": "1",
            "leakage_guard": "Kaggle LB 为唯一真值来源"}


def res(value, rid):
    return {"id": f"RES:store-sales:{rid}", "type": "MetricResult", "value": str(value),
            "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
            "direction": "minimize", "evidence_state": "AVAILABLE"}


def plan_entity():
    return {"id": "PLAN:store-sales:v3", "type": "ExperimentPlan",
            "ir_ref": "unrecorded-pre-v0.11", "content_hash": "unrecorded"}


def run_entity():
    return {"id": "RUN:store-sales:v3", "type": "ExperimentRun",
            "plan_ref": "PLAN:store-sales:v3", "run_kind": "RECONSTRUCTED"}


def seed_entities():
    return [claim_ffill(), claim_zero_fill(), scope_entity(), metric_def(),
            val_protocol(), res(2.67192, "v1"), res(2.83107, "v2"), res(1.90248, "v3"),
            plan_entity(), run_entity()]


def seed_relations():
    return [
        {"from": "RES:store-sales:v3", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v1", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v2", "to": "CLM:store-sales:zero-fill", "type": "REFUTES"},
        {"from": "RUN:store-sales:v3", "to": "RES:store-sales:v3", "type": "PRODUCES"},
        {"from": "RUN:store-sales:v3", "to": "PLAN:store-sales:v3", "type": "DEPENDS_ON"},
        {"from": "CLM:store-sales:ffill-fix", "to": "SCP:store-sales:ffill-fix", "type": "APPLIES_TO"},
    ]
