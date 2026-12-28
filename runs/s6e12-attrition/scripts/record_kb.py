#!/usr/bin/env python3
"""Record the S6E12 R01 baseline run into the auditable KB ledger.

Run from repo root:
    python runs/s6e12-attrition/scripts/record_kb.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent      # runs/s6e12-attrition
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402

REL_PROJECT = "runs/s6e12-attrition"


def sha(rel_path):
    return hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()


def art(eid, rel_path, role):
    return {"id": eid, "type": "EvidenceArtifact", "path": rel_path,
            "sha256": sha(rel_path), "role": role}


def build_plan():
    metrics = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "metrics_R01_baseline.json")
                         .read_text(encoding="utf-8"))
    receipt = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "lb_r01_receipt.json")
                         .read_text(encoding="utf-8"))
    ir = json.loads((PROJECT_ROOT / "ir" / "exp-r01-baseline.json").read_text(encoding="utf-8"))
    cv = str(metrics["cv_mean"])
    cv_std = str(metrics["cv_std"])
    lb = str(receipt["our_submission"]["publicScore"])
    gap = round(float(lb) - float(metrics["cv_mean"]), 5)

    artifacts = [
        art("ART:s6e12:config", f"{REL_PROJECT}/config.yaml", "CONFIG"),
        art("ART:s6e12:eda-report", f"{REL_PROJECT}/outputs/metrics/eda_report.json", "ANALYSIS"),
        art("ART:s6e12:ir-r01", f"{REL_PROJECT}/ir/exp-r01-baseline.json", "EXPERIMENT_IR"),
        art("ART:s6e12:metrics-r01", f"{REL_PROJECT}/outputs/metrics/metrics_R01_baseline.json", "METRICS"),
        art("ART:s6e12:lb-receipt-r01", f"{REL_PROJECT}/outputs/metrics/lb_r01_receipt.json", "LEADERBOARD_RECEIPT"),
    ]
    entities = [
        {"id": "COMP:s6e12:kaggle", "type": "Competition", "platform": "Kaggle",
         "namespace": "playground-series-s6e12",
         "official_url": "https://www.kaggle.com/competitions/playground-series-s6e12"},
        {"id": "SCP:s6e12:attrition-tabular", "type": "Scope",
         "applicability": "Playground S6E12 员工流失二分类：21 数值 + 6 低基数类别特征，ROC AUC",
         "exclusions": "非时序/文本/模拟类任务；不考虑外部数据融合"},
        {"id": "TASK:s6e12:attrition", "type": "MLTask",
         "task_family": "tabular_binary_classification",
         "objective": "predict P(attrition == 'Yes') in [0,1]"},
        {"id": "VAL:s6e12:cv5-stratified", "type": "ValidationProtocol",
         "split_strategy": "stratified",
         "folds": "5",
         "leakage_guard": "target absent from test (validate_pipeline); no train/test id overlap; dummies fit on train, test reindexed"},
        {"id": "VAL:s6e12:public-lb", "type": "ValidationProtocol",
         "split_strategy": "official_public_lb",
         "folds": "1",
         "leakage_guard": "Kaggle public LB subset; score captured in platform receipt ART"},
        {"id": "MET:s6e12:roc-auc", "type": "MetricDefinition",
         "name": "roc_auc", "direction": "maximize", "aggregation": "mean",
         "failure_policy": "error"},
    ] + artifacts + [
        {"id": "PLAN:s6e12:r01-baseline", "type": "ExperimentPlan",
         "ir_ref": f"{REL_PROJECT}/ir/exp-r01-baseline.json",
         "content_hash": ir["content_hash"]},
        {"id": "RUN:s6e12:r01-baseline", "type": "ExperimentRun",
         "plan_ref": "PLAN:s6e12:r01-baseline", "run_kind": "EXECUTED"},
        {"id": "RES:s6e12:r01-cv", "type": "MetricResult", "value": cv,
         "protocol_ref": "VAL:s6e12:cv5-stratified", "pool_id": "cv5-stratified-s42",
         "direction": "maximize", "evidence_state": "AVAILABLE", "std": cv_std},
        {"id": "RES:s6e12:r01-lb", "type": "MetricResult", "value": lb,
         "protocol_ref": "VAL:s6e12:public-lb", "pool_id": "kaggle-public-s6e12",
         "direction": "maximize", "evidence_state": "AVAILABLE"},
        {"id": "CLM:s6e12:r01-baseline", "type": "Claim",
         "statement": (f"S6E12 R01 原始特征 HGB baseline：5 折分层 CV ROC AUC {cv}±{cv_std}，"
                       f"public LB {lb}（LB-CV 差 {gap:+.5f}）"),
         "claim_type": "PERFORMANCE_CLAIM",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": ("单模型无特征工程基线；public LB 为子集估计；"
                         "已有 v1 4model rank-blend 提交 LB 0.83717 未纳入对比；"
                         "未做特征重要性/消融"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED",
         "epistemic_status": "SELF_REVIEWED"},
    ]
    relations = [
        {"from": "RUN:s6e12:r01-baseline", "to": "PLAN:s6e12:r01-baseline", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r01-baseline", "to": "VAL:s6e12:cv5-stratified", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r01-baseline", "to": "VAL:s6e12:public-lb", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r01-baseline", "to": "MET:s6e12:roc-auc", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r01-baseline", "to": "RES:s6e12:r01-cv", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r01-baseline", "to": "RES:s6e12:r01-lb", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r01-baseline", "to": "ART:s6e12:metrics-r01", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r01-baseline", "to": "ART:s6e12:lb-receipt-r01", "type": "PRODUCES"},
        {"from": "RES:s6e12:r01-cv", "to": "VAL:s6e12:cv5-stratified", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r01-cv", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r01-lb", "to": "VAL:s6e12:public-lb", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r01-lb", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "CLM:s6e12:r01-baseline", "to": "SCP:s6e12:attrition-tabular", "type": "APPLIES_TO"},
        {"from": "CLM:s6e12:r01-baseline", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
        {"from": "CLM:s6e12:r01-baseline", "to": "COMP:s6e12:kaggle", "type": "APPLIES_TO"},
        {"from": "RES:s6e12:r01-cv", "to": "CLM:s6e12:r01-baseline", "type": "SUPPORTS"},
        {"from": "RES:s6e12:r01-lb", "to": "CLM:s6e12:r01-baseline", "type": "SUPPORTS"},
        {"from": "ART:s6e12:metrics-r01", "to": "CLM:s6e12:r01-baseline", "type": "SUPPORTS"},
        {"from": "ART:s6e12:lb-receipt-r01", "to": "CLM:s6e12:r01-baseline", "type": "SUPPORTS"},
    ]
    plan = {
        "transaction_id": "tx-s6e12-r01-2026-12-26",
        "add_entities": entities,
        "add_relations": relations,
        "support_updates": [
            {"id": "CLM:s6e12:r01-baseline", "field": "support_state",
             "from": "UNSUPPORTED", "to": "SUPPORTED"},
        ],
    }
    return plan


def main():
    plan = build_plan()
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
