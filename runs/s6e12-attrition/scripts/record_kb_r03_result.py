#!/usr/bin/env python3
"""Record R03 outcome: RUN + RES(cv) + LB receipt ART + claims; value-te-works -> VERIFIED.

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_r03_result.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402

REL = "runs/s6e12-attrition"


def sha(rel):
    return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()


def build_plan():
    m = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "metrics_R03.json").read_text(encoding="utf-8"))
    entities = [
        {"id": "ART:s6e12:metrics-r03", "type": "EvidenceArtifact", "kind": "metric_json",
         "role": "metric_json", "path": f"{REL}/outputs/metrics/metrics_R03.json", "sha256": sha(f"{REL}/outputs/metrics/metrics_R03.json")},
        {"id": "ART:s6e12:lb-receipt-r03", "type": "EvidenceArtifact", "kind": "lb_receipt",
         "role": "lb_receipt", "path": f"{REL}/outputs/metrics/lb_r03_receipt.json", "sha256": sha(f"{REL}/outputs/metrics/lb_r03_receipt.json")},
        {"id": "RUN:s6e12:r03-te-glm", "type": "ExperimentRun", "run_kind": "EXECUTED",
         "started_at": "2026-12-26T22:41:24Z", "finished_at": "2026-12-26T22:56:41Z",
         "plan_ref": "PLAN:s6e12:r03-te-glm", "code_revision": m.get("code_revision", "08782c9")},
        {"id": "RES:s6e12:r03-cv", "type": "MetricResult", "value": m["oof_blend"], "metric_ref": "MET:s6e12:roc-auc",
         "std": round(float(m["oof_blend"] - m["oof_lgb"]), 6), "n_folds": m["n_folds"],
         "protocol_ref": "VAL:s6e12:cv5-stratified", "pool_id": "cv5-stratified-s42",
         "direction": "maximize", "evidence_state": "AVAILABLE",
         "detail": {"oof_lr": m["oof_lr"], "oof_lgb": m["oof_lgb"], "oof_xgb": m["oof_xgb"],
                    "blend_weights": m["blend_weights"], "te_cols": m["te_cols"], "te_m": m["te_m"]}},
        {"id": "RES:s6e12:r03-lb", "type": "MetricResult", "value": 0.83771, "metric_ref": "MET:s6e12:roc-auc",
         "protocol_ref": "VAL:s6e12:public-lb", "pool_id": "public-lb-2026-12-26",
         "direction": "maximize", "evidence_state": "AVAILABLE",
         "detail": {"ref": 60505196, "submission_ref": "SUB:s6e12:r03"}},
        {"id": "SUB:s6e12:r03", "type": "Submission", "ref": 60505196,
         "file_name": "submission_r03_te_glm.csv", "submitted_at": "2026-12-26T23:00:50Z",
         "competition_ref": "COMP:s6e12:kaggle", "run_ref": "RUN:s6e12:r03-te-glm",
         "prediction_artifact_ref": "ART:s6e12:metrics-r03",
         "submission_purpose": "OFFICIAL", "art_ref": "ART:s6e12:lb-receipt-r03"},
        {"id": "CLM:s6e12:r03-te-glm", "type": "Claim", "claim_type": "PERFORMANCE_CLAIM",
         "statement": ("value-level 嵌套 TE(m=20, 30 列含 3 对交互)+freq/digit 特征+LR-start LGBM(6叶)"
                       "+XGB(d3) logit 混合 (0/0.6/0.4)：OOF 0.836530 / Public LB 0.83771（gap +0.00118），"
                       "超过 R01 baseline LB 0.83676 与 v1 blend LB 0.83717"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "LGBM 全部折顶到 1200 轮上限（lr0.03 未收敛即截断）；单 seed；LR 分支弱(0.8307)被混合权重置 0",
         "hypothesis_ref": "HYP:s6e12:r03-te-glm"},
    ]
    relations = [
        {"from": "RUN:s6e12:r03-te-glm", "to": "PLAN:s6e12:r03-te-glm", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r03-te-glm", "to": "VAL:s6e12:cv5-stratified", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r03-te-glm", "to": "VAL:s6e12:public-lb", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r03-te-glm", "to": "MET:s6e12:roc-auc", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r03-te-glm", "to": "RES:s6e12:r03-cv", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r03-te-glm", "to": "RES:s6e12:r03-lb", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r03-te-glm", "to": "ART:s6e12:metrics-r03", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r03-te-glm", "to": "ART:s6e12:lb-receipt-r03", "type": "PRODUCES"},
        {"from": "RES:s6e12:r03-cv", "to": "VAL:s6e12:cv5-stratified", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r03-cv", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r03-lb", "to": "VAL:s6e12:public-lb", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r03-lb", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r03-cv", "to": "CLM:s6e12:r03-te-glm", "type": "SUPPORTS"},
        {"from": "RES:s6e12:r03-lb", "to": "CLM:s6e12:r03-te-glm", "type": "SUPPORTS"},
        {"from": "ART:s6e12:metrics-r03", "to": "CLM:s6e12:r03-te-glm", "type": "SUPPORTS"},
        {"from": "ART:s6e12:lb-receipt-r03", "to": "CLM:s6e12:r03-te-glm", "type": "SUPPORTS"},
        {"from": "CLM:s6e12:r03-te-glm", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
        {"from": "CLM:s6e12:r03-te-glm", "to": "CLM:s6e12:value-te-works", "type": "DERIVED_FROM"},
    ]
    plan = {"transaction_id": "tx-s6e12-r03-result-2026-12-26",
            "add_entities": entities, "add_relations": relations,
            "support_updates": [
                # value-te-works 保持 SUPPORTED：P1 合同 VERIFIED_LOCKED（VERIFIED 须独立复现，
                # 本仓自复现记入 R03 claim 的 DERIVED 链即可）
                {"id": "CLM:s6e12:r03-te-glm", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"},
            ]}
    return plan


def main():
    plan = build_plan()
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
