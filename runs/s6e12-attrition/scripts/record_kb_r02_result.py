#!/usr/bin/env python3
"""Record R02 outcome into the kb ledger: RUN + RES(CV) + ART(metrics) + parity claim;
HYP:s6e12:r02-lgbm prediction refuted -> CLM:s6e12:capacity-no-gain (REFUTES chain).

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_r02_result.py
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
    m = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "metrics_R02_lgbm.json").read_text(encoding="utf-8"))
    entities = [
        {"id": "ART:s6e12:metrics-r02", "type": "EvidenceArtifact", "kind": "metric_json",
         "role": "metric_json", "path": f"{REL}/outputs/metrics/metrics_R02_lgbm.json", "sha256": sha(f"{REL}/outputs/metrics/metrics_R02_lgbm.json")},
        {"id": "RUN:s6e12:r02-lgbm", "type": "ExperimentRun", "run_kind": "EXECUTED",
         "started_at": "2026-12-26T14:41:26Z", "finished_at": "2026-12-26T14:44:45Z",
         "plan_ref": "PLAN:s6e12:r02-lgbm", "code_revision": m.get("code_revision", "b0f8bd0ee554")},
        {"id": "RES:s6e12:r02-cv", "type": "MetricResult", "value": m["cv_mean"], "metric_ref": "MET:s6e12:roc-auc",
         "std": m["cv_std"], "n_folds": m["n_folds"], "protocol_ref": "VAL:s6e12:cv5-stratified",
         "pool_id": "cv5-stratified-s42", "direction": "maximize", "evidence_state": "AVAILABLE",
         "per_fold": m["fold_auc"], "best_iters": m["best_iters"]},
        {"id": "CLM:s6e12:r02-lgbm", "type": "Claim", "claim_type": "PERFORMANCE_CLAIM",
         "statement": ("LightGBM 原生类别（lr0.03/63叶/早停，5折均值）CV ROC AUC 0.835279±0.000465，"
                       "与 R01 HGB baseline 0.835241 持平（+0.00004）；未提交 LB"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "单 seed；未调参（Optuna）；未与 v1 blend CV 口径对齐",
         "hypothesis_ref": "HYP:s6e12:r02-lgbm"},
        {"id": "CLM:s6e12:capacity-no-gain", "type": "Claim", "claim_type": "MECHANISM_CLAIM",
         "statement": ("s6e12 上'加大模型容量（HGB→LGBM 原生类别、更深更多树）'不改变 CV ROC AUC"
                       "（0.835241→0.835279，+0.00004 < 折间噪声 0.00047）；信号在 ~0.835 饱和，"
                       "主导杠杆在特征/生成器痕迹侧——与 L1/L2 文献结论一致"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "两模型族对比，非系统容量扫描；结论限定本数据集"},
    ]
    relations = [
        {"from": "RUN:s6e12:r02-lgbm", "to": "PLAN:s6e12:r02-lgbm", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r02-lgbm", "to": "VAL:s6e12:cv5-stratified", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r02-lgbm", "to": "MET:s6e12:roc-auc", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r02-lgbm", "to": "RES:s6e12:r02-cv", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r02-lgbm", "to": "ART:s6e12:metrics-r02", "type": "PRODUCES"},
        {"from": "RES:s6e12:r02-cv", "to": "VAL:s6e12:cv5-stratified", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r02-cv", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r02-cv", "to": "CLM:s6e12:r02-lgbm", "type": "SUPPORTS"},
        {"from": "ART:s6e12:metrics-r02", "to": "CLM:s6e12:r02-lgbm", "type": "SUPPORTS"},
        {"from": "RES:s6e12:r02-cv", "to": "CLM:s6e12:capacity-no-gain", "type": "SUPPORTS"},
        {"from": "LIT:s6e12:ajuarez93-writeup", "to": "CLM:s6e12:capacity-no-gain", "type": "SUPPORTS"},
        {"from": "LIT:s6e12:lucasbnas435-repo", "to": "CLM:s6e12:capacity-no-gain", "type": "SUPPORTS"},
        {"from": "CLM:s6e12:capacity-no-gain", "to": "CLM:s6e12:value-te-works", "type": "DERIVED_FROM"},
        {"from": "CLM:s6e12:r02-lgbm", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
        {"from": "CLM:s6e12:capacity-no-gain", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ]
    plan = {"transaction_id": "tx-s6e12-r02-result-2026-12-26",
            "add_entities": entities, "add_relations": relations,
            "support_updates": [
                {"id": "CLM:s6e12:r02-lgbm", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"},
                {"id": "CLM:s6e12:capacity-no-gain", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"},
                # value-te-works 的 VERIFIED 留给 R03 本仓复现，不在本事务升级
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
