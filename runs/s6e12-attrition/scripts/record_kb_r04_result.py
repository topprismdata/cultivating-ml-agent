#!/usr/bin/env python3
"""Record R04 outcome: RUN + RES(stack cv) + LB snapshot + 2 SUBs + claims (R10 separation).

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_r04_result.py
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
    m = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "metrics_R04.json").read_text(encoding="utf-8"))
    entities = [
        {"id": "ART:s6e12:metrics-r04", "type": "EvidenceArtifact", "kind": "metric_json",
         "role": "metric_json", "path": f"{REL}/outputs/metrics/metrics_R04.json", "sha256": sha(f"{REL}/outputs/metrics/metrics_R04.json")},
        {"id": "ART:s6e12:lb-receipt-r04", "type": "EvidenceArtifact", "kind": "lb_receipt",
         "role": "lb_receipt", "path": f"{REL}/outputs/metrics/lb_r04_receipt.json", "sha256": sha(f"{REL}/outputs/metrics/lb_r04_receipt.json")},
        {"id": "RUN:s6e12:r04-bank-stack", "type": "ExperimentRun", "run_kind": "EXECUTED",
         "started_at": "2026-12-26T23:04:10Z", "finished_at": "2026-12-26T23:29:33Z",
         "plan_ref": "PLAN:s6e12:r04-bank-stack", "code_revision": m.get("code_revision", "08782c9")},
        {"id": "RES:s6e12:r04-stack-cv", "type": "MetricResult", "value": 0.837805, "metric_ref": "MET:s6e12:roc-auc",
         "n_folds": 5, "protocol_ref": "VAL:s6e12:cv5-stratified", "pool_id": "cv5-stratified-s42",
         "direction": "maximize", "evidence_state": "AVAILABLE",
         "detail": {"fold_aucs": m["fold_aucs"], "with_r03_member": m.get("stack_oof_bank_r03"),
                    "adds_anything": "tie (-0.00000 +/- 0.00000, 3/5 folds)"}},
        {"id": "RES:s6e12:r04-lb-stack", "type": "MetricResult", "value": 0.83880, "metric_ref": "MET:s6e12:roc-auc",
         "protocol_ref": "VAL:s6e12:public-lb", "pool_id": "public-lb-2026-12-26",
         "direction": "maximize", "evidence_state": "AVAILABLE", "detail": {"ref": 60506350}},
        {"id": "RES:s6e12:r04-lb-blend", "type": "MetricResult", "value": 0.83882, "metric_ref": "MET:s6e12:roc-auc",
         "protocol_ref": "VAL:s6e12:public-lb", "pool_id": "public-lb-2026-12-26",
         "direction": "maximize", "evidence_state": "AVAILABLE", "detail": {"ref": 60506364}},
        {"id": "LB:s6e12:public-2026-12-26", "type": "LeaderboardSnapshot",
         "competition_ref": "COMP:s6e12:kaggle", "captured_at": "2026-12-26T15:31:16Z",
         "public_or_private": "public", "metric_ref": "MET:s6e12:roc-auc", "score": 0.84711,
         "evidence_artifact_ref": "ART:s6e12:lb-receipt-r04",
         "teams": 2975, "top5_cutoff": 0.84471, "our_best_rank": "762/2975 (top 25.6%)",
         "note": "public top 段含泄漏文件（NARWHAL 类）；诚实上限 ~0.8396 = top 6.2%"},
        {"id": "SUB:s6e12:r04-stack", "type": "Submission", "ref": 60506350,
         "file_name": "submission_r04_stack.csv", "submitted_at": "2026-12-26T23:30:40Z",
         "competition_ref": "COMP:s6e12:kaggle", "run_ref": "RUN:s6e12:r04-bank-stack",
         "prediction_artifact_ref": "ART:s6e12:metrics-r04", "submission_purpose": "OFFICIAL"},
        {"id": "SUB:s6e12:r04-blend", "type": "Submission", "ref": 60506364,
         "file_name": "submission_r04_goodpjw2008_w10.csv", "submitted_at": "2026-12-26T23:30:55Z",
         "competition_ref": "COMP:s6e12:kaggle", "run_ref": "RUN:s6e12:r04-bank-stack",
         "prediction_artifact_ref": "ART:s6e12:metrics-r04", "submission_purpose": "OFFICIAL"},
        {"id": "CLM:s6e12:r04-bank-stack", "type": "Claim", "claim_type": "PERFORMANCE_CLAIM",
         "statement": ("393 成员公开 OOF bank 的嵌套 LR 栈：OOF 0.837805 / Public LB 0.83880（rank 807/2975, top 27.1%）；"
                       "+R03 成员 tie（±0.00000）；×goodpjw2008 w=0.10 rank blend LB 0.83882（rank 762, top 25.6%）"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": ("partner 与本栈同源（bank 成员主导），w=0.10 增益仅 +0.00002，远低于 LIT:lucas "
                         "0.8395x（其栈 459 成员与 partner 差异更大）；LB 榜位口径见 LBS 快照"),
         "hypothesis_ref": "HYP:s6e12:r04-bank-stack"},
    ]
    relations = [
        {"from": "RUN:s6e12:r04-bank-stack", "to": "PLAN:s6e12:r04-bank-stack", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "VAL:s6e12:cv5-stratified", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "VAL:s6e12:public-lb", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "MET:s6e12:roc-auc", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "RES:s6e12:r04-stack-cv", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "RES:s6e12:r04-lb-stack", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "RES:s6e12:r04-lb-blend", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "ART:s6e12:metrics-r04", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r04-bank-stack", "to": "ART:s6e12:lb-receipt-r04", "type": "PRODUCES"},
        {"from": "RES:s6e12:r04-stack-cv", "to": "VAL:s6e12:cv5-stratified", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r04-stack-cv", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r04-lb-stack", "to": "VAL:s6e12:public-lb", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r04-lb-blend", "to": "VAL:s6e12:public-lb", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r04-stack-cv", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "RES:s6e12:r04-lb-stack", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "RES:s6e12:r04-lb-blend", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "ART:s6e12:metrics-r04", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "ART:s6e12:lb-receipt-r04", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "LB:s6e12:public-2026-12-26", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "LB:s6e12:public-2026-12-26", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "CLM:s6e12:r04-bank-stack", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ]
    plan = {"transaction_id": "tx-s6e12-r04-result-2026-12-26",
            "add_entities": entities, "add_relations": relations,
            "support_updates": [
                {"id": "CLM:s6e12:r04-bank-stack", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"},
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
