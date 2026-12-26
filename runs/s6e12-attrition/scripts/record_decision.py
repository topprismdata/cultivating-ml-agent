#!/usr/bin/env python3
"""Record the R01 baseline adoption decision as a DecisionTrace ledger (JSONL).

Run from repo root:
    python runs/s6e12-attrition/scripts/record_decision.py
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

from ir.experiment_ir import load_ir, authorize_execution  # noqa: E402
from ir.decision_trace import (  # noqa: E402
    new_decision, append_event, save_decision, load_decision, verify_decision,
)

REL_PROJECT = "runs/s6e12-attrition"


def main():
    ir = load_ir(PROJECT_ROOT / "ir" / "exp-r01-baseline.json")
    verdict = authorize_execution(ir)
    metrics = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "metrics_R01_baseline.json")
                         .read_text(encoding="utf-8"))
    data_sha = hashlib.sha256((PROJECT_ROOT / "data" / "raw" / "train.csv").read_bytes()).hexdigest()
    code_version = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()

    params = metrics["params"]
    hgb = {"candidate_id": "hgb-r01", "family": "sklearn_hist_gradient_boosting",
           "params": params, "metric_value": metrics["cv_mean"]}
    prior = {"candidate_id": "constant-prior-0.177918", "family": "constant_prior",
             "params": {"p": 0.177918}, "metric_value": 0.5}
    outcome = {
        "intent_ref": "intent://s6e12/r01-baseline-hgb",
        "state_snapshot_ref": {"ir_content_hash": ir["content_hash"],
                               "data_sha256": data_sha, "code_version": code_version},
        "alternatives": [hgb, prior],
        "constraint_check": [{"gate_id": g.gate_id, "status": g.status} for g in verdict.gates],
        "baseline_ref": {"baseline_id": "constant-prior-0.177918",
                         "protocol_ref": ir["validation_protocol_ref"], "score": 0.5},
        "selected_option": hgb,
        "rejected_options_and_reasons": [
            {"candidate_id": "constant-prior-0.177918", "reason": "lost_to_selected",
             "detail": f"0.5 < {metrics['cv_mean']} 同协议 5 折均值"}
        ],
        "uncertainty": {"metric_std": metrics["cv_std"], "margin": 0.0,
                        "note": "5 折 ROC AUC 标准差"},
        "decision_actor": "agent:omp",
        "authorization_ref": "chat://omp/2026-12-26#user-approved-s6e12-validation",
        "evidence_refs": [
            f"{REL_PROJECT}/ir/exp-r01-baseline.json",
            f"{REL_PROJECT}/outputs/metrics/metrics_R01_baseline.json",
        ],
        "metric_name": "roc_auc",
        "metric_direction": "maximize",
    }
    d = new_decision(outcome)
    append_event(d, "approved", actor="human:ghb",
                 authorization_ref="chat://omp/2026-12-26#user-approved-s6e12-validation")
    append_event(d, "executed", actor="agent:omp",
                 execution_ref=f"{REL_PROJECT}/outputs/metrics/metrics_R01_baseline.json")
    append_event(d, "evaluated", actor="agent:omp",
                 evidence_refs=[f"{REL_PROJECT}/outputs/metrics/metrics_R01_baseline.json",
                                f"{REL_PROJECT}/outputs/metrics/lb_r01_receipt.json"],
                 outcome_refs=[f"{REL_PROJECT}/outputs/metrics/lb_r01_receipt.json"])
    verify_decision(d)
    path = save_decision(d, PROJECT_ROOT / "decisions")
    loaded = load_decision(path)
    print(json.dumps({"decision_id": loaded["decision_id"], "status": loaded["status"],
                      "ledger": str(path.relative_to(REPO_ROOT))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
