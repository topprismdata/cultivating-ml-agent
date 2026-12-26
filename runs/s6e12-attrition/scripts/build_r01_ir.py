#!/usr/bin/env python3
"""Build the R01 ExperimentIR document, compute content_hash, run the six gates
and write runs/s6e12-attrition/ir/exp-r01-baseline.json.

Uses framework/src/ir/experiment_ir.py (contract 0.1.0). Run from repo root:
    python runs/s6e12-attrition/scripts/build_r01_ir.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

from ir.experiment_ir import compute_content_hash, load_ir, authorize_execution  # noqa: E402
import ledger as kb_ledger  # noqa: E402

TRAIN = PROJECT_ROOT / "data" / "raw" / "train.csv"
OUT = PROJECT_ROOT / "ir" / "exp-r01-baseline.json"
CREATED_AT = "2026-12-26T14:20:00Z"


def build():
    data_sha = hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    protocol = {"strategy": "stratified", "n_folds": 5}
    ir = {
        "schema_version": "0.1.0",
        "experiment_id": "s6e12-r01-baseline",
        "task_ref": "kaggle://playground-series-s6e12",
        "world_state_ref": "kb/data@sha256:" + kb_ledger.ledger_identity_sha(),
        "objective": (
            "Establish the R01 no-feature-engineering ROC AUC baseline for "
            "Playground S6E12 (predicting employee attrition): HistGradientBoosting "
            "with 21 numeric + one-hot 6 categorical raw features under stratified "
            "5-fold CV; submit OOF-averaged test probabilities to public LB to "
            "measure the CV-LB gap."
        ),
        "dataset_snapshot_ref": {
            "uri": "runs/s6e12-attrition/data/raw/train.csv",
            "sha256": data_sha,
            "rows": 699689,
            "as_of": "2026-12-26T14:00:00Z",
        },
        "feature_set_ref": "runs/s6e12-attrition/scripts/run_r01_baseline.py#raw_features_v0",
        "validation_protocol_ref": protocol,
        "metric_definition_ref": {"name": "roc_auc", "direction": "maximize"},
        "baseline_ref": {
            "baseline_id": "constant-prior-0.177918",
            "protocol_ref": protocol,
            "score": 0.5,
        },
        "candidates": [
            {
                "candidate_id": "hgb-r01",
                "family": "sklearn_hist_gradient_boosting",
                "params": {
                    "max_iter": 300,
                    "learning_rate": 0.06,
                    "max_leaf_nodes": 31,
                    "min_samples_leaf": 50,
                    "l2_regularization": 1.0,
                    "random_state": 42,
                },
            }
        ],
        "hard_constraints": [
            {
                "type": "leakage",
                "description": "target attrition must not appear in test; pipeline validation rejects target leakage",
                "check": "pipeline.validate.validate_pipeline(train, test, cfg, stage='after_data_loading')",
            },
            {
                "type": "split_reproducibility",
                "description": "same stratified 5-fold split (shuffle, random_state=42) for OOF CV and test averaging",
                "check": "scripts.run_r01_baseline:StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            },
            {
                "type": "submission_format",
                "description": "submission ids equal sample_submission ids in order; probabilities in [0,1]; no NaN",
                "check": "utils.submission.validate_and_save(submission, sample_sub, path, check_range=(0,1))",
            },
        ],
        "soft_preferences": [{"name": "single-model-baseline", "weight": 0.2}],
        "budget": {"max_train_hours": 2.0, "max_runs": 12},
        "expected_artifacts": [
            "outputs/oof/oof_R01_baseline.csv",
            "outputs/submissions/submission_r01_baseline.csv",
            "outputs/metrics/metrics_R01_baseline.json",
        ],
        "authorization": {
            "authorized_by": "ghb",
            "authorization_ref": "chat://omp/2026-12-26#user-approved-s6e12-validation",
            "granted_at": "2026-12-26T14:05:00Z",
        },
        "source_ref": "agent:omp@2026-12-26 (ml-agent-code-template workflow)",
        "created_at": CREATED_AT,
        "revision": 1,
    }
    ir["content_hash"] = compute_content_hash(ir)
    return ir


def main():
    ir = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ir, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    loaded = load_ir(OUT)
    verdict = authorize_execution(loaded)
    print("content_hash:", loaded["content_hash"])
    print("authorized:", verdict.ok)
    for g in verdict.gates:
        print(f"  {g.gate_id}: {g.status} — {g.reason}")
    if not verdict.ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
