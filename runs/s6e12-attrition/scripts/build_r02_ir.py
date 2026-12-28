#!/usr/bin/env python3
"""Build the R02 ExperimentIR (LightGBM with native categoricals) + six gates.

Run from repo root:
    python runs/s6e12-attrition/scripts/build_r02_ir.py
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
OUT = PROJECT_ROOT / "ir" / "exp-r02-lgbm.json"
CREATED_AT = "2026-12-26T14:27:00Z"


def build():
    data_sha = hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    protocol = {"strategy": "stratified", "n_folds": 5}
    ir = {
        "schema_version": "0.1.0",
        "experiment_id": "s6e12-r02-lgbm",
        "task_ref": "kaggle://playground-series-s6e12",
        "world_state_ref": "kb/data@sha256:" + kb_ledger.ledger_identity_sha(),
        "objective": (
            "R02: test LightGBM with native categorical features and higher capacity "
            "(up to 3000 trees, lr 0.03, 63 leaves, early stopping on fold val AUC) against "
            "R01 HGB baseline (CV 0.835241); submit OOF-averaged test probabilities to public LB. "
            "Knowledge anchors: SKL:s6e12:catboost-first-tabular (native categorical GBDT), "
            "CLM:s6e12:signal-features (dominant continuous signals + work_mode)."
        ),
        "dataset_snapshot_ref": {
            "uri": "runs/s6e12-attrition/data/raw/train.csv",
            "sha256": data_sha,
            "rows": 699689,
            "as_of": "2026-12-26T14:00:00Z",
        },
        "feature_set_ref": "runs/s6e12-attrition/scripts/run_r02_lgbm.py#raw_native_cat_v0",
        "validation_protocol_ref": protocol,
        "metric_definition_ref": {"name": "roc_auc", "direction": "maximize"},
        "baseline_ref": {
            "baseline_id": "r01-hgb-baseline",
            "protocol_ref": protocol,
            "score": 0.835241,
        },
        "candidates": [
            {
                "candidate_id": "lgbm-r02-native-cat",
                "family": "lightgbm",
                "params": {
                    "objective": "binary",
                    "learning_rate": 0.03,
                    "num_leaves": 63,
                    "min_child_samples": 50,
                    "feature_fraction": 0.8,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "n_estimators": 3000,
                    "early_stopping_rounds": 100,
                    "random_state": 42,
                    "n_jobs": -1,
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
                "description": "same stratified 5-fold split (shuffle, random_state=42) as R01; early stopping uses the fold validation split only",
                "check": "scripts.run_r02_lgbm:StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            },
            {
                "type": "submission_format",
                "description": "submission ids equal sample_submission ids in order; probabilities in [0,1]; no NaN",
                "check": "utils.submission.validate_and_save(submission, sample_sub, path, check_range=(0,1))",
            },
        ],
        "soft_preferences": [{"name": "native-categorical-handling", "weight": 0.3}],
        "budget": {"max_train_hours": 2.0, "max_runs": 12},
        "expected_artifacts": [
            "outputs/oof/oof_R02_lgbm.csv",
            "outputs/submissions/submission_r02_lgbm.csv",
            "outputs/metrics/metrics_R02_lgbm.json",
        ],
        "authorization": {
            "authorized_by": "ghb",
            "authorization_ref": "chat://omp/2026-12-26#user-said-continue-target-top5pct",
            "granted_at": "2026-12-26T14:25:00Z",
        },
        "source_ref": "agent:omp@2026-12-26 (kb_reason brief 35bd2e11; SKL:s6e12:catboost-first-tabular)",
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
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())
