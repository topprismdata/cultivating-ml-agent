#!/usr/bin/env python3
"""Build ExperimentIR for R03 (value-level nested TE + freq/digit features + GLM-start LGBM + XGB, logit blend).

Run from repo root:  python runs/s6e12-attrition/scripts/build_r03_ir.py
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]

ir = {
    "ir_version": "0.1.0",
    "experiment_id": "R03_te_glm_start_blend",
    "competition": "playground-series-s6e12",
    "created_at_utc": "2026-12-26T15:25:00Z",
    "hypothesis": "HYP:s6e12:r03-te-glm",
    "knowledge_basis": [
        "LIT:s6e12:ajuarez93-writeup (v3 recipe: OOF 0.83628 / LB 0.83791)",
        "LIT:s6e12:lucasbnas435-repo (GLM-start LGBM + value TE: CV 0.83670 / LB 0.83826)",
        "R02 refutation: pure capacity (LGBM raw) does not move CV (0.835279 vs 0.835241)",
    ],
    "dataset_snapshot_ref": {
        "train_csv_sha256_head": "see kb ART:s6e12:train-csv",
        "rows": {"train": 699689, "test": 299867},
        "original_external": "uditjain13/employee-attrition-and-hr-analytics-2026 (NOT used in R03; L2 evidence: +0.00014 only)",
    },
    "validation_protocol_ref": {
        "name": "StratifiedKFold-5-seed42",
        "n_folds": 5,
        "shuffle": True,
        "random_state": 42,
        "metric": "roc_auc",
    },
    "method": {
        "features": [
            "raw numeric + categorical (pandas category)",
            "exact-value frequency per column (train+test combined counts)",
            "digit features: int part + first decimal digit of 11 float cols; hundreds + last-2 digits of monthly_income",
            "nested out-of-fold target encoding (m=20) of every raw column exact value + 3 pairs (job_role x department, job_role x job_level, work_mode x department)",
        ],
        "models": [
            "logistic regression on standardized logit(TE) -> init_score for LGBM",
            "LGBM: 6 leaves, lr 0.03, early stop 100 on fold AUC",
            "XGB: depth 3, lr 0.05, early stop 100",
        ],
        "blend": "logit-space grid, weights step 0.05 over OOF AUC",
        "test_prediction": "fold-model averaging (no full-train refit; deviation from L1 refit noted)",
    },
    "expected_outcome": "OOF >= 0.8360 (vs R02 0.835279); LB expected OOF + ~0.0016",
    "gates": {
        "G1_preregistration": "PASS (this IR committed before run)",
        "G2_data_integrity": "PASS (validated in R01/R02)",
        "G3_validation_protocol": "PASS (same folds as R01/R02 and L1/L2)",
        "G4_evaluation_gates": "evaluation_gate vs BASELINE 0.835279 min_improvement 0.0",
        "G5_decision_trace": "record after LB",
        "G6_budget": "single run, ~15 min",
    },
}

out = PROJECT_ROOT / "ir" / "exp-r03-te-glm.json"
ir["content_hash"] = hashlib.sha256(
    json.dumps({k: v for k, v in ir.items() if k != "content_hash"},
               ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
).hexdigest()
rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
ir["code_revision"] = rev
out.write_text(json.dumps(ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("wrote", out.relative_to(REPO_ROOT), "content_hash", ir["content_hash"][:12])
