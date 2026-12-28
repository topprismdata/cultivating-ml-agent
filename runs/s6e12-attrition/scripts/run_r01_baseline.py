#!/usr/bin/env python3
"""R01: no-feature-engineering baseline for Kaggle Playground S6E12.

Changes from R00 (none): first experiment establishes the floor.
Validation: stratified 5-fold CV, ROC AUC, random_state=42.
Expected improvement: n/a — this is the floor score (constant-prior AUC 0.5).

Usage:
    python scripts/run_r01_baseline.py --smoke
    python scripts/run_r01_baseline.py --no-mlflow --override training.n_folds=5
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

from config import load_config  # noqa: E402
from pipeline.validate import validate_pipeline, validate_features, evaluation_gate  # noqa: E402
from utils.logging_utils import get_logger  # noqa: E402
from utils.submission import validate_and_save, get_submission_filename  # noqa: E402

RUN_NAME = "R01_baseline"
RANDOM_STATE = 42
start_time = time.time()


def parse_args():
    parser = argparse.ArgumentParser(description=RUN_NAME)
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 1 fold, 50 boosting iterations")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="Skip MLflow logging (no MLflow in this environment)")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Override config: key=value pairs")
    return parser.parse_args()


# ===========================================================================
# Stage 0: Configuration
# ===========================================================================
def setup(args):
    cfg = load_config(config_path=PROJECT_ROOT / "config.yaml", cli_args=args.override)
    log = get_logger(RUN_NAME)
    return cfg, log


# ===========================================================================
# Stage 1: Data Loading
# ===========================================================================
def load_data(cfg, log):
    log.section("Stage 1: Data Loading")
    import numpy as np
    import pandas as pd

    np.random.seed(RANDOM_STATE)
    data_dir = PROJECT_ROOT / "data" / "raw"
    train = pd.read_csv(data_dir / cfg.data.train_file)
    test = pd.read_csv(data_dir / cfg.data.test_file)
    sample_sub = pd.read_csv(data_dir / cfg.data.sample_submission)

    log.data_shape("train", train)
    log.data_shape("test", test)
    log.data_shape("sample_sub", sample_sub)

    validate_pipeline(train, test, cfg, stage="after_data_loading",
                      target_col=cfg.data.target_col)

    y = (train[cfg.data.target_col].astype(str).str.strip() == "Yes").astype(int).to_numpy()
    log.info(f"  positive rate (attrition == 'Yes'): {y.mean():.6f}")
    return train, test, sample_sub, y


# ===========================================================================
# Stage 2: Feature Engineering (raw baseline: numeric as-is, one-hot categoricals)
# ===========================================================================
def engineer_features(train, test, y, cfg, log):
    log.section("Stage 2: Feature Engineering (raw features only)")
    import pandas as pd

    drop = [cfg.data.id_col, cfg.data.target_col]
    num_cols = [c for c in train.columns
                if c not in drop and pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in train.columns if c not in drop and c not in num_cols]
    log.info(f"  numeric={len(num_cols)} categorical={len(cat_cols)}: {cat_cols}")

    X_tr = pd.get_dummies(train[num_cols + cat_cols], columns=cat_cols, dtype=float)
    X_te = pd.get_dummies(test[num_cols + cat_cols], columns=cat_cols, dtype=float)
    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0.0)

    feature_cols = list(X_tr.columns)
    validate_pipeline(train, test, cfg, stage="after_feature_engineering",
                      target_col=cfg.data.target_col)
    # validate_features takes a DataFrame + column list
    tr_check = X_tr.assign(**{cfg.data.target_col: y})
    validate_features(tr_check, feature_cols, stage="train_features")
    log.info(f"  feature count after one-hot: {len(feature_cols)}")
    return X_tr.to_numpy(dtype=float), X_te.to_numpy(dtype=float), feature_cols


# ===========================================================================
# Stage 3: Model Training (stratified K-fold)
# ===========================================================================
def train_eval(X_tr, X_te, y, feature_cols, cfg, log, smoke=False):
    log.section("Stage 3: Model Training")
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    raw_cfg = __import__("yaml").safe_load(
        (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")).get("r01", {})
    params = {
        "max_iter": 50 if smoke else int(raw_cfg.get("max_iter", 300)),
        "learning_rate": float(raw_cfg.get("learning_rate", 0.06)),
        "max_leaf_nodes": int(raw_cfg.get("max_leaf_nodes", 31)),
        "min_samples_leaf": int(raw_cfg.get("min_samples_leaf", 50)),
        "l2_regularization": float(raw_cfg.get("l2_regularization", 1.0)),
        "early_stopping": False,
        "random_state": RANDOM_STATE,
    }
    n_folds = 2 if smoke else int(cfg.validation.n_folds)  # StratifiedKFold requires >= 2
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    oof = np.zeros(len(y), dtype=float)
    test_pred = np.zeros(X_te.shape[0], dtype=float)
    fold_scores = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        model = HistGradientBoostingClassifier(**params)
        model.fit(X_tr[tr_idx], y[tr_idx])
        va_pred = model.predict_proba(X_tr[va_idx])[:, 1]
        oof[va_idx] = va_pred
        auc = float(roc_auc_score(y[va_idx], va_pred))
        fold_scores.append(auc)
        log.metric(f"fold_{fold}_ROC_AUC", round(auc, 6))
        test_pred += model.predict_proba(X_te)[:, 1] / n_folds
        log.info(f"  fold {fold}/{n_folds} done ({time.time() - start_time:.1f}s elapsed)")

    oof_auc = float(roc_auc_score(y, oof))
    cv_mean = float(np.mean(fold_scores))
    cv_std = float(np.std(fold_scores))
    log.metric("CV_ROC_AUC_mean", round(cv_mean, 6))
    log.metric("CV_ROC_AUC_std", round(cv_std, 6))
    log.metric("OOF_ROC_AUC", round(oof_auc, 6))

    evaluation_gate(
        cv_mean,
        cv_std=cv_std,
        baseline_score=0.5,
        metric_direction="maximize",
        min_improvement=0.0,
        max_cv_std_ratio=0.1,
    )
    return {
        "params": params,
        "n_folds": n_folds,
        "fold_auc": [round(s, 6) for s in fold_scores],
        "cv_mean": round(cv_mean, 6),
        "cv_std": round(cv_std, 6),
        "oof_auc": round(oof_auc, 6),
        "oof": oof,
        "test_pred": test_pred,
        "feature_count": len(feature_cols),
    }


# ===========================================================================
# Stage 4: Prediction + Submission
# ===========================================================================
def predict_and_submit(train, test, sample_sub, y, res, cfg, log, smoke=False):
    log.section("Stage 4: Prediction + Submission")
    import numpy as np
    import pandas as pd

    sub = pd.DataFrame({cfg.data.id_col: sample_sub[cfg.data.id_col].to_numpy(),
                        cfg.data.target_col: np.clip(res["test_pred"], 0.0, 1.0)})
    assert (sub[cfg.data.id_col].to_numpy() == sample_sub[cfg.data.id_col].to_numpy()).all()

    suffix = "_smoke" if smoke else ""
    sub_path = get_submission_filename(RUN_NAME, PROJECT_ROOT / "outputs" / "submissions")
    if smoke:
        sub_path = sub_path.with_name(sub_path.stem + "_smoke" + sub_path.suffix)
    validate_and_save(sub, sample_sub, sub_path, check_nan=True, check_range=(0.0, 1.0))

    oof_path = PROJECT_ROOT / "outputs" / "oof" / f"oof_{RUN_NAME}{suffix}.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({cfg.data.id_col: train[cfg.data.id_col].to_numpy(),
                  cfg.data.target_col: y,
                  "oof_pred": res["oof"]}).to_csv(oof_path, index=False)

    metrics = {
        "run": RUN_NAME,
        "competition": cfg.slug,
        "metric": "roc_auc",
        "metric_direction": "maximize",
        "smoke": smoke,
        "params": res["params"],
        "n_folds": res["n_folds"],
        "fold_auc": res["fold_auc"],
        "cv_mean": res["cv_mean"],
        "cv_std": res["cv_std"],
        "oof_auc": res["oof_auc"],
        "feature_count": res["feature_count"],
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "elapsed_sec": round(time.time() - start_time, 1),
        "artifacts": {"submission": str(sub_path.relative_to(PROJECT_ROOT)),
                      "oof": str(oof_path.relative_to(PROJECT_ROOT))},
    }
    metrics_path = PROJECT_ROOT / "outputs" / "metrics" / f"metrics_{RUN_NAME}{suffix}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    log.info(f"  wrote {sub_path.relative_to(PROJECT_ROOT)}, {oof_path.relative_to(PROJECT_ROOT)}, "
             f"{metrics_path.relative_to(PROJECT_ROOT)}")
    return metrics, metrics_path


def main():
    args = parse_args()
    cfg, log = setup(args)
    log.section(f"{RUN_NAME} — Playground S6E12 (smoke={args.smoke})")
    train, test, sample_sub, y = load_data(cfg, log)
    X_tr, X_te, feature_cols = engineer_features(train, test, y, cfg, log)
    res = train_eval(X_tr, X_te, y, feature_cols, cfg, log, smoke=args.smoke)
    metrics, metrics_path = predict_and_submit(train, test, sample_sub, y, res, cfg, log,
                                               smoke=args.smoke)
    log.section("Summary")
    log.info(f"  CV ROC_AUC = {metrics['cv_mean']:.6f} +/- {metrics['cv_std']:.6f} "
             f"(OOF {metrics['oof_auc']:.6f}); elapsed {metrics['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
