#!/usr/bin/env python3
"""R02: LightGBM with native categorical features (KB-driven hypothesis HYP:s6e12:r02-lgbm).

Changes from R01:
  1. Model family: LightGBM (native categorical handling) vs sklearn HistGradientBoosting
  2. Higher capacity: up to 3000 trees, lr 0.03, 63 leaves, early stopping on fold val AUC

Validation: same stratified 5-fold (shuffle, random_state=42), ROC AUC.
Expected: CV improves over R01 baseline 0.835241 by +0.005..0.010.

Usage:
    python scripts/run_r02_lgbm.py [--smoke] [--no-mlflow]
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

RUN_NAME = "R02_lgbm"
RANDOM_STATE = 42
BASELINE_CV = 0.835241  # R01 HGB baseline (same protocol)
start_time = time.time()

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "n_estimators": 3000,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
}


def parse_args():
    p = argparse.ArgumentParser(description=RUN_NAME)
    p.add_argument("--smoke", action="store_true", help="2 folds, 200 trees")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--override", nargs="*", default=[])
    return p.parse_args()


def setup(args):
    cfg = load_config(config_path=PROJECT_ROOT / "config.yaml", cli_args=args.override)
    return cfg, get_logger(RUN_NAME)


def load_data(cfg, log):
    log.section("Stage 1: Data Loading")
    import pandas as pd
    train = pd.read_csv(PROJECT_ROOT / "data" / "raw" / cfg.data.train_file)
    test = pd.read_csv(PROJECT_ROOT / "data" / "raw" / cfg.data.test_file)
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "raw" / cfg.data.sample_submission)
    log.data_shape("train", train); log.data_shape("test", test); log.data_shape("sample_sub", sample_sub)
    validate_pipeline(train, test, cfg, stage="after_data_loading", target_col=cfg.data.target_col)
    y = (train[cfg.data.target_col].astype(str).str.strip() == "Yes").astype(int).to_numpy()
    return train, test, sample_sub, y


def build_features(train, test, y, cfg, log):
    log.section("Stage 2: Feature Engineering (raw features, native categoricals)")
    import pandas as pd
    drop = [cfg.data.id_col, cfg.data.target_col]
    num_cols = [c for c in train.columns
                if c not in drop and pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in train.columns if c not in drop and c not in num_cols]
    X_tr = train[num_cols + cat_cols].copy()
    X_te = test[num_cols + cat_cols].copy()
    for c in cat_cols:
        cats = pd.Index(sorted(set(train[c].astype(str)) | set(test[c].astype(str))))
        X_tr[c] = pd.Categorical(train[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(test[c].astype(str), categories=cats)
    feature_cols = num_cols + cat_cols
    validate_features(X_tr.assign(**{cfg.data.target_col: y}), feature_cols, stage="train_features")
    log.info(f"  numeric={len(num_cols)} categorical={len(cat_cols)} total={len(feature_cols)}")
    return X_tr, X_te, feature_cols, num_cols, cat_cols


def train_eval(X_tr, X_te, y, cfg, log, smoke=False):
    log.section("Stage 3: Model Training (LightGBM 5-fold)")
    import numpy as np
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    params = dict(PARAMS)
    n_folds = 2 if smoke else int(cfg.validation.n_folds)
    if smoke:
        params["n_estimators"] = 200
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y)); test_pred = np.zeros(X_te.shape[0])
    fold_scores, best_iters = [], []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr.iloc[tr_idx], y[tr_idx],
                  eval_set=[(X_tr.iloc[va_idx], y[va_idx])],
                  eval_metric="auc",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        va_pred = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
        oof[va_idx] = va_pred
        auc = float(roc_auc_score(y[va_idx], va_pred))
        fold_scores.append(auc); best_iters.append(int(model.best_iteration_ or params["n_estimators"]))
        log.metric(f"fold_{fold}_ROC_AUC", round(auc, 6))
        test_pred += model.predict_proba(X_te)[:, 1] / n_folds
        log.info(f"  fold {fold}/{n_folds} auc={auc:.6f} best_iter={best_iters[-1]} ({time.time()-start_time:.1f}s)")

    oof_auc = float(roc_auc_score(y, oof))
    cv_mean = float(np.mean(fold_scores)); cv_std = float(np.std(fold_scores))
    log.metric("CV_ROC_AUC_mean", round(cv_mean, 6)); log.metric("CV_ROC_AUC_std", round(cv_std, 6))
    log.metric("OOF_ROC_AUC", round(oof_auc, 6))
    evaluation_gate(cv_mean, cv_std=cv_std, baseline_score=(None if smoke else BASELINE_CV),
                    metric_direction="maximize", min_improvement=0.0, max_cv_std_ratio=0.1)
    return {"params": params, "n_folds": n_folds, "fold_auc": [round(s, 6) for s in fold_scores],
            "best_iters": best_iters, "cv_mean": round(cv_mean, 6), "cv_std": round(cv_std, 6),
            "oof_auc": round(oof_auc, 6), "oof": oof, "test_pred": test_pred}


def predict_and_submit(train, test, sample_sub, y, res, cfg, log, smoke=False):
    log.section("Stage 4: Prediction + Submission")
    import numpy as np
    import pandas as pd
    sub = pd.DataFrame({cfg.data.id_col: sample_sub[cfg.data.id_col].to_numpy(),
                        cfg.data.target_col: np.clip(res["test_pred"], 0.0, 1.0)})
    assert (sub[cfg.data.id_col].to_numpy() == sample_sub[cfg.data.id_col].to_numpy()).all()
    sub_path = get_submission_filename(RUN_NAME, PROJECT_ROOT / "outputs" / "submissions")
    if smoke:
        sub_path = sub_path.with_name(sub_path.stem + "_smoke" + sub_path.suffix)
    validate_and_save(sub, sample_sub, sub_path, check_nan=True, check_range=(0.0, 1.0))
    oof_path = PROJECT_ROOT / "outputs" / "oof" / f"oof_{RUN_NAME}{'_smoke' if smoke else ''}.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({cfg.data.id_col: train[cfg.data.id_col].to_numpy(), cfg.data.target_col: y,
                  "oof_pred": res["oof"]}).to_csv(oof_path, index=False)
    metrics = {"run": RUN_NAME, "competition": cfg.slug, "metric": "roc_auc",
               "metric_direction": "maximize", "smoke": smoke, "params": res["params"],
               "n_folds": res["n_folds"], "fold_auc": res["fold_auc"], "best_iters": res["best_iters"],
               "cv_mean": res["cv_mean"], "cv_std": res["cv_std"], "oof_auc": res["oof_auc"],
               "baseline_cv": BASELINE_CV, "train_rows": int(len(train)), "test_rows": int(len(test)),
               "elapsed_sec": round(time.time() - start_time, 1),
               "artifacts": {"submission": str(sub_path.relative_to(PROJECT_ROOT)),
                             "oof": str(oof_path.relative_to(PROJECT_ROOT))}}
    metrics_path = PROJECT_ROOT / "outputs" / "metrics" / f"metrics_{RUN_NAME}{'_smoke' if smoke else ''}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info(f"  wrote {sub_path.relative_to(PROJECT_ROOT)}, {metrics_path.relative_to(PROJECT_ROOT)}")
    return metrics


def main():
    args = parse_args()
    cfg, log = setup(args)
    log.section(f"{RUN_NAME} — LightGBM native categorical (smoke={args.smoke})")
    train, test, sample_sub, y = load_data(cfg, log)
    X_tr, X_te, feature_cols, num_cols, cat_cols = build_features(train, test, y, cfg, log)
    res = train_eval(X_tr, X_te, y, cfg, log, smoke=args.smoke)
    metrics = predict_and_submit(train, test, sample_sub, y, res, cfg, log, smoke=args.smoke)
    log.section("Summary")
    log.info(f"  CV ROC_AUC = {metrics['cv_mean']:.6f} +/- {metrics['cv_std']:.6f} (OOF {metrics['oof_auc']:.6f}); "
             f"baseline {BASELINE_CV:.6f}; delta {metrics['cv_mean']-BASELINE_CV:+.6f}; elapsed {metrics['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
