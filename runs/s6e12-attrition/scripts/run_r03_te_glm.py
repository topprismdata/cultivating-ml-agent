#!/usr/bin/env python3
"""R03: value-level nested TE + freq/digit features + GLM-start LGBM + XGB, logit blend.

Recipe from LIT:s6e12:ajuarez93-writeup (v3, OOF 0.83628) + LIT:s6e12:lucasbnas435-repo
(GLM-start LGBM + value TE, CV 0.83670). Same folds as R01/R02 (SKF5 seed42).

Nested TE: outer-val rows encoded from outer-train; outer-train rows encoded from
inner 5-fold maps (no row sees its own label); test rows encoded from outer-train.

Usage:
    python scripts/run_r03_te_glm.py [--smoke]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

from utils.logging_utils import get_logger  # noqa: E402
from pipeline.validate import evaluation_gate  # noqa: E402

RUN_NAME = "R03_te_glm"
RANDOM_STATE = 42
BASELINE_CV = 0.835279  # R02 LGBM raw
M_TE = 20
PAIRS = [("job_role", "department"), ("job_role", "job_level"), ("work_mode", "department")]

start_time = time.time()
log = get_logger(RUN_NAME)


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def load():
    log.section("Stage 1: Data")
    train = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "test.csv")
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "sample_submission.csv")
    y = (train["attrition"].astype(str).str.strip() == "Yes").astype(int).to_numpy()
    drop = ["id", "attrition"]
    num_cols = [c for c in train.columns if c not in drop and pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in train.columns if c not in drop and c not in num_cols]
    log.info(f"  train {train.shape} test {test.shape} num={len(num_cols)} cat={len(cat_cols)}")
    return train, test, sample_sub, y, num_cols, cat_cols


def base_frames(train, test, num_cols, cat_cols):
    """Raw + frequency + digit features (no target info => no leakage)."""
    n_tr = len(train)
    combined = pd.concat([train, test], axis=0, ignore_index=True)
    X = pd.DataFrame(index=combined.index)
    for c in num_cols:
        X[c] = combined[c].to_numpy(dtype=np.float32)
    for c in cat_cols:
        X[c] = pd.Categorical(combined[c].astype(str))
    for c in num_cols + cat_cols:
        vc = combined[c].astype(str).value_counts()
        X[f"f_{c}"] = combined[c].astype(str).map(vc).to_numpy(dtype=np.float32)
    for c in num_cols:
        v = combined[c].to_numpy(dtype=np.float64)
        if np.any(v != np.floor(v)):
            X[f"d_{c}_int"] = np.floor(v).astype(np.float32)
            X[f"d_{c}_dec1"] = np.round((v * 10) % 10).astype(np.int8)
    if "monthly_income" in combined.columns:
        v = combined["monthly_income"].to_numpy(dtype=np.float64)
        X["d_mi_hundreds"] = (np.floor(v / 100) % 10).astype(np.int8)
        X["d_mi_last2"] = (v % 100).astype(np.float32)
    log.info(f"  base features total={X.shape[1]}")
    return X.iloc[:n_tr].reset_index(drop=True), X.iloc[n_tr:].reset_index(drop=True)


def build_codes(train, test, y, num_cols, cat_cols):
    """Value codes over train+test for each TE column (raw cols + pairs)."""
    combined = pd.concat([train, test], axis=0, ignore_index=True)
    names, codes = [], []
    for c in num_cols + cat_cols:
        codes.append(pd.factorize(combined[c].astype(str), use_na_sentinel=False)[0].astype(np.int32))
        names.append(c)
    for a, b in PAIRS:
        if a in combined.columns and b in combined.columns:
            codes.append(pd.factorize(combined[a].astype(str) + "|" + combined[b].astype(str),
                                      use_na_sentinel=False)[0].astype(np.int32))
            names.append(f"{a}x{b}")
    log.info(f"  TE cols: {len(names)} (m={M_TE})")
    return codes, names


def te_encode(codes_j, map_rows, target_rows, y):
    """TE values for target_rows using counts/sums from map_rows only."""
    c = codes_j
    n_cat = int(c.max()) + 2
    cnt = np.bincount(c[map_rows], minlength=n_cat)
    sm = np.bincount(c[map_rows], weights=y[map_rows], minlength=n_cat)
    prior = y[map_rows].mean()
    return (sm[c[target_rows]] + M_TE * prior) / (cnt[c[target_rows]] + M_TE)


def build_te_block(codes, y, map_rows, target_rows):
    return np.column_stack([te_encode(c, map_rows, target_rows, y) for c in codes]).astype(np.float32)


def nested_te_train(codes, y, tr_idx):
    """Outer-train rows encoded from inner 5-fold maps within tr_idx."""
    from sklearn.model_selection import KFold
    te = np.zeros((len(tr_idx), len(codes)), dtype=np.float32)
    pos = np.arange(len(tr_idx))
    for a, b in KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(pos):
        rows_map, rows_te = tr_idx[a], tr_idx[b]
        te[b] = build_te_block(codes, y, rows_map, rows_te)
    return te


def run_fold(fold, tr_idx, va_idx, te_pos_rows, X_tr_all, X_te_all, codes, y):
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb
    import xgboost as xgb

    y_tr, y_va = y[tr_idx], y[va_idx]
    te_tr = nested_te_train(codes, y, tr_idx)              # inner-nested
    te_va = build_te_block(codes, y, tr_idx, va_idx)       # from outer-train
    te_te = build_te_block(codes, y, tr_idx, te_pos_rows)  # from outer-train

    mean = te_tr.mean(axis=0)
    std = te_tr.std(axis=0) + 1e-9
    Z = (te_tr - mean) / std
    lr = LogisticRegression(max_iter=300, C=1.0)
    lr.fit(Z, y_tr)
    lr_logit_tr = lr.decision_function(Z)
    lr_logit_va = lr.decision_function((te_va - mean) / std)
    lr_logit_te = lr.decision_function((te_te - mean) / std)
    auc_lr = roc_auc_score(y_va, lr_logit_va)

    dtr = lgb.Dataset(X_tr_all.iloc[tr_idx], y_tr, init_score=lr_logit_tr)
    dva = lgb.Dataset(X_tr_all.iloc[va_idx], y_va, reference=dtr, init_score=lr_logit_va)
    params = {"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 6,
              "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "num_threads": -1, "verbosity": -1, "seed": RANDOM_STATE}
    booster = lgb.train(params, dtr, num_boost_round=1200, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_lgb = expit(booster.predict(X_tr_all.iloc[va_idx], num_iteration=booster.best_iteration,
                                    raw_score=True) + lr_logit_va)
    auc_lgb = roc_auc_score(y_va, oof_lgb)
    test_lgb = expit(booster.predict(X_te_all, num_iteration=booster.best_iteration,
                                     raw_score=True) + lr_logit_te)

    Xx = {}
    for tag, dfr in (("tr", X_tr_all.iloc[tr_idx]), ("va", X_tr_all.iloc[va_idx]), ("te", X_te_all)):
        d = dfr.copy()
        for c in d.columns:
            if str(d[c].dtype) == "category":
                d[c] = d[c].cat.codes.astype(np.int32)
        Xx[tag] = d
    xe = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=1200,
                           early_stopping_rounds=100, eval_metric="auc",
                           tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    xe.fit(Xx["tr"], y_tr, eval_set=[(Xx["va"], y_va)], verbose=False)
    oof_xgb = xe.predict_proba(Xx["va"])[:, 1]
    auc_xgb = roc_auc_score(y_va, oof_xgb)
    test_xgb = xe.predict_proba(Xx["te"])[:, 1]

    log.info(f"  fold {fold}: lr={auc_lr:.6f} lgb={auc_lgb:.6f} xgb={auc_xgb:.6f} "
             f"lgb_iter={booster.best_iteration} ({time.time()-start_time:.0f}s)")
    return {"oof_lr": lr_logit_va, "oof_lgb": oof_lgb, "oof_xgb": oof_xgb,
            "test_lr": lr_logit_te, "test_lgb": test_lgb, "test_xgb": test_xgb,
            "aucs": (auc_lr, auc_lgb, auc_xgb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    train, test, sample_sub, y, num_cols, cat_cols = load()
    X_tr_all, X_te_all = base_frames(train, test, num_cols, cat_cols)
    codes, te_names = build_codes(train, test, y, num_cols, cat_cols)
    te_pos_rows = np.arange(len(y), len(y) + len(test))

    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                  .split(np.arange(len(y)), y))
    if args.smoke:
        splits = splits[:1]

    oof = {k: np.zeros(len(y)) for k in ("lr", "lgb", "xgb")}
    test_acc = {k: np.zeros(len(test)) for k in ("lr", "lgb", "xgb")}
    all_aucs = []
    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        r = run_fold(fold, tr_idx, va_idx, te_pos_rows, X_tr_all, X_te_all, codes, y)
        for k in ("lr", "lgb", "xgb"):
            oof[k][va_idx] = r[f"oof_{k}"]
            test_acc[k] += r[f"test_{k}"] / len(splits)
        all_aucs.append(r["aucs"])

    if args.smoke:
        va = splits[0][1]
        cv = {k: float(roc_auc_score(y[va], oof[k][va])) for k in oof}
        best, cv_blend = [0.0, 0.5, 0.5], float(roc_auc_score(
            y[va], 0.5 * oof["lgb"][va] + 0.5 * oof["xgb"][va]))
        cv_mean = float(np.mean([a[1] for a in all_aucs]))
        cv_std = float(np.std([a[1] for a in all_aucs]))
    else:
        cv = {k: float(roc_auc_score(y, oof[k])) for k in oof}
        best, cv_blend = None, -1.0
        z_lr, z_lgb, z_xgb = logit(oof["lr"]), logit(oof["lgb"]), logit(oof["xgb"])
        for wl in np.arange(0.0, 1.001, 0.1):
            for wg in np.arange(0.0, 1.001 - wl, 0.1):
                wx = round(1.0 - wl - wg, 2)
                a = float(roc_auc_score(y, wl * z_lr + wg * z_lgb + wx * z_xgb))
                if a > cv_blend:
                    cv_blend, best = a, [round(float(wl), 2), round(float(wg), 2), float(wx)]
        cv_mean = float(np.mean([a[1] for a in all_aucs]))
        cv_std = float(np.std([a[1] for a in all_aucs]))
    log.metric("CV_LGB_mean", round(cv_mean, 6)); log.metric("CV_LGB_std", round(cv_std, 6))
    for k, v in cv.items():
        log.metric(f"OOF_{k}", round(v, 6))
    log.metric("OOF_blend", round(cv_blend, 6))
    if best:
        log.info(f"  blend weights (lr,lgb,xgb)={best}")
    evaluation_gate(cv_blend, cv_std=cv_std, baseline_score=(None if args.smoke else BASELINE_CV),
                    metric_direction="maximize", min_improvement=0.0, max_cv_std_ratio=0.1)

    if args.smoke:
        test_blend = 0.5 * logit(test_acc["lgb"]) + 0.5 * logit(test_acc["xgb"])
    else:
        test_blend = best[0] * test_acc["lr"] + best[1] * logit(test_acc["lgb"]) + best[2] * logit(test_acc["xgb"])
    from scipy.special import expit
    pred = expit(test_blend)
    suffix = "_smoke" if args.smoke else ""
    sub = pd.DataFrame({"id": sample_sub["id"].to_numpy(), "attrition": np.clip(pred, 0.0, 1.0)})
    sub_path = PROJECT_ROOT / "outputs" / "submissions" / f"submission_r03_te_glm{suffix}.csv"
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(sub_path, index=False)
    oof_path = PROJECT_ROOT / "outputs" / "oof" / f"oof_R03{suffix}.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": train["id"], "y": y, "lr": oof["lr"], "lgb": oof["lgb"],
                  "xgb": oof["xgb"]}).to_csv(oof_path, index=False)
    metrics = {"run": RUN_NAME, "smoke": args.smoke, "n_folds": len(splits),
               "fold_aucs": [tuple(round(float(x), 6) for x in a) for a in all_aucs],
               "oof_lr": round(cv["lr"], 6), "oof_lgb": round(cv["lgb"], 6),
               "oof_xgb": round(cv["xgb"], 6), "oof_blend": round(float(cv_blend), 6),
               "blend_weights": best, "baseline_cv": BASELINE_CV,
               "te_m": M_TE, "te_cols": len(te_names),
               "elapsed_sec": round(time.time() - start_time, 1),
               "artifacts": {"submission": str(sub_path.relative_to(PROJECT_ROOT)),
                             "oof": str(oof_path.relative_to(PROJECT_ROOT))}}
    mpath = PROJECT_ROOT / "outputs" / "metrics" / f"metrics_R03{suffix}.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info(f"  wrote {sub_path.name}, {mpath.name} ({metrics['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
