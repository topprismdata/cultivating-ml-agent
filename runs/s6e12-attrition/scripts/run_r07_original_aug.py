#!/usr/bin/env python3
"""R07: original-data augmentation — R02 config + original HR rows (sample_weight w_orig).
Protocol: folds/OOF stay on the 699,689 synthetic train rows (strictly comparable to R02
0.835279); original 5,000 rows enter outer-train fit only, never validation/early-stop.
Preregistration: ir/plan_r07_original_aug.md (H-R07-a/b, kill: OOF < 0.834279).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

from utils.logging_utils import get_logger  # noqa: E402

RUN_NAME = "R07_original_aug"
RANDOM_STATE = 42
R02_OOF = 0.835279
KILL_FLOOR = 0.834279
ORIG_PATH = PROJECT_ROOT / "data" / "original" / "employee_attrition_hr_2026.csv"
BANK_STACK_OOF = PROJECT_ROOT / "outputs" / "oof" / "oof_R04_stack.csv"

start_time = time.time()
log = get_logger(RUN_NAME)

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


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def load_orig():
    orig = pd.read_csv(ORIG_PATH)
    orig = orig.rename(columns={"employee_id": "id"}).drop(columns=["id"], errors="ignore")
    assert set(orig.columns) == set(pd.read_csv(PROJECT_ROOT / "data" / "raw" / "train.csv", nrows=0).columns) - {"id"}, \
        "original schema drift vs train"
    return orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from scipy.stats import spearmanr

    train = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "test.csv")
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "sample_submission.csv")
    orig = load_orig()
    y = (train["attrition"].astype(str).str.strip() == "Yes").astype(int).to_numpy()
    y_orig = (orig["attrition"].astype(str).str.strip() == "Yes").astype(int).to_numpy()
    log.info(f"  train={train.shape} test={test.shape} orig={orig.shape} "
             f"orig_rate={y_orig.mean():.4f}")

    drop = ["id", "attrition"]
    num_cols = [c for c in train.columns if c not in drop and pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in train.columns if c not in drop and c not in num_cols]

    def feats(df):
        X = df[num_cols + cat_cols].copy()
        for c in cat_cols:
            cats = pd.Index(sorted(set(train[c].astype(str)) | set(test[c].astype(str)) | set(orig[c].astype(str))))
            X[c] = pd.Categorical(df[c].astype(str), categories=cats)
        return X

    X_tr, X_te, X_or = feats(train), feats(test), feats(orig)

    n_folds = 2 if args.smoke else 5
    arms = [1.0] if args.smoke else [1.0, 5.0]
    results = {}
    for w in arms:
        log.section(f"Arm w_orig={w}")
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
        oof = np.zeros(len(y))
        test_pred = np.zeros(X_te.shape[0])
        fold_scores, best_iters = [], []
        params = dict(PARAMS)
        if args.smoke:
            params["n_estimators"] = 200
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
            X_fit = pd.concat([X_tr.iloc[tr_idx], X_or], ignore_index=True)
            y_fit = np.concatenate([y[tr_idx], y_orig])
            w_fit = np.concatenate([np.ones(len(tr_idx)), np.full(len(y_orig), w)])
            model = lgb.LGBMClassifier(**params)
            model.fit(X_fit, y_fit, sample_weight=w_fit,
                      eval_set=[(X_tr.iloc[va_idx], y[va_idx])],
                      eval_metric="auc",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
            va_pred = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
            oof[va_idx] = va_pred
            auc = float(roc_auc_score(y[va_idx], va_pred))
            fold_scores.append(auc)
            best_iters.append(int(model.best_iteration_ or params["n_estimators"]))
            log.metric(f"w{w}_fold{fold}_AUC", round(auc, 6))
            test_pred += model.predict_proba(X_te)[:, 1] / n_folds
            log.info(f"  fold {fold}/{n_folds} auc={auc:.6f} best_iter={best_iters[-1]} ({time.time()-start_time:.1f}s)")
        oof_auc = float(roc_auc_score(y, oof))
        delta = oof_auc - R02_OOF
        log.metric(f"w{w}_OOF", round(oof_auc, 6))
        log.metric(f"w{w}_delta_vs_R02", round(delta, 6))
        log.metric(f"w{w}_fold_std", round(float(np.std(fold_scores)), 6))
        results[w] = {"oof": oof, "test": test_pred, "auc": oof_auc, "delta": delta,
                      "fold_scores": fold_scores, "best_iters": best_iters}

    # H-R07-b: decorrelation probe on best arm (not killed, exploratory)
    bank = pd.read_csv(BANK_STACK_OOF)
    bank_logit = bank["stack"].to_numpy() if "stack" in bank.columns else bank.iloc[:, -1].to_numpy()
    best_w = max(results, key=lambda w: results[w]["auc"])
    best = results[best_w]
    rho = float(spearmanr(bank_logit, logit(best["test"] + 1e-9)).statistic) if False else None
    # rho on OOF side (train rows) vs bank stack OOF
    rho = float(spearmanr(bank_logit, logit(best["oof"])).statistic)
    log.metric("BEST_W", best_w)
    log.metric("RHO_VS_BANK_OOF", round(rho, 4))

    kills = {"H_a_below_floor": any(r["auc"] < KILL_FLOOR for r in results.values()),
             "best_delta": round(best["delta"], 6)}
    log.metric("KILL_FLAGS", kills)

    suffix = "_smoke" if args.smoke else ""
    oof_path = PROJECT_ROOT / "outputs" / "oof" / f"oof_R07{suffix}.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    rows = {"id": train["id"].to_numpy(), "y": y}
    for w in arms:
        rows[f"oof_w{w}"] = results[w]["oof"]
    pd.DataFrame(rows).to_csv(oof_path, index=False)

    sub_paths = {}
    if not args.smoke and best["delta"] >= 0.002:
        p = PROJECT_ROOT / "outputs" / "submissions" / f"submission_r07_orig_w{best_w}.csv"
        pd.DataFrame({"id": sample_sub["id"].to_numpy(),
                      "attrition": np.clip(best["test"], 0.0, 1.0)}).to_csv(p, index=False)
        sub_paths[f"w{best_w}"] = str(p.relative_to(PROJECT_ROOT))

    metrics = {"run": RUN_NAME, "smoke": args.smoke, "arms": arms,
               "oof_by_arm": {str(w): round(r["auc"], 6) for w, r in results.items()},
               "delta_by_arm": {str(w): round(r["delta"], 6) for w, r in results.items()},
               "fold_std_by_arm": {str(w): round(float(np.std(r["fold_scores"])), 6) for w, r in results.items()},
               "best_w": best_w, "rho_vs_bank_oof": round(rho, 4),
               "kill_flags": kills, "r02_ref": R02_OOF,
               "elapsed_sec": round(time.time() - start_time, 1),
               "artifacts": {"oof": str(oof_path.relative_to(PROJECT_ROOT)), "submissions": sub_paths}}
    mpath = PROJECT_ROOT / "outputs" / "metrics" / f"metrics_R07{suffix}.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info(f"  wrote {mpath.name} ({metrics['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
