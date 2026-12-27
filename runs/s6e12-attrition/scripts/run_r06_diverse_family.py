#!/usr/bin/env python3
"""R06: self-family diversity — reuses R03's verified data/TE pipeline via import;
trains GLM-start + lgb/xgb/cb over 3 seeds, self nested-LR stack, decorrelation vs
bank stack (oof_R04), low-DOF blend. Preregistration: ir/plan_r06_diverse_family.md
(ART:s6e12:r06-prereg frozen; H-R06-a/b/c with kill criteria enforced in-script).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from utils.logging_utils import get_logger  # noqa: E402
import run_r03_te_glm as r03  # verified: load, base_frames, build_codes, te_encode, build_te_block

RUN_NAME = "R06_diverse_family"
SEEDS = [42, 7, 2026]
MEMBERS = ("lr", "lgb", "xgb", "cb")
BANK_STACK_OOF = PROJECT_ROOT / "outputs" / "oof" / "oof_R04_stack.csv"
BANK_STACK_SUB = PROJECT_ROOT / "outputs" / "submissions" / "submission_r04_stack.csv"

start_time = time.time()
log = get_logger(RUN_NAME)


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def nested_te_train_seed(codes, y, tr_idx, seed):
    """R03's nested TE with seed-varying inner folds (diversity knob)."""
    from sklearn.model_selection import KFold
    te = np.zeros((len(tr_idx), len(codes)), dtype=np.float32)
    pos = np.arange(len(tr_idx))
    for a, b in KFold(n_splits=5, shuffle=True, random_state=seed).split(pos):
        te[b] = r03.build_te_block(codes, y, tr_idx[a], tr_idx[b])
    return te


def catcode(dfr):
    d = dfr.copy()
    for c in d.columns:
        if str(d[c].dtype) == "category":
            d[c] = d[c].cat.codes.astype(np.int32)
    return d


def fold_models(fold, tr_idx, va_idx, te_pos_rows, X_tr_all, X_te_all, codes, y, seed):
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier

    y_tr, y_va = y[tr_idx], y[va_idx]
    te_tr = nested_te_train_seed(codes, y, tr_idx, seed)
    te_va = r03.build_te_block(codes, y, tr_idx, va_idx)
    te_te = r03.build_te_block(codes, y, tr_idx, te_pos_rows)

    mean, std = te_tr.mean(axis=0), te_tr.std(axis=0) + 1e-9
    Z = (te_tr - mean) / std
    lr = LogisticRegression(max_iter=300, C=1.0).fit(Z, y_tr)
    lr_logit_tr = lr.decision_function(Z)
    lr_logit_va = lr.decision_function((te_va - mean) / std)
    lr_logit_te = lr.decision_function((te_te - mean) / std)
    auc_lr = roc_auc_score(y_va, expit(lr_logit_va))

    dtr = lgb.Dataset(X_tr_all.iloc[tr_idx], y_tr, init_score=lr_logit_tr)
    dva = lgb.Dataset(X_tr_all.iloc[va_idx], y_va, reference=dtr, init_score=lr_logit_va)
    ff = round(0.7 + 0.1 * (SEEDS.index(seed) / 2), 2)
    params = {"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 6,
              "min_data_in_leaf": 50, "feature_fraction": ff, "bagging_fraction": 0.8,
              "bagging_freq": 1, "num_threads": -1, "verbosity": -1, "seed": seed}
    booster = lgb.train(params, dtr, num_boost_round=1200, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_lgb = expit(booster.predict(X_tr_all.iloc[va_idx], num_iteration=booster.best_iteration,
                                    raw_score=True) + lr_logit_va)
    test_lgb = expit(booster.predict(X_te_all, num_iteration=booster.best_iteration,
                                     raw_score=True) + lr_logit_te)
    auc_lgb = roc_auc_score(y_va, oof_lgb)

    Xx = {"tr": catcode(X_tr_all.iloc[tr_idx]), "va": catcode(X_tr_all.iloc[va_idx]), "te": catcode(X_te_all)}
    xe = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=1200,
                           early_stopping_rounds=100, eval_metric="auc",
                           tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    xe.fit(Xx["tr"], y_tr, eval_set=[(Xx["va"], y_va)], verbose=False)
    oof_xgb = xe.predict_proba(Xx["va"])[:, 1]
    test_xgb = xe.predict_proba(Xx["te"])[:, 1]
    auc_xgb = roc_auc_score(y_va, oof_xgb)

    cb = CatBoostClassifier(iterations=900, learning_rate=0.06, depth=5, l2_leaf_reg=6.0,
                            random_seed=seed, od_type="Iter", od_wait=100, verbose=0,
                            allow_writing_files=False, thread_count=-1)
    cb.fit(Xx["tr"], y_tr, eval_set=(Xx["va"], y_va))
    oof_cb = cb.predict_proba(Xx["va"])[:, 1]
    test_cb = cb.predict_proba(Xx["te"])[:, 1]
    auc_cb = roc_auc_score(y_va, oof_cb)

    log.info(f"  s{seed} fold {fold}: lr={auc_lr:.6f} lgb={auc_lgb:.6f} xgb={auc_xgb:.6f} "
             f"cb={auc_cb:.6f} lgb_iter={booster.best_iteration} ({time.time()-start_time:.0f}s)")
    return {"lr": (lr_logit_va, lr_logit_te, auc_lr), "lgb": (oof_lgb, test_lgb, auc_lgb),
            "xgb": (oof_xgb, test_xgb, auc_xgb), "cb": (oof_cb, test_cb, auc_cb)}


def self_stack(members_oof, y, members_test):
    """5-fold nested LR over member logits -> self-stack oof (logit) + test proba."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    Z = np.column_stack([logit(m) for m in members_oof])
    Zt = np.column_stack([logit(m) for m in members_test])
    oof = np.zeros(len(y))
    test_acc = np.zeros(Zt.shape[0])
    for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Z, y):
        lr = LogisticRegression(max_iter=500, C=1.0).fit(Z[tr], y[tr])
        oof[va] = lr.decision_function(Z[va])
        test_acc += lr.predict_proba(Zt)[:, 1] / 5
    return oof, test_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    train, test, sample_sub, y, num_cols, cat_cols = r03.load()
    X_tr_all, X_te_all = r03.base_frames(train, test, num_cols, cat_cols)
    codes, te_names = r03.build_codes(train, test, y, num_cols, cat_cols)
    te_pos_rows = np.arange(len(y), len(y) + len(test))

    from scipy.special import expit
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(len(y)), y))
    seeds = SEEDS[:1] if args.smoke else SEEDS
    if args.smoke:
        splits = splits[:1]

    members = {k: {s: {"oof": np.zeros(len(y)), "test": np.zeros(len(test))} for s in seeds}
               for k in MEMBERS}
    for seed in seeds:
        log.section(f"Seed {seed}")
        for fold, (tr_idx, va_idx) in enumerate(splits, 1):
            r = fold_models(fold, tr_idx, va_idx, te_pos_rows, X_tr_all, X_te_all, codes, y, seed)
            for k, (o, t, _a) in r.items():
                members[k][seed]["oof"][va_idx] = o
                members[k][seed]["test"] += t / len(splits)

    # H-R06-a: per-model per-seed OOF AUC (lr -> proba)
    auc_tbl = {}
    for k in MEMBERS:
        aucs = []
        for s in seeds:
            m = members[k][s]["oof"]
            if k == "lr":
                m = expit(m)
                members[k][s]["oof"] = m
            aucs.append(float(roc_auc_score(y, m)))
        auc_tbl[k] = aucs
        log.metric(f"OOF_{k}_seeds", [round(a, 6) for a in aucs])
        log.metric(f"OOF_{k}_mean", round(float(np.mean(aucs)), 6))
        log.metric(f"OOF_{k}_std", round(float(np.std(aucs)), 6))

    # self-stack: per-seed nested LR then logit-average across seeds
    stack_oofs, stack_tests = [], []
    for s in seeds:
        o, t = self_stack([members[k][s]["oof"] for k in MEMBERS], y,
                          [members[k][s]["test"] for k in MEMBERS])
        stack_oofs.append(o)
        stack_tests.append(t)
    self_oof = expit(np.mean([logit(o) for o in stack_oofs], axis=0))
    self_test = expit(np.mean([logit(np.clip(t, 1e-6, 1 - 1e-6)) for t in stack_tests], axis=0))
    self_auc = float(roc_auc_score(y, self_oof))
    log.metric("SELF_STACK_OOF", round(self_auc, 6))

    # H-R06-b: decorrelation vs bank stack (fold/row alignment asserted)
    bank = pd.read_csv(BANK_STACK_OOF)
    assert len(bank) == len(y), f"bank stack rows {len(bank)} != train {len(y)}"
    bank_oof = bank["stack_pred"].to_numpy() if "stack_pred" in bank.columns else bank.iloc[:, -1].to_numpy()
    from scipy.stats import spearmanr
    rho = float(spearmanr(logit(bank_oof), logit(self_oof)).statistic)
    log.metric("SPEARMAN_SELF_VS_BANK", round(rho, 4))
    bank_auc = float(roc_auc_score(y, bank_oof))
    log.metric("BANK_STACK_OOF", round(bank_auc, 6))

    # H-R06-c: low-DOF blend grid (w*bank + (1-w)*self, logit space)
    zb, zs = logit(bank_oof), logit(self_oof)
    grid = {w: float(roc_auc_score(y, w * zb + (1 - w) * zs)) for w in (0.80, 0.85, 0.90, 0.95, 1.00)}
    best_w = max(grid, key=grid.get)
    for w, a in grid.items():
        log.metric(f"BLEND_w{w}", round(a, 6))
    log.metric("BEST_W", best_w)

    kills = {
        "H_a_model_below_08330": any(min(v) < 0.8330 for v in auc_tbl.values()),
        "H_b_rho_above_0995": rho > 0.995,
        "H_c_blend_below_bank_minus_0002": grid[best_w] < bank_auc - 0.0002,
    }
    log.metric("KILL_FLAGS", {k: bool(v) for k, v in kills.items()})

    suffix = "_smoke" if args.smoke else ""
    bank_sub = pd.read_csv(BANK_STACK_SUB)["attrition"].to_numpy()
    subs = {"self_stack": self_test,
            "blend_best": expit(best_w * logit(bank_sub) + (1 - best_w) * logit(self_test))}
    sub_paths = {}
    for name, pred in subs.items():
        p = PROJECT_ROOT / "outputs" / "submissions" / f"submission_r06_{name}{suffix}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": sample_sub["id"].to_numpy(), "attrition": np.clip(pred, 0.0, 1.0)}).to_csv(p, index=False)
        sub_paths[name] = str(p.relative_to(PROJECT_ROOT))
    oof_rows = {"id": train["id"].to_numpy(), "y": y}
    for k in MEMBERS:
        for s in seeds:
            oof_rows[f"{k}_s{s}"] = members[k][s]["oof"]
    oof_rows["self_stack"] = self_oof
    oof_path = PROJECT_ROOT / "outputs" / "oof" / f"oof_R06{suffix}.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oof_rows).to_csv(oof_path, index=False)
    metrics = {"run": RUN_NAME, "smoke": args.smoke, "seeds": seeds,
               "auc_table": {k: [round(a, 6) for a in v] for k, v in auc_tbl.items()},
               "self_stack_oof": round(self_auc, 6), "bank_stack_oof": round(bank_auc, 6),
               "spearman_self_vs_bank": round(rho, 4),
               "blend_grid": {str(k): round(v, 6) for k, v in grid.items()},
               "best_w": best_w, "kill_flags": {k: bool(v) for k, v in kills.items()},
               "te_cols": len(te_names), "elapsed_sec": round(time.time() - start_time, 1),
               "artifacts": {"submissions": sub_paths, "oof": str(oof_path.relative_to(PROJECT_ROOT))}}
    mpath = PROJECT_ROOT / "outputs" / "metrics" / f"metrics_R06{suffix}.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info(f"  wrote {mpath.name} ({metrics['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
