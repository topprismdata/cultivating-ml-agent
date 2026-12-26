#!/usr/bin/env python3
"""Signal-focused EDA for S6E12: feature-target association report.

Writes outputs/metrics/eda_signal_report.json (separate from the frozen
eda_report.json) — evidence artifact for kb claims about dataset signals.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUT = PROJECT_ROOT / "outputs" / "metrics" / "eda_signal_report.json"


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = (train["attrition"].astype(str).str.strip() == "Yes").astype(int)
    feat_cols = [c for c in train.columns if c not in ("id", "attrition")]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]

    corr = {c: round(float(train[c].corr(y)), 4) for c in num_cols}
    corr_sorted = dict(sorted(corr.items(), key=lambda kv: -abs(kv[1])))
    cat_rates = {
        c: {str(k): round(float(v), 4)
            for k, v in train.groupby(c)["attrition"].apply(lambda s: (s == "Yes").mean()).items()}
        for c in cat_cols
    }
    cat_spread = {c: round(max(v.values()) - min(v.values()), 4) for c, v in cat_rates.items()}

    # train/test distribution drift: abs mean diff on numeric / total-variation on categorical
    num_drift = {c: round(float(abs(train[c].mean() - test[c].mean()) / (train[c].std() or 1.0)), 4)
                 for c in num_cols}
    cat_drift = {}
    for c in cat_cols:
        pt = train[c].value_counts(normalize=True)
        pe = test[c].value_counts(normalize=True)
        keys = sorted(set(pt.index) | set(pe.index))
        cat_drift[c] = round(float(0.5 * sum(abs(pt.get(k, 0) - pe.get(k, 0)) for k in keys)), 4)

    # exact duplicate feature rows (excluding id/target)
    tr_dup = int(train.duplicated(subset=feat_cols).sum())
    te_dup = int(test.duplicated(subset=feat_cols).sum())
    merged = train[feat_cols].assign(_y=y.values).merge(
        test[feat_cols].drop_duplicates(), on=feat_cols, how="inner")
    overlap = int(len(merged))

    report = {
        "competition": "playground-series-s6e12",
        "target_positive_rate": round(float(y.mean()), 6),
        "numeric_corr_with_target": corr_sorted,
        "categorical_target_rates": cat_rates,
        "categorical_target_rate_spread": dict(sorted(cat_spread.items(), key=lambda kv: -kv[1])),
        "numeric_drift_z": dict(sorted(num_drift.items(), key=lambda kv: -kv[1])),
        "categorical_tv_drift": dict(sorted(cat_drift.items(), key=lambda kv: -kv[1])),
        "duplicate_feature_rows": {"train": tr_dup, "test": te_dup},
        "train_test_feature_row_overlap": overlap,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("top numeric corr:", list(corr_sorted.items())[:8])
    print("cat spread:", report["categorical_target_rate_spread"])
    print("max numeric drift z:", list(report["numeric_drift_z"].items())[:3])
    print("cat drift:", report["categorical_tv_drift"])
    print("dups/overlap:", report["duplicate_feature_rows"], overlap)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
