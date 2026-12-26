#!/usr/bin/env python3
"""EDA for Kaggle Playground S6E12 — Predicting Employee Attrition.

Outputs a machine-readable report to outputs/metrics/eda_report.json and prints
a human summary. No modelling here; fact gathering only.
"""
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUT = PROJECT_ROOT / "outputs" / "metrics" / "eda_report.json"
TARGET = "attrition"
ID = "id"


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")

    num_cols = [c for c in train.columns
                if c not in (TARGET, ID) and pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in train.columns if c not in num_cols + [TARGET, ID]]
    target_counts = {str(k): int(v) for k, v in train[TARGET].value_counts().to_dict().items()}
    assert set(target_counts) <= {"Yes", "No"}, target_counts
    target_rate = target_counts.get("Yes", 0) / len(train)

    report = {
        "competition": "playground-series-s6e12",
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "sample_submission_shape": list(sample.shape),
        "sample_submission_columns": list(sample.columns),
        "target_col": TARGET,
        "id_col": ID,
        "target_counts": target_counts,
        "target_positive_label": "Yes",
        "target_positive_rate": round(target_rate, 6),
        "n_numeric_features": len(num_cols),
        "n_categorical_features": len(cat_cols),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "categorical_cardinality": {c: int(train[c].nunique()) for c in cat_cols},
        "missing": {
            "train": {c: int(v) for c, v in train.isnull().sum().items() if v > 0},
            "test": {c: int(v) for c, v in test.isnull().sum().items() if v > 0},
        },
        "id_ranges": {"train": [int(train[ID].min()), int(train[ID].max())],
                      "test": [int(test[ID].min()), int(test[ID].max())]},
        "duplicate_ids": {
            "train": int(train[ID].duplicated().sum()),
            "test": int(test[ID].duplicated().sum()),
        },
        "train_equals_test_ids": int(len(set(train[ID]) & set(test[ID]))),
        "numeric_describe": {
            c: {k: round(float(v), 4) for k, v in train[c].describe().items()}
            for c in num_cols
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"train {train.shape} | test {test.shape} | sample {sample.shape}")
    print(f"target {TARGET}: counts={target_counts} positive_rate={target_rate:.4f}")
    print(f"numeric={len(num_cols)} categorical={len(cat_cols)}")
    print("categorical cardinality:", report["categorical_cardinality"])
    print("missing train:", report["missing"]["train"], "test:", report["missing"]["test"])
    print("duplicate ids:", report["duplicate_ids"], "train/test id overlap:", report["train_equals_test_ids"])
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
