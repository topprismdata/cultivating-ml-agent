#!/usr/bin/env python3
"""Populate the S6E12 project ontology + knowledge base into the kb ledger.

Registers: DatasetSnapshots (train/test), FeatureSet raw-68, LearningResource
(original dataset notes), 8 applicable Skills, new ART artifacts (signal EDA,
ontology doc, original-dataset doc), 2 data-property Claims (+SUPPORTED) and
their relations. Run from repo root:
    python runs/s6e12-attrition/scripts/record_kb_ontology.py
"""
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402

REL = "runs/s6e12-attrition"
SKILLS = [
    "tabular-polynomial-features",
    "catboost-first-tabular",
    "kaggle-optimal-blending",
    "ensemble-model-correlation-trap",
    "model-ensemble",
    "kaggle-oof-lb-validation-protocol",
    "feature-engineering-saturation-detection",
    "cv-lb-gap-acknowledgment",
]


def sha(rel_path):
    return hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()


def raw68_columns():
    import pandas as pd
    train = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "train.csv", nrows=50)
    drop = {"id", "attrition"}
    num = [c for c in train.columns if c not in drop and pd.api.types.is_numeric_dtype(train[c])]
    cat = [c for c in train.columns if c not in drop and c not in num]
    cat_full = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "train.csv", usecols=cat)
    dummies = pd.get_dummies(cat_full, columns=cat, dtype=float)
    cols = num + sorted(dummies.columns)
    assert len(cols) == 68, len(cols)
    return cols


def art(eid, rel_path, role):
    return {"id": eid, "type": "EvidenceArtifact", "path": rel_path,
            "sha256": sha(rel_path), "role": role}


def build_plan():
    cols = raw68_columns()
    col_digest = hashlib.sha256("\n".join(cols).encode("utf-8")).hexdigest()
    train_rel = f"{REL}/data/raw/train.csv"
    test_rel = f"{REL}/data/raw/test.csv"

    entities = [
        {"id": "DATA:s6e12:train", "type": "DatasetSnapshot", "data_ref": train_rel,
         "fingerprint": sha(train_rel), "freeze_at": "2026-12-26T14:00:00Z"},
        {"id": "DATA:s6e12:test", "type": "DatasetSnapshot", "data_ref": test_rel,
         "fingerprint": sha(test_rel), "freeze_at": "2026-12-26T14:00:00Z"},
        {"id": "FEAT:s6e12:raw-68", "type": "FeatureSet",
         "construction_ref": f"{REL}/scripts/run_r01_baseline.py#raw_features_v0 (21 numeric + 6 categorical one-hot)",
         "columns_digest": col_digest},
        {"id": "LRN:s6e12:original-dataset", "type": "LearningResource",
         "source_kind": "external_dataset_description",
         "verbatim_path": f"{REL}/knowledge/original_dataset.md",
         "origin": "Kaggle uditjain13/employee-attrition-and-hr-analytics-2026 (competition data-description page)",
         "independence_group": "s6e12-original-dataset"},
        art("ART:s6e12:eda-signal", f"{REL}/outputs/metrics/eda_signal_report.json", "ANALYSIS"),
        art("ART:s6e12:ontology-doc", f"{REL}/knowledge/ONTOLOGY.md", "ANALYSIS"),
        art("ART:s6e12:original-dataset-doc", f"{REL}/knowledge/original_dataset.md", "ANALYSIS"),
        {"id": "CLM:s6e12:signal-features", "type": "Claim",
         "statement": ("S6E12 特征-目标信号：engagement_score(−0.379)/burnout_score(+0.377)/"
                       "manager_support_score(−0.291)/work_life_balance_score(−0.250)/"
                       "overtime_hours_per_week(+0.241) 为主导数值信号；类别仅 work_mode 有显著"
                       "边际差异（Onsite 0.238 / Hybrid 0.171 / Remote 0.113，spread 0.125）；"
                       "train/test 同分布；无重复特征行、无 train-test 重叠"),
         "claim_type": "DATA_PROPERTY_CLAIM",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "仅边际相关/边际分组率，未含特征交互；基于全量 train 699,689 行",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED",
         "epistemic_status": "SELF_REVIEWED"},
        {"id": "CLM:s6e12:external-origin", "type": "Claim",
         "statement": ("S6E12 数据由 uditjain13/employee-attrition-and-hr-analytics-2026 合成"
                       "（特征分布接近但不完全相同）；原始数据 ~700KB 单 csv，可作为外部样本/"
                       "先验候选来源，需先核对分布差异"),
         "claim_type": "DATA_PROPERTY_CLAIM",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "来源为比赛页 data-description 与数据集元信息；原始数据尚未下载/核验",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED",
         "epistemic_status": "SELF_REVIEWED"},
    ]
    for s in SKILLS:
        skill_rel = f"skills/examples/{s}/SKILL.md"
        entities.append({
            "id": f"SKL:s6e12:{s}", "type": "Skill", "skill_path": skill_rel,
            "sha256": sha(skill_rel), "governance_status": "SOPCandidate",
            "derivation_type": "DIRECT_FINDING",
        })

    relations = [
        {"from": "RUN:s6e12:r01-baseline", "to": "DATA:s6e12:train", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r01-baseline", "to": "FEAT:s6e12:raw-68", "type": "DEPENDS_ON"},
        {"from": "LRN:s6e12:original-dataset", "to": "CLM:s6e12:external-origin", "type": "YIELDS_KNOWLEDGE"},
        {"from": "ART:s6e12:original-dataset-doc", "to": "CLM:s6e12:external-origin", "type": "SUPPORTS"},
        {"from": "ART:s6e12:eda-signal", "to": "CLM:s6e12:signal-features", "type": "SUPPORTS"},
        {"from": "CLM:s6e12:signal-features", "to": "SCP:s6e12:attrition-tabular", "type": "APPLIES_TO"},
        {"from": "CLM:s6e12:external-origin", "to": "SCP:s6e12:attrition-tabular", "type": "APPLIES_TO"},
    ]
    for s in SKILLS:
        relations.append({"from": f"SKL:s6e12:{s}", "to": "SCP:s6e12:attrition-tabular",
                          "type": "APPLIES_TO"})

    plan = {
        "transaction_id": "tx-s6e12-ontology-2026-12-26",
        "add_entities": entities,
        "add_relations": relations,
        "support_updates": [
            {"id": "CLM:s6e12:signal-features", "field": "support_state",
             "from": "UNSUPPORTED", "to": "SUPPORTED"},
            {"id": "CLM:s6e12:external-origin", "field": "support_state",
             "from": "UNSUPPORTED", "to": "SUPPORTED"},
        ],
    }
    return plan


def main():
    plan = build_plan()
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
