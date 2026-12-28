#!/usr/bin/env python3
"""Register R02 plan + hypothesis into the kb ledger (before running R02).

Run from repo root:
    python runs/s6e12-attrition/scripts/record_kb_r02_plan.py
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402

REL = "runs/s6e12-attrition"


def build_plan():
    ir = json.loads((PROJECT_ROOT / "ir" / "exp-r02-lgbm.json").read_text(encoding="utf-8"))
    entities = [
        {"id": "PLAN:s6e12:r02-lgbm", "type": "ExperimentPlan",
         "ir_ref": f"{REL}/ir/exp-r02-lgbm.json",
         "content_hash": ir["content_hash"]},
        {"id": "HYP:s6e12:r02-lgbm", "type": "Hypothesis",
         "prediction": ("LightGBM 原生类别 + 早停（lr 0.03 / 63 leaves / <=3000 trees）在当前特征上"
                        "相对 R01 HGB 0.835241 提升 CV ROC AUC（预期 +0.005~0.010）"),
         "plan_ref": "PLAN:s6e12:r02-lgbm",
         "rationale": ("KB 锚点：CLM:s6e12:signal-features（5 连续信号 + work_mode 显著，适合深度树交互）；"
                       "SKL:s6e12:catboost-first-tabular（原生类别 GBDT 在小/中表数据上更强）；"
                       "SKL:s6e12:feature-engineering-saturation-detection（R01 容量受限，先加模型容量而非 FE）")},
    ]
    relations = [
        {"from": "PLAN:s6e12:r02-lgbm", "to": "HYP:s6e12:r02-lgbm", "type": "PRODUCES"},
        {"from": "HYP:s6e12:r02-lgbm", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ]
    return {"transaction_id": "tx-s6e12-r02-plan-2026-12-26",
            "add_entities": entities, "add_relations": relations, "support_updates": []}


def main():
    plan = build_plan()
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
