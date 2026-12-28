#!/usr/bin/env python3
"""Record S6E12 validation findings into the kb ledger (second small transaction).

- CLM:s6e12:dataset-properties  (DATA_PROPERTY_CLAIM, SUPPORTED by eda_report ART)
- CLM:s6e12:framework-gaps       (MECHANISM_CLAIM, stays UNSUPPORTED — self-authored
  inspection notes, no external evidence yet; visible via `query claims --unsupported`)

Run from repo root:
    python runs/s6e12-attrition/scripts/record_kb_gaps.py
"""
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402

REL_PROJECT = "runs/s6e12-attrition"


def sha(rel_path):
    return hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()


def build_plan():
    gaps_rel = f"{REL_PROJECT}/FRAMEWORK_GAPS.md"
    entities = [
        {"id": "ART:s6e12:framework-gaps", "type": "EvidenceArtifact",
         "path": gaps_rel, "sha256": sha(gaps_rel), "role": "ANALYSIS"},
        {"id": "CLM:s6e12:dataset-properties", "type": "Claim",
         "statement": ("S6E12 数据性质：target attrition 为 'Yes'/'No' 字符串（正例率 0.1779）；"
                       "pandas 3 下 6 个类别列为 str dtype（非 object）；无缺失、无重复 id、"
                       "train/test id 无重叠；21 数值 + 6 类别特征"),
         "claim_type": "DATA_PROPERTY_CLAIM",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "仅基于 train/test/sample 三文件；pandas 版本 3.1.2",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED",
         "epistemic_status": "SELF_REVIEWED"},
        {"id": "CLM:s6e12:framework-gaps", "type": "Claim",
         "statement": ("S6E12 验证暴露 4 个框架缺口：metrics.get_metric 缺 roc_auc；"
                       "pandas 3 下 dtype=='object' 类别判别失效；AGENTS.md 为旧口径"
                       "（19 skills / Obsidian 路径）；submit_to_kaggle 依赖 PATH 上的 kaggle 可执行文件"),
         "claim_type": "MECHANISM_CLAIM",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "来源为本次 run 的源码检视与实测（FRAMEWORK_GAPS.md）；尚未经修复后复验，保持 UNSUPPORTED",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED",
         "epistemic_status": "SELF_REVIEWED"},
    ]
    relations = [
        {"from": "CLM:s6e12:dataset-properties", "to": "SCP:s6e12:attrition-tabular", "type": "APPLIES_TO"},
        {"from": "CLM:s6e12:framework-gaps", "to": "SCP:s6e12:attrition-tabular", "type": "APPLIES_TO"},
        {"from": "ART:s6e12:eda-report", "to": "CLM:s6e12:dataset-properties", "type": "SUPPORTS"},
    ]
    plan = {
        "transaction_id": "tx-s6e12-gaps-2026-12-26",
        "add_entities": entities,
        "add_relations": relations,
        "support_updates": [
            {"id": "CLM:s6e12:dataset-properties", "field": "support_state",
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
