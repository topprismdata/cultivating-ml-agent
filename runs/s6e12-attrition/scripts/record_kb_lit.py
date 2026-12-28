#!/usr/bin/env python3
"""Register R9 literature entities (LIT) + notes ART into the kb ledger, then R03 plan/hyp.

Run from repo root:
    python runs/s6e12-attrition/scripts/record_kb_lit.py
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402


def _sha(rel_path):
    return hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()

REL = "runs/s6e12-attrition"
NOW = "2026-12-26T15:20:00Z"

LITS = [
    ("LIT:s6e12:ajuarez93-writeup", "Playground Series S6E12 · Employee Attrition — full solution writeup (LB 0.83805)",
     "https://www.ajuarez93.com/competitions/playground-s6e12"),
    ("LIT:s6e12:lucasbnas435-repo", "kaggle-predicting-employee-attrition — experiment ledger incl. public OOF bank route (LB 0.83956)",
     "https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition"),
    ("LIT:s6e12:noir1112-bank", "S6E12 Attrition: OOF & Test Prediction Bank (dataset page)",
     "https://www.kaggle.com/datasets/noir1112/s6e12-attrition-oof-and-test-prediction-bank"),
    ("LIT:s6e12:dayone-discussion", "S6E12 day-one reading: original 5k rows, past AUC winner, attrition research",
     "https://www.kaggle.com/competitions/playground-series-s6e12/discussion/763600"),
    ("LIT:s6e12:tabpfn-discussion", "TabPFN-4 day-by-day discussion (baseline CV 0.834162)",
     "https://www.kaggle.com/competitions/playground-series-s6e12/discussion/764737"),
]


def main():
    notes_rel = f"{REL}/knowledge/literature_notes.md"
    entities = [
        {"id": "ART:s6e12:lit-notes", "type": "EvidenceArtifact", "kind": "literature_notes",
         "role": "literature_notes", "path": notes_rel, "sha256": _sha(notes_rel)},
    ]
    # verify_state: 仅 dayone/tabpfn/noir 摘要未经全文核验（搜索摘要）→ NOT_FOUND 语义不符，
    # 用 UNVERIFIED_BLOCKED 表示"未走核验流程"；ajuarez/lucas 已全文抓取入库 = VERIFIED。
    verified = {"LIT:s6e12:ajuarez93-writeup", "LIT:s6e12:lucasbnas435-repo"}
    for lid, title, url in LITS:
        entities.append({"id": lid, "type": "LiteratureSource", "identifier": url, "title": title,
                         "url": url, "captured_at": NOW, "notes_ref": "ART:s6e12:lit-notes",
                         "verify_state": ("VERIFIED" if lid in verified else "UNVERIFIED_BLOCKED"),
                         "independence_group": "public-s6e12-community"})

    ir = json.loads((PROJECT_ROOT / "ir" / "exp-r03-te-glm.json").read_text(encoding="utf-8"))
    entities += [
        {"id": "PLAN:s6e12:r03-te-glm", "type": "ExperimentPlan",
         "ir_ref": f"{REL}/ir/exp-r03-te-glm.json", "content_hash": ir["content_hash"]},
        {"id": "HYP:s6e12:r03-te-glm", "type": "Hypothesis",
         "prediction": ("value-level 嵌套 TE + frequency/digit 特征 + LR-init LGBM(6叶) + XGB(d3) 的 logit 混合"
                        "将 OOF ROC AUC 提升至 ≥0.8360（R02 0.835279，预期 +0.0008~0.0014）"),
         "plan_ref": "PLAN:s6e12:r03-te-glm",
         "rationale": ("LIT:s6e12:ajuarez93-writeup v3/v4（OOF 0.83628/0.83638）与 LIT:s6e12:lucasbnas435-repo "
                       "GLM-start LGBM 0.83670 一致：本数据信号主要加性、值级 TE+浅树是主导杠杆；"
                       "R02 已证伪'纯加容量'路径")},
    ]
    entities.append({
        "id": "CLM:s6e12:value-te-works", "type": "Claim",
        "claim_type": "MECHANISM_CLAIM",
        "statement": ("s6e12 合成数据上，value-level 嵌套 TE + frequency/digit 特征 + GLM-start 浅树"
                      "显著优于 raw GBDT 与 ratio 特征（两个独立社区解法一致观察到；本仓复现待 R03）"),
        "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED",
        "epistemic_status": "CROSS_MODEL_CHALLENGED",
        "scope_ref": "SCP:s6e12:attrition-tabular",
        "limitations": ("两个社区来源同一评论社区（independence_group=public-s6e12-community），"
                        "非独立复现；无消融；本仓 R03 复现前不得作为规范依据"),
    })
    relations = [
        {"from": "LIT:s6e12:ajuarez93-writeup", "to": "CLM:s6e12:value-te-works", "type": "SUPPORTS"},
        {"from": "LIT:s6e12:lucasbnas435-repo", "to": "CLM:s6e12:value-te-works", "type": "SUPPORTS"},
        {"from": "LIT:s6e12:ajuarez93-writeup", "to": "CLM:s6e12:value-te-works", "type": "YIELDS_KNOWLEDGE"},
        {"from": "LIT:s6e12:lucasbnas435-repo", "to": "CLM:s6e12:value-te-works", "type": "YIELDS_KNOWLEDGE"},
        {"from": "PLAN:s6e12:r03-te-glm", "to": "HYP:s6e12:r03-te-glm", "type": "PRODUCES"},
        {"from": "HYP:s6e12:r03-te-glm", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ]
    plan = {"transaction_id": f"tx-s6e12-r03-lit-plan-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}",
            "add_entities": entities, "add_relations": relations,
            "support_updates": [{"id": "CLM:s6e12:value-te-works", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
