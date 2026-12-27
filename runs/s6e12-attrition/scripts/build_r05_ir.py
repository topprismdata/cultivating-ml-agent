#!/usr/bin/env python3
"""Preregister R05 (partner-dominant blends, verified partner files) into the kb ledger.

Run from repo root:  python runs/s6e12-attrition/scripts/build_r05_ir.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402
from kbtime import utcnow_iso  # noqa: E402

REL = "runs/s6e12-attrition"


def sha(rel):
    return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()


ir = {
    "ir_version": "0.1.0",
    "experiment_id": "R05_partner_dominant_blend",
    "competition": "playground-series-s6e12",
    "created_at_utc": utcnow_iso(),
    "hypothesis": "HYP:s6e12:r05-partner-blend",
    "knowledge_basis": [
        "ART:s6e12:partner-good-final (LB 0.83956, kernel-log verified final file)",
        "ART:s6e12:partner-malyshev (LB 0.83953)",
        "R04 lesson: stack-dominant blend with wrong partner file gained only +0.00002",
    ],
    "method": {
        "blends": {
            "good_w25": "0.75 rank(good_final) + 0.25 rank(our bank stack)",
            "good_w50": "0.50 rank(good_final) + 0.50 rank(our bank stack)",
            "2partner_w20": "0.80 rank(0.5 good + 0.5 malyshev) + 0.20 rank(our bank stack)",
            "2partner_only": "0.50 rank(good) + 0.50 rank(malyshev)",
        },
        "submission_order": ["good_w25", "2partner_w20", "good_w50", "2partner_only"],
    },
    "expected_outcome": "good_w25 与 2partner 系 >=0.8390；若 partner 互补性存在，best >= 0.8396",
    "gates": {
        "G1_preregistration": "PASS (this IR committed before submits)",
        "G2_data_integrity": "PASS (partner sha256 verified in ledger)",
        "G3_validation_protocol": "PASS (test-side blends; LB-only claims recorded via SUB+RES)",
        "G4_evaluation_gates": "LB claims tied to LB:s6e12 snapshot; rank claims not evidence of framework effectiveness",
        "G5_decision_trace": "record after LB",
        "G6_budget": "4 submissions of 10",
    },
}
ir["content_hash"] = hashlib.sha256(
    json.dumps({k: v for k, v in ir.items() if k != "content_hash"},
               ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()
ir["code_revision"] = "95a6fa4"
out = PROJECT_ROOT / "ir" / "exp-r05-partner-blend.json"
out.write_text(json.dumps(ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("wrote", out.relative_to(REPO_ROOT), ir["content_hash"][:12])

# txid 进入 staging 目录名：Windows 文件名禁止冒号，用紧凑 UTC 格式
plan = {
    "transaction_id": f"tx-s6e12-r05-plan-{utcnow_iso().replace('-', '').replace(':', '')}",
    "add_entities": [
        {"id": "PLAN:s6e12:r05-partner-blend", "type": "ExperimentPlan",
         "ir_ref": f"{REL}/ir/exp-r05-partner-blend.json", "content_hash": ir["content_hash"]},
        {"id": "HYP:s6e12:r05-partner-blend", "type": "Hypothesis",
         "prediction": ("partner 为主混合（good_final 权重 >=0.75 或双 partner 平均）达到 LB >=0.8390；"
                        "若 partner 与栈互补，best >= 0.8396"),
         "plan_ref": "PLAN:s6e12:r05-partner-blend",
         "rationale": ("R04 证伪：partner 与 bank 栈同源时 stack-dominant 无增益；"
                       "partner 侧权重应主导（LIT:lucas 12/14/16 实验链）")},
    ],
    "add_relations": [
        {"from": "PLAN:s6e12:r05-partner-blend", "to": "HYP:s6e12:r05-partner-blend", "type": "PRODUCES"},
        {"from": "HYP:s6e12:r05-partner-blend", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ],
    "support_updates": [],
}
plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
result = kb_commit.apply_plan(plan)
print(kb_ledger.dumps(result))
sys.exit(0 if result["committed"] else 1)
