#!/usr/bin/env python3
"""Build ExperimentIR for R04 (bank stack + partner blends) and register plan/hyp into kb.

Run from repo root:
    python runs/s6e12-attrition/scripts/build_r04_ir.py
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402

REL = "runs/s6e12-attrition"

ir = {
    "ir_version": "0.1.0",
    "experiment_id": "R04_bank_stack",
    "competition": "playground-series-s6e12",
    "created_at_utc": "2026-12-26T22:55:00Z",
    "hypothesis": "HYP:s6e12:r04-bank-stack",
    "knowledge_basis": [
        "LIT:s6e12:lucasbnas435-repo (11_bank_stack: nested LR stack 0.83785/0.83878; partner blends 0.8395x)",
        "bank README (dariushafshar/s6e12-oof-super-bank): nested stack OOF 0.83784, public-board ~+0.001",
    ],
    "method": {
        "bank": "dariushafshar/s6e12-oof-super-bank (393 in-stack shared members, SKF5-seed42, float32 logits)",
        "stack": "nested LR stack (bank's fit_lr Newton ridge, C in {3e-5..3e-2} leave-one-fold-out)",
        "own_member": "R03 logit blend OOF appended as 394th member (adds_anything quantified)",
        "partner_blends": "rank blend w in {0.05, 0.10} with malyshevdanil (LB 0.83953) and goodpjw2008 (LB 0.83956) honest partner files; NARWHAL-style leaky files excluded by policy",
    },
    "expected_outcome": "stack OOF ~0.8378 (+0.0026 vs R02 baseline); partner blends submitted LB ~0.8390-0.8396",
    "gates": {
        "G1_preregistration": "PASS (this IR committed before run)",
        "G2_data_integrity": "PASS (bank sha256 per member verified by bank collector; folds file checked)",
        "G3_validation_protocol": "PASS (same folds; partner test-side blends are LB-only, no OOF claim)",
        "G4_evaluation_gates": "evaluation_gate vs baseline 0.835279; LB claims only via RES+LeaderboardSnapshot",
        "G5_decision_trace": "record after LB",
        "G6_budget": "single stack run ~15-25 min",
    },
}

ir["content_hash"] = hashlib.sha256(
    json.dumps({k: v for k, v in ir.items() if k != "content_hash"},
               ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
).hexdigest()
ir["code_revision"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                     capture_output=True, text=True).stdout.strip()
out = PROJECT_ROOT / "ir" / "exp-r04-bank-stack.json"
out.write_text(json.dumps(ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("wrote", out.relative_to(REPO_ROOT), ir["content_hash"][:12])

members_rel = f"{REL}/data/oof_bank/members.csv"
plan = {
    "transaction_id": "tx-s6e12-r04-plan-2026-12-26",
    "add_entities": [
        {"id": "LRN:s6e12:oof-super-bank", "type": "LearningResource",
         "source_kind": "external_dataset",
         "verbatim_path": f"{REL}/knowledge/literature_notes.md",
         "origin": "https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank",
         "title": "S6E12 OOF Super-Bank (393 members, SKF5-seed42, licences in members.csv)",
         "verify_state": "VERIFIED", "independence_group": "public-s6e12-community",
         "captured_at": "2026-12-26T22:50:00Z",
         "notes_ref": "ART:s6e12:lit-notes"},
        {"id": "ART:s6e12:bank-manifest", "type": "EvidenceArtifact", "kind": "bank_manifest",
         "role": "bank_manifest", "path": members_rel,
         "sha256": hashlib.sha256((REPO_ROOT / members_rel).read_bytes()).hexdigest()},
        {"id": "PLAN:s6e12:r04-bank-stack", "type": "ExperimentPlan",
         "ir_ref": f"{REL}/ir/exp-r04-bank-stack.json", "content_hash": ir["content_hash"]},
        {"id": "HYP:s6e12:r04-bank-stack", "type": "Hypothesis",
         "prediction": "bank 嵌套栈 OOF ≥0.8375（bank README 0.83784）；partner blend LB 0.839+（top-5% 候选）",
         "plan_ref": "PLAN:s6e12:r04-bank-stack",
         "rationale": "LIT:lucas 11/12/14 实验链 + bank README honest numbers"},
    ],
    "add_relations": [
        {"from": "PLAN:s6e12:r04-bank-stack", "to": "HYP:s6e12:r04-bank-stack", "type": "PRODUCES"},
        {"from": "HYP:s6e12:r04-bank-stack", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ],
    "support_updates": [],
}
plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
result = kb_commit.apply_plan(plan)
print(kb_ledger.dumps(result))
sys.exit(0 if result["committed"] else 1)
