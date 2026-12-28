#!/usr/bin/env python3
"""Strengthen CLM:s6e12:partner-files-leak with the partner kernel-log forensics (ART).

Log evidence lines: "1 - Spearman(blend, final) x1e-5" probe-mix steps,
"Rounding check in score units", repeated public-score-derived member selection.

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_leak_log.py
"""
import hashlib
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


def main():
    log_rel = f"{REL}/data/public_subs/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83956.log"
    plan = {
        "transaction_id": f"tx-s6e12-leak-log-{utcnow_iso().replace('-', '').replace(':', '')}",
        "add_entities": [
            {"id": "ART:s6e12:partner-good-kernel-log", "type": "EvidenceArtifact", "kind": "kernel_log",
             "role": "kernel_log", "path": log_rel, "sha256": sha(log_rel),
             "note": ("旁证：'1 - Spearman(blend, final) x1e-5' probe-mix 步骤、'Rounding check in score units'、"
                      "成员按公开分数选择/替换——与 public-probe 泄漏手法一致（LIT:lucas 对 NARWHAL 类的描述）")},
        ],
        "add_relations": [
            {"from": "ART:s6e12:partner-good-kernel-log", "to": "CLM:s6e12:partner-files-leak", "type": "SUPPORTS"},
        ],
        "support_updates": [],
    }
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
