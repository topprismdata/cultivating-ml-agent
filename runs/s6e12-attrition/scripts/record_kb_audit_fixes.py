#!/usr/bin/env python3
"""Step 2 fixes from REASONING_AUDIT: add artifact-reaching evidence edges.

- RES:s6e12:r03-cv  -> CLM:s6e12:value-te-works      (our own replication; fixes SAME_GROUP_ONLY)
- ART:s6e12:metrics-r02 -> CLM:s6e12:capacity-no-gain (chain reaches artifact)
- ART:s6e12:lb-snapshot-1227 -> CLM:playground:public-lb-leak-band (chain reaches artifact)
- ART:s6e12:framework-gaps -> CLM:s6e12:framework-gaps (frozen doc evidences the observation)

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_audit_fixes.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402
from kbtime import utcnow_iso  # noqa: E402


def main():
    plan = {
        "transaction_id": f"tx-s6e12-audit-fixes-{utcnow_iso().replace('-', '').replace(':', '')}",
        "add_entities": [],
        "add_relations": [
            {"from": "RES:s6e12:r03-cv", "to": "CLM:s6e12:value-te-works", "type": "SUPPORTS"},
            {"from": "ART:s6e12:metrics-r02", "to": "CLM:s6e12:capacity-no-gain", "type": "SUPPORTS"},
            {"from": "ART:s6e12:lb-snapshot-1227", "to": "CLM:playground:public-lb-leak-band", "type": "SUPPORTS"},
            {"from": "ART:s6e12:framework-gaps", "to": "CLM:s6e12:framework-gaps", "type": "SUPPORTS"},
        ],
        "support_updates": [
            {"id": "CLM:s6e12:framework-gaps", "field": "support_state",
             "from": "UNSUPPORTED", "to": "SUPPORTED"},
        ],
    }
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
