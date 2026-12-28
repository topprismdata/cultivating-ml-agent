#!/usr/bin/env python3
"""Post-R04 corrections: register submission-file ARTs + verified partner-file ARTs.

- prediction csvs get their own ART (sha256 from disk; SUB.prediction_artifact_ref itself is
  frozen in P1 — limitation documented in runs README, fix scheduled for P2 contracts)
- goodpjw2008 LB 0.83956 belongs to submission.csv (kernel log line: "final file -> submission.csv");
  submission_stack_p4.csv was NOT submitted alone — the R04 blend used the wrong partner file.

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_subs_fix.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402

REL = "runs/s6e12-attrition"


def sha(rel):
    return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()


def main():
    entities = [
        {"id": "ART:s6e12:sub-r03", "type": "EvidenceArtifact", "kind": "prediction_csv",
         "role": "prediction_csv", "path": f"{REL}/outputs/submissions/submission_r03_te_glm.csv",
         "sha256": sha(f"{REL}/outputs/submissions/submission_r03_te_glm.csv")},
        {"id": "ART:s6e12:sub-r04-stack", "type": "EvidenceArtifact", "kind": "prediction_csv",
         "role": "prediction_csv", "path": f"{REL}/outputs/submissions/submission_r04_stack.csv",
         "sha256": sha(f"{REL}/outputs/submissions/submission_r04_stack.csv")},
        {"id": "ART:s6e12:sub-r04-blend", "type": "EvidenceArtifact", "kind": "prediction_csv",
         "role": "prediction_csv", "path": f"{REL}/outputs/submissions/submission_r04_goodpjw2008_w10.csv",
         "sha256": sha(f"{REL}/outputs/submissions/submission_r04_goodpjw2008_w10.csv")},
        {"id": "ART:s6e12:partner-good-final", "type": "EvidenceArtifact", "kind": "prediction_csv",
         "role": "external_prediction_csv",
         "path": f"{REL}/data/public_subs/goodpjw2008/submission.csv",
         "sha256": sha(f"{REL}/data/public_subs/goodpjw2008/submission.csv"),
         "note": "goodpjw2008 part-4 kernel FINAL file (LB 0.83956; kernel log: 'final file -> submission.csv'); submission_stack_p4.csv was not submitted alone"},
        {"id": "ART:s6e12:partner-malyshev", "type": "EvidenceArtifact", "kind": "prediction_csv",
         "role": "external_prediction_csv",
         "path": f"{REL}/data/public_subs/malyshevdanil/submission.csv",
         "sha256": sha(f"{REL}/data/public_subs/malyshevdanil/submission.csv"),
         "note": "malyshevdanil risk-conditional-attrition-ensemble submission (LB 0.83953 per LIT:lucas 12_public_blend)"},
    ]
    relations = [
        {"from": "ART:s6e12:sub-r03", "to": "CLM:s6e12:r03-te-glm", "type": "SUPPORTS"},
        {"from": "ART:s6e12:sub-r04-stack", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "ART:s6e12:sub-r04-blend", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "ART:s6e12:partner-good-final", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
        {"from": "ART:s6e12:partner-malyshev", "to": "CLM:s6e12:r04-bank-stack", "type": "SUPPORTS"},
    ]
    plan = {"transaction_id": "tx-s6e12-subs-fix-2026-12-26",
            "add_entities": entities, "add_relations": relations, "support_updates": []}
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
