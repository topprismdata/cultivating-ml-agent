#!/usr/bin/env python3
"""KB-driven reasoning brief for S6E12: read the ledger, list applicable
claims / skills / hypotheses, and print the candidate hypothesis queue.

Usage (repo root):
    python runs/s6e12-attrition/scripts/kb_reason.py
Writes outputs/metrics/kb_reason_brief.json.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))

import ledger as kb_ledger  # noqa: E402
import query  # noqa: E402

SCOPE = "SCP:s6e12:attrition-tabular"
TASK = "TASK:s6e12:attrition"
OUT = PROJECT_ROOT / "outputs" / "metrics" / "kb_reason_brief.json"


def main():
    ldg = kb_ledger.load_ledger()
    E = ldg.entities
    rels = ldg.relations

    def sources_to(target, rtype):
        return sorted({r["from"] for r in rels if r["to"] == target and r["type"] == rtype})

    def targets_from(source, rtype):
        return sorted({r["to"] for r in rels if r["from"] == source and r["type"] == rtype})

    claims = []
    for cid, e in E.items():
        if e.get("type") == "Claim" and cid.startswith("CLM:s6e12:"):
            chain = query.support_chain(ldg, cid)
            claims.append({
                "id": cid, "claim_type": e.get("claim_type"),
                "support_state": e.get("support_state"),
                "lifecycle_status": e.get("lifecycle_status"),
                "statement": e.get("statement"),
                "limitations": e.get("limitations"),
                "chain_status": chain[0].replace("CHAIN_STATUS: ", ""),
                "supported_by": sources_to(cid, "SUPPORTS"),
            })
    skills = []
    for sid, e in E.items():
        if e.get("type") == "Skill" and any(
                r["from"] == sid and r["to"] == SCOPE and r["type"] == "APPLIES_TO" for r in rels):
            skills.append({"id": sid, "skill_path": e.get("skill_path"),
                           "governance_status": e.get("governance_status")})
    hypotheses = []
    for hid, e in E.items():
        if e.get("type") == "Hypothesis" and hid.startswith("HYP:s6e12:"):
            hypotheses.append({"id": hid, "prediction": e.get("prediction"),
                               "plan_ref": e.get("plan_ref"),
                               "lifecycle_status": e.get("lifecycle_status")})
    runs = []
    for rid, e in E.items():
        if e.get("type") == "ExperimentRun" and rid.startswith("RUN:s6e12:"):
            out_res = targets_from(rid, "PRODUCES")
            runs.append({"id": rid, "run_kind": e.get("run_kind"),
                         "produces": out_res})
    unsupported = [c["id"] for c in claims if c["support_state"] == "UNSUPPORTED"]

    brief = {
        "scope": SCOPE, "task": TASK,
        "ledger_identity_sha": kb_ledger.ledger_identity_sha(),
        "claims": claims, "skills": skills, "hypotheses": hypotheses, "runs": runs,
        "unsupported_claims": unsupported,
        "queue_rule": "R1: hypotheses must anchor on >=1 SKL/CLM/LRN; R2/R3/R4 are gates (ONTOLOGY.md §4)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"ledger: {brief['ledger_identity_sha'][:16]}…  scope={SCOPE}")
    print(f"\n== Claims ({len(claims)}) ==")
    for c in claims:
        print(f"- {c['id']} [{c['claim_type']} | {c['support_state']} | {c['chain_status']}]")
        print(f"    {c['statement'][:120]}")
    print(f"\n== Applicable Skills ({len(skills)}) ==")
    for s in skills:
        print(f"- {s['id']} ({s['governance_status']})  {s['skill_path']}")
    print(f"\n== Hypotheses ({len(hypotheses)}) ==")
    for h in hypotheses:
        print(f"- {h['id']} [{h['lifecycle_status']}] {h['prediction'][:110]} (plan={h['plan_ref']})")
    print(f"\n== Runs ({len(runs)}) ==")
    for r in runs:
        print(f"- {r['id']} ({r['run_kind']}) produces={r['produces']}")
    print(f"\n== Unsupported claims ==\n{unsupported}")
    print(f"\nwrote {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
