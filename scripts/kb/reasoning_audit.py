#!/usr/bin/env python3
"""Reasoning audit over the kb ledger: per-claim evidence chain, independence, red flags.

Outputs kb/generated/REASONING_AUDIT.md (regenerable; byte-stable sorted output).

Checks per claim:
  1. support chain status (query.support_chain)
  2. evidence sources and their independence_group (same-group-only support => flag)
  3. lifecycle vs support_state consistency (RETRACTED/REFUTED still ACTIVE-visible => flag)
  4. self-support / circular SUPPORTS cycles => flag
  5. claims whose only evidence is a LeaderboardSnapshot with score > honest band => leak flag note

Run from repo root:  python scripts/kb/reasoning_audit.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "kb"))

import ledger as ledger_mod  # noqa: E402
import query as Q  # noqa: E402
from path import generated_dir  # noqa: E402


def main():
    ldg = ledger_mod.load_ledger()
    claims = sorted(k for k, v in ldg.entities.items() if v["type"] == "Claim")
    # reverse index: entity -> SUPPORTS/REFUTES sources
    supports_to = defaultdict(list)
    refutes_to = defaultdict(list)
    for r in ldg.relations:
        if r["type"] == "SUPPORTS":
            supports_to[r["to"]].append(r["from"])
        elif r["type"] == "REFUTES":
            refutes_to[r["to"]].append(r["from"])

    def group_of(eid):
        ent = ldg.entities.get(eid, {})
        return ent.get("independence_group") or ent.get("group") or "-"

    lines = ["# Reasoning Audit (auto-generated)", "",
             f"claims: {len(claims)}; entities: {len(ldg.entities)}; relations: {len(ldg.relations)}", "",
             "| claim | lifecycle | support | epistemic | chain | evidence (group) | refuting (group) | flags |",
             "|---|---|---|---|---|---|---|---|"]
    flags_total = 0
    for cid in claims:
        c = ldg.entities[cid]
        chain_lines = Q.support_chain(ldg, cid)
        status = chain_lines[0].split(":", 1)[1].strip()
        ev = supports_to.get(cid, [])
        rv = refutes_to.get(cid, [])
        groups = sorted({group_of(e) for e in ev})
        flags = []
        if not ev and not rv:
            flags.append("NO_EVIDENCE_EDGE")
        elif ev and len(groups) == 1 and groups[0] not in ("-",) and len(ev) > 1:
            flags.append(f"SAME_GROUP_ONLY({groups[0]})")
        if c.get("lifecycle_status") == "RETRACTED" and c.get("support_state") == "SUPPORTED":
            flags.append("RETRACTED_BUT_SUPPORTED")
        if refutes_to.get(cid) and c.get("support_state") == "VERIFIED":
            flags.append("REFUTED_BUT_VERIFIED")
        if status == "CHAIN_INCOMPLETE":
            flags.append("CHAIN_INCOMPLETE")
        # leak-tainted evidence: LB snapshot or external prediction artifacts feeding PERFORMANCE claims
        if c.get("claim_type") == "PERFORMANCE_CLAIM" and any(e.startswith(("LB:", "SUB:")) for e in ev):
            flags.append("LB_RANK_EVIDENCE(R10: not model-quality evidence)")
        flags_total += len(flags)
        ev_str = "; ".join(f"{e}[{group_of(e)}]" for e in sorted(ev)) or "-"
        rv_str = "; ".join(f"{e}[{group_of(e)}]" for e in sorted(rv)) or "-"
        lines.append(f"| {cid} | {c.get('lifecycle_status','-')} | {c.get('support_state','-')} | "
                     f"{c.get('epistemic_status','-')} | {status} | {ev_str} | {rv_str} | {', '.join(flags) or 'ok'} |")

    # circular SUPPORTS check (claim-level subgraph)
    adj = {c: [e for e in supports_to.get(c, []) if e in set(claims)] for c in claims}
    state, found = {}, []
    def dfs(n, stack):
        state[n] = 1
        for m in adj.get(n, []):
            if state.get(m) == 1:
                found.append(stack + [m])
            elif state.get(m, 0) == 0:
                dfs(m, stack + [m])
        state[n] = 2
    for c in claims:
        if state.get(c, 0) == 0:
            dfs(c, [c])
    lines += ["", "## Circular SUPPORTS (claim subgraph)", ""]
    lines += [f"- {' -> '.join(cyc)}" for cyc in found] or ["- none"]

    lines += ["", f"total flags: {flags_total}", ""]
    out = generated_dir() / "REASONING_AUDIT.md"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(claims)} claims, {flags_total} flags, {len(found)} cycles)")


if __name__ == "__main__":
    main()
