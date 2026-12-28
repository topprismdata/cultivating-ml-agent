"""Query: evidence chains with honest status, claim views. Byte-deterministic."""
import sys

import ledger as ledger_mod

_SUMMARY = ("statement", "value", "sha256", "path", "protocol_ref", "plan_ref",
            "run_kind", "evidence_state", "verify_state", "governance_status",
            "identifier", "verify", "role")
# 受控遍历表：(节点类型) -> [(关系, 方向 in|out)]；只允许端点矩阵里存在的关系
REV_FOLLOW = {
    "Claim": [("SUPPORTS", "in"), ("REFUTES", "in")],
    "MetricResult": [("PRODUCES", "in")],
    "ExperimentRun": [("PRODUCES", "in"), ("DEPENDS_ON", "out")],
    "LeaderboardSnapshot": [("PRODUCES", "in")],
    "Submission": [],
}
LEAF_TYPES = {"EvidenceArtifact", "LiteratureSource", "LearningResource"}
MAX_DEPTH = 6


def _kv(ent):
    inner = " ".join(f"{k}={ent[k]}" for k in sorted(_SUMMARY) if k in ent)
    return f" [{inner}]" if inner else ""


def active_claim_ids(ldg):
    return sorted(eid for eid, e in ldg.entities.items()
                  if e.get("type") == "Claim" and e.get("lifecycle_status") == "ACTIVE")


def default_visible_claim_ids(ldg):
    return sorted(eid for eid in active_claim_ids(ldg)
                  if ldg.entities[eid].get("support_state") != "REFUTED")


def support_chain(ldg, claim_id):
    ent = ldg.entities.get(claim_id)
    if ent is None:
        return [f"NOT_FOUND {claim_id}"]
    lines = [f"CHAIN_SOURCE {claim_id}{_kv(ent)}"]
    status = "UNSUPPORTED"
    seen = {claim_id}
    stack = [(claim_id, 0)]
    while stack:
        node_id, depth = stack.pop()
        if depth >= MAX_DEPTH:
            lines.append(f"  (DEPTH_CUT {node_id})")
            continue
        node = ldg.entities.get(node_id)
        if node is None:
            continue
        if node["type"] in LEAF_TYPES:
            status = "CHAIN_COMPLETE" if node["type"] == "EvidenceArtifact" else (
                status if status == "CHAIN_COMPLETE" else "CHAIN_INCOMPLETE")
            lines.append(f"  ARTIFACT {node_id}{_kv(node)}")
            continue
        rels = REV_FOLLOW.get(node["type"], [])
        for rel, direction in sorted(rels):
            if direction == "in":
                edges = [r for r in ldg.relations if r["to"] == node_id and r["type"] == rel]
                others = [r["from"] for r in edges]
            else:
                edges = [r for r in ldg.relations if r["from"] == node_id and r["type"] == rel]
                others = [r["to"] for r in edges]
            for other in sorted(set(others)):
                target = ldg.entities.get(other)
                if other in seen:
                    lines.append(f"  <-{rel}-- {other} (CYCLE_CUT)")
                    continue
                seen.add(other)
                if target is None:
                    lines.append(f"  <-{rel}-- {other} (MISSING)")
                    continue
                if target["type"] in LEAF_TYPES:
                    status = "CHAIN_COMPLETE" if target["type"] == "EvidenceArtifact" else (
                        status if status == "CHAIN_COMPLETE" else "CHAIN_INCOMPLETE")
                lines.append(f"  <-{rel}-- {other}{_kv(target)}")
                stack.append((other, depth + 1))
    # SUPPORTS 入边存在但从未到工件 → INCOMPLETE；完全没有 → UNSUPPORTED
    has_supports = any(l.startswith("  <-SUPPORTS--") for l in lines)
    if not has_supports:
        status = "UNSUPPORTED"
    elif status != "CHAIN_COMPLETE":
        status = "CHAIN_INCOMPLETE"
    out = [f"CHAIN_STATUS: {status}"] + lines
    if status == "CHAIN_COMPLETE":  # PLAN-R2 B03-R2：结构完整≠内容已核验
        out.append("CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验")
    return out


def claim_block(ldg, claim_id, history=False):
    ent = ldg.entities.get(claim_id)
    if ent is None:
        return [f"NOT_FOUND {claim_id}"]
    lines = [f"{claim_id} [support_state={ent.get('support_state', 'n/a')} "
             f"lifecycle={ent.get('lifecycle_status', 'n/a')} "
             f"epistemic_status={ent.get('epistemic_status', 'n/a')}]",
             f"  {ent.get('statement', '')}"]
    if ent.get("limitations"):
        lines.append(f"  limitations: {ent['limitations']}")
    if history:
        for rel in sorted((r for r in ldg.relations
                           if r["to"] == claim_id and r["type"] == "REFUTES"), key=lambda r: r["from"]):
            lines.append(f"  <-REFUTES-- {rel['from']}")
    return lines


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["support", "claim", "claims"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--unsupported", action="store_true")
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    ldg = ledger_mod.load_ledger(args.kb_root)
    if args.cmd == "support" and args.target:
        lines = support_chain(ldg, args.target)
    elif args.cmd == "claim" and args.target:
        lines = claim_block(ldg, args.target, history=args.history)
    elif args.cmd == "claims":
        if args.unsupported:
            ids = [i for i in default_visible_claim_ids(ldg)
                   if support_chain(ldg, i)[0] != "CHAIN_STATUS: CHAIN_COMPLETE"]
        else:
            ids = active_claim_ids(ldg) if args.all else default_visible_claim_ids(ldg)
        lines = ids
    else:
        ap.error("target required")
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
