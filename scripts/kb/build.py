"""Generated views: GRAPH.md (counts, truncated chains, contract bundle), GROWTH.md."""
import hashlib
import sys
from collections import Counter
from pathlib import Path

import ledger as ledger_mod
import ontology as onto_mod
import path
import query

CONTRACT_FILES = ("ontology.json", "state-vocab.json", "kernel-contracts.json",
                  "belief-weights.json", "f2r-protocol.json")
SAMPLE_N = 3


def _contract_bundle_sha(kb_root=None):
    base = (path.ontology_dir() if kb_root is None else Path(kb_root) / "kb" / "ontology")
    blob = b"".join((base / f).read_bytes() for f in CONTRACT_FILES)
    return hashlib.sha256(blob).hexdigest()


def render_graph_md(ldg, onto, kb_root=None):
    lines = ["# KB Graph", ""]
    tc = Counter(e["type"] for e in ldg.entities.values())
    lines += ["## Entities", "", "| type | count |", "|---|---|"]
    for t in sorted(onto["types"]):
        lines.append(f"| {t} | {tc.get(t, 0)} |")
    rc = Counter(r["type"] for r in ldg.relations)
    lines += ["", "## Relations", "", "| type | count |", "|---|---|"]
    for r in sorted(onto["relations"]):
        lines.append(f"| {r} | {rc.get(r, 0)} |")
    visible = query.default_visible_claim_ids(ldg)
    lines += ["", "## Sample evidence chains", "",
              f"Showing first {SAMPLE_N} of {len(visible)} default-visible claims", ""]
    for cid in visible[:SAMPLE_N]:
        lines += ["```text"] + query.support_chain(ldg, cid) + ["```", ""]
    lines += ["## Contracts", "", f"contract_bundle_sha256: {_contract_bundle_sha(kb_root)}",
              "", f"ledger_identity_sha256: {ledger_mod.ledger_identity_sha(kb_root)}", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def render_growth_md(ldg):
    docs = Counter(eid.split(":")[1] for eid in ldg.entities)
    lines = ["# KB Growth", "", "| doc | entities |", "|---|---|"]
    for doc in sorted(docs):
        lines.append(f"| {doc} | {docs[doc]} |")
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    ldg = ledger_mod.load_ledger(args.kb_root)
    onto = onto_mod.load_ontology(args.kb_root)
    graph, growth = render_graph_md(ldg, onto, args.kb_root), render_growth_md(ldg)
    if args.write:
        gen = path.generated_dir() if args.kb_root is None else Path(args.kb_root) / "kb" / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        with (gen / "GRAPH.md").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(graph)
        with (gen / "GROWTH.md").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(growth)
        print(f"written {gen / 'GRAPH.md'} {gen / 'GROWTH.md'}")
    else:
        print(graph, end="")
        print(growth, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
