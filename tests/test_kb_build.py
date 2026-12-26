"""tests/test_kb_build.py"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import build  # noqa: E402
import ontology as onto_mod  # noqa: E402
import test_kb_query as Q  # noqa: E402
import kb_fixtures as fx  # noqa: E402

ONTO = onto_mod.load_ontology(ROOT)


def test_render_stable_and_counts_exact(tmp_path):
    ldg = Q.seeded(tmp_path)
    a, b = build.render_graph_md(ldg, ONTO), build.render_graph_md(ldg, ONTO)
    assert a == b
    assert "| Claim | 2 |" in a and "| MetricResult | 3 |" in a
    assert "| SUPPORTS | 2 |" in a


def test_truncation_disclosed(tmp_path):
    ldg = Q.seeded(tmp_path)
    for i in range(5):
        c = dict(fx.claim_ffill(), id=f"CLM:t:many{i}", statement=f"c{i}")
        ldg.add_entity(c, "knowledge")
        ldg.add_relation({"from": "RES:store-sales:v1", "to": f"CLM:t:many{i}", "type": "SUPPORTS"})
    md = build.render_graph_md(ldg, ONTO)
    assert "Showing first 3 of 6 default-visible claims" in md


def test_empty_ledger_safe(tmp_path):
    import test_kb_ledger as L
    L.scaffold(tmp_path)
    import ledger
    md = build.render_graph_md(ledger.load_ledger(tmp_path), ONTO)
    assert "| Claim | 0 |" in md and md == build.render_graph_md(ledger.load_ledger(tmp_path), ONTO)


def test_contract_bundle_and_identity_follow_kb_root(tmp_path):
    import shutil
    import ledger
    ldg = Q.seeded(tmp_path)
    shutil.copytree(ROOT / "kb" / "ontology", tmp_path / "kb" / "ontology")
    md = build.render_graph_md(ldg, ONTO, kb_root=tmp_path)
    assert ledger.ledger_identity_sha(tmp_path) in md
    assert build._contract_bundle_sha(tmp_path) in md
    assert ledger.ledger_identity_sha(tmp_path) != ledger.ledger_identity_sha()


def test_contract_bundle_recorded(tmp_path):
    ldg = Q.seeded(tmp_path)
    md = build.render_graph_md(ldg, ONTO)
    expected = hashlib.sha256(b"".join(
        (ROOT / "kb" / "ontology" / f).read_bytes() for f in
        ("ontology.json", "state-vocab.json", "kernel-contracts.json",
         "belief-weights.json", "f2r-protocol.json"))).hexdigest()
    assert expected in md
