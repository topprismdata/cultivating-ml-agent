"""tests/test_kb_query.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import ledger  # noqa: E402
import ontology as onto_mod  # noqa: E402
import query  # noqa: E402
import kb_fixtures as fx  # noqa: E402

ONTO = onto_mod.load_ontology(ROOT)


def seeded(tmp_path):
    import test_kb_ledger as L
    d = L.scaffold(tmp_path)
    L.write_rows(d, {"knowledge": [fx.claim_ffill(), fx.claim_zero_fill()],
                     "domain": [fx.scope_entity(), fx.metric_def(), fx.val_protocol()],
                     "evaluations": [fx.res(2.67192, "v1"), fx.res(2.83107, "v2"), fx.res(1.90248, "v3")],
                     "experiments": [fx.plan_entity(), fx.run_entity()],
                     "relations": fx.seed_relations()})
    return ledger.load_ledger(tmp_path)


def test_three_views(tmp_path):
    ldg = seeded(tmp_path)
    # zero-fill 在夹具里是 RETRACTED（被推翻后退役），不属于 ACTIVE 视图
    assert query.active_claim_ids(ldg) == ["CLM:store-sales:ffill-fix"]
    assert query.default_visible_claim_ids(ldg) == ["CLM:store-sales:ffill-fix"]


def test_active_refuted_claim_hidden_from_default_view(tmp_path):
    """ACTIVE 但 support_state=REFUTED 的主张：在 active 视图、不在默认可见视图。"""
    ldg = seeded(tmp_path)
    ent = dict(fx.claim_zero_fill(), id="CLM:t:active-refuted",
               lifecycle_status="ACTIVE", support_state="REFUTED")
    ldg.add_entity(ent, "knowledge")
    assert "CLM:t:active-refuted" in query.active_claim_ids(ldg)
    assert "CLM:t:active-refuted" not in query.default_visible_claim_ids(ldg)


def test_chain_status_and_walk(tmp_path):
    ldg = seeded(tmp_path)
    lines = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert lines[0] == "CHAIN_STATUS: CHAIN_INCOMPLETE"  # 到 RUN/PLAN 为止，无 ART —— 诚实报告
    text = "\n".join(lines)
    assert "<-SUPPORTS-- RES:store-sales:v1" in text
    assert "value=1.90248" in text
    assert "<-PRODUCES-- RUN:store-sales:v3" in text
    assert "<-DEPENDS_ON-- PLAN:store-sales:v3" in text


def test_chain_complete_with_artifact(tmp_path):
    ldg = seeded(tmp_path)
    art = {"id": "ART:store-sales:lesson", "type": "EvidenceArtifact",
           "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md",
           "sha256": "f" * 64, "role": "LESSON_DOC"}
    ldg.add_entity(art, "assets")
    ldg.add_relation({"from": "ART:store-sales:lesson", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    lines = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert lines[0] == "CHAIN_STATUS: CHAIN_COMPLETE"
    assert any("sha256=" + "f" * 64 in l for l in lines)


def test_chain_complete_carries_disclaimer(tmp_path):
    ldg = seeded(tmp_path)
    art = {"id": "ART:store-sales:lesson", "type": "EvidenceArtifact",
           "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md",
           "sha256": "f" * 64, "role": "LESSON_DOC"}
    ldg.add_entity(art, "assets")
    ldg.add_relation({"from": "ART:store-sales:lesson", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    lines = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert lines[0] == "CHAIN_STATUS: CHAIN_COMPLETE"
    assert any(l.startswith("CHAIN_NOTE:") and "不代表" in l for l in lines)


def test_unsupported_claim_status(tmp_path):
    ldg = seeded(tmp_path)
    bare = dict(fx.claim_zero_fill(), id="CLM:t:bare", lifecycle_status="ACTIVE", support_state="UNSUPPORTED")
    ldg.add_entity(bare, "knowledge")
    assert query.support_chain(ldg, "CLM:t:bare")[0] == "CHAIN_STATUS: UNSUPPORTED"


def test_cycle_terminated(tmp_path):
    ldg = seeded(tmp_path)
    a = {"id": "CLM:c:a", "type": "Claim", "statement": "a", "claim_type": "MECHANISM_CLAIM",
         "scope_ref": "SCP:store-sales:ffill-fix", "limitations": "t",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED"}
    b = dict(a, id="CLM:c:b", statement="b")
    ldg.add_entity(a, "knowledge"); ldg.add_entity(b, "knowledge")
    ldg.add_relation({"from": "CLM:c:b", "to": "CLM:c:a", "type": "SUPPORTS"})
    ldg.add_relation({"from": "CLM:c:b", "to": "CLM:c:a", "type": "SUPERSEDES"})
    lines = query.support_chain(ldg, "CLM:c:a")
    assert lines[0] == "CHAIN_STATUS: CHAIN_INCOMPLETE"  # 不崩、有界


def test_history_vs_default(tmp_path):
    ldg = seeded(tmp_path)
    assert "REFUTES" not in "\n".join(query.claim_block(ldg, "CLM:store-sales:zero-fill"))
    hist = "\n".join(query.claim_block(ldg, "CLM:store-sales:zero-fill", history=True))
    assert "RETRACTED" in hist and "<-REFUTES-- RES:store-sales:v2" in hist


def test_rev_follow_pairs_are_ontology_legal():
    pairs = {(src, rel) for src, rels in query.REV_FOLLOW.items() for rel, _ in rels}
    matrix = onto_mod.endpoint_matrix(ONTO)
    for src, rel in pairs:
        assert rel in matrix, (src, rel)  # 关系存在；方向细则由 chain 测试覆盖
