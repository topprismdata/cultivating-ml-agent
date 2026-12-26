"""tests/test_kb_commit_semantics.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import kb_commit  # noqa: E402
import ontology as onto_mod  # noqa: E402
import kb_fixtures as fx  # noqa: E402
import test_kb_validate as V  # noqa: E402  # 复用 seeded()

ONTO = onto_mod.load_ontology(ROOT)
VOCAB = onto_mod.load_state_vocab(ROOT)


def test_supported_requires_support_edge(tmp_path):
    ldg = V.seeded(tmp_path)
    lone = dict(fx.claim_zero_fill(), id="CLM:t:lone", lifecycle_status="ACTIVE", support_state="UNSUPPORTED")
    plan = {"add_entities": [lone], "add_relations": [],
            "support_updates": [{"id": "CLM:t:lone", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False, "expected CommitRefused"
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_supported_ok_with_edge(tmp_path):
    ldg = V.seeded(tmp_path)
    lone = dict(fx.claim_zero_fill(), id="CLM:t:lone", lifecycle_status="ACTIVE", support_state="UNSUPPORTED")
    plan = {"add_entities": [lone],
            "add_relations": [{"from": "RES:store-sales:v1", "to": "CLM:t:lone", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:lone", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    staged = kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
    assert staged.entities["CLM:t:lone"]["support_state"] == "SUPPORTED"


def test_verified_locked(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [], "add_relations": [],
            "support_updates": [{"id": "CLM:store-sales:ffill-fix", "field": "support_state", "from": "SUPPORTED", "to": "VERIFIED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "VERIFIED_LOCKED_P1"


def test_refuted_to_supported_needs_reinstate_basis(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [], "add_relations": [],
            "support_updates": [{"id": "CLM:store-sales:zero-fill", "field": "support_state",
                                 "from": "REFUTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "REINSTATE_BASIS_REQUIRED"


def test_art_identity_conflict(tmp_path):
    ldg = V.seeded(tmp_path)
    art = {"id": "ART:store-sales:lesson", "type": "EvidenceArtifact",
           "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md", "sha256": "aa", "role": "LESSON_DOC"}
    ldg.add_entity(art, "assets")
    conflict = dict(art, sha256="bb")
    plan = {"add_entities": [conflict], "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ART_IDENTITY_CONFLICT"


def test_illegal_transition_refused(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [], "add_relations": [],
            "support_updates": [{"id": "CLM:store-sales:ffill-fix", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "VERIFIED"}]}  # current 实为 SUPPORTED
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ILLEGAL_TRANSITION"


def test_entity_without_edge_cannot_be_created_supported(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [dict(fx.claim_zero_fill(), id="CLM:t:direct",
                                 lifecycle_status="ACTIVE", support_state="SUPPORTED")],
            "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_entity_created_refuted_needs_edge(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [dict(fx.claim_zero_fill(), id="CLM:t:r",
                                 lifecycle_status="ACTIVE", support_state="REFUTED")],
            "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_entity_created_verified_locked(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [dict(fx.claim_zero_fill(), id="CLM:t:v",
                                 lifecycle_status="ACTIVE", support_state="VERIFIED")],
            "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "VERIFIED_LOCKED_P1"


def test_non_qualifying_evidence_source_refused(tmp_path):
    ldg = V.seeded(tmp_path)
    weak = dict(fx.res(1.0, "weak"), id="RES:t:weak", evidence_state="UNKNOWN")
    lone = dict(fx.claim_zero_fill(), id="CLM:t:lone2", lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED")
    plan = {"add_entities": [weak, lone],
            "add_relations": [{"from": "RES:t:weak", "to": "CLM:t:lone2", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:lone2", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_valid_format_but_unobtainable_artifact_refused(tmp_path):
    """R3-02 负对照：64 位合法 sha 但工件文件不存在 → 不是合格证据。"""
    ldg = V.seeded(tmp_path)
    ghost = {"id": "ART:t:ghost", "type": "EvidenceArtifact",
             "path": "does/not/exist.md", "sha256": "a" * 64, "role": "LESSON_DOC"}
    lone = dict(fx.claim_zero_fill(), id="CLM:t:ghost", lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED")
    plan = {"add_entities": [ghost, lone],
            "add_relations": [{"from": "ART:t:ghost", "to": "CLM:t:ghost", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:ghost", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB, kb_root=tmp_path)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_obtainable_artifact_passes_admission(tmp_path):
    import hashlib
    ldg = V.seeded(tmp_path)
    doc = tmp_path / "lesson.md"
    doc.write_bytes(b"real lesson content\n")
    art = {"id": "ART:t:real", "type": "EvidenceArtifact", "path": "lesson.md",
           "sha256": hashlib.sha256(doc.read_bytes()).hexdigest(), "role": "LESSON_DOC"}
    lone = dict(fx.claim_zero_fill(), id="CLM:t:real", lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED")
    plan = {"add_entities": [art, lone],
            "add_relations": [{"from": "ART:t:real", "to": "CLM:t:real", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:real", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    staged = kb_commit._build_staged(ldg, plan, ONTO, VOCAB, kb_root=tmp_path)
    assert staged.entities["CLM:t:real"]["support_state"] == "SUPPORTED"
