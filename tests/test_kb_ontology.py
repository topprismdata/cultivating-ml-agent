"""tests/test_kb_ontology.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import ontology  # noqa: E402

EXPECTED_TYPES = {
    "Competition", "MLTask", "DatasetSnapshot", "FeatureSet", "ValidationProtocol",
    "MetricDefinition", "ExperimentPlan", "ExperimentRun", "EvidenceArtifact",
    "MetricResult", "Submission", "LeaderboardSnapshot", "ModelAsset", "Claim",
    "Scope", "Hypothesis", "Decision", "Skill", "LiteratureSource",
    "LearningResource", "PolicyAsset", "Authority",
}
EXPECTED_RELS = {"SUPPORTS", "REFUTES", "SUPERSEDES", "PRODUCES", "DEPENDS_ON",
                 "YIELDS_KNOWLEDGE", "DERIVED_FROM", "APPLIES_TO", "MEASURED_UNDER", "EVOLVED_INTO"}


def test_types_and_relations():
    o = ontology.load_ontology()
    assert set(o["types"]) == EXPECTED_TYPES
    assert set(o["relations"]) == EXPECTED_RELS


def test_prefix_matches_id_namespace():
    o = ontology.load_ontology()
    assert o["types"]["Claim"]["prefix"] == "CLM"
    assert o["types"]["LeaderboardSnapshot"]["prefix"] == "LB"
    assert o["format"]["identity"] == "manifest-v1"


def test_ref_fields_structural_contract():
    o = ontology.load_ontology()
    assert ontology.ref_fields(o, "Claim") == {"scope_ref": "Scope"}
    assert ontology.ref_fields(o, "MetricResult") == {"protocol_ref": "ValidationProtocol"}
    assert ontology.ref_fields(o, "Submission") == {
        "competition_ref": "Competition", "run_ref": "ExperimentRun",
        "prediction_artifact_ref": "EvidenceArtifact"}
    assert ontology.ref_fields(o, "Scope") == {}


def test_endpoint_matrix_pairs_known():
    o = ontology.load_ontology()
    for rel, pairs in ontology.endpoint_matrix(o).items():
        for frm, to in pairs:
            assert frm in EXPECTED_TYPES and to in EXPECTED_TYPES


def test_cycle_prone_relations_flagged():
    o = ontology.load_ontology()
    assert o["relations"]["SUPERSEDES"]["same_type_only"] is True
    assert o["relations"]["EVOLVED_INTO"]["same_type_only"] is True
