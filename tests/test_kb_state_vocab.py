"""tests/test_kb_state_vocab.py — B01 合同：状态词表与转换表自洽。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import path  # noqa: E402


def _vocab():
    return json.loads(path.state_vocab_path().read_text(encoding="utf-8"))


def test_lifecycle_values_and_transitions_closed():
    v = _vocab()["lifecycle_status"]
    assert set(v["values"]) == {"ACTIVE", "SUPERSEDED", "RETRACTED", "ARCHIVED"}
    for frm, targets in v["transitions"].items():
        assert frm in v["values"]
        for to in targets:
            assert to in v["values"]
    assert v["transitions"]["SUPERSEDED"] == []


def test_support_state_transitions_closed():
    v = _vocab()["support_state"]
    assert set(v["values"]) == {"UNSUPPORTED", "SUPPORTED", "VERIFIED", "REFUTED"}
    for frm, targets in v["transitions"].items():
        for to in targets:
            assert to in v["values"]
    assert "UNSUPPORTED" in v["transitions"]["SUPPORTED"]


def test_claim_type_evidence_state_sub_purpose():
    v = _vocab()
    assert len(v["claim_type"]) == 5
    assert len(v["evidence_state"]) == 6
    assert v["submission_purpose"] == ["OFFICIAL", "TECHNICAL_VERIFICATION"]


def test_lit_audit_mapping_covers_all_verdicts():
    m = _vocab()["lit_audit_mapping"]
    assert set(m) == {"FOUND", "MISMATCH", "NOT_FOUND", "BLOCKED", "BAD_KEY", "NO_INDEX"}
    assert set(_vocab()["verify_state"]) == set(m.values())
