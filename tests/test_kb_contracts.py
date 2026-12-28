"""tests/test_kb_contracts.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import path  # noqa: E402


def test_kernel_contracts_sections():
    kc = json.loads(path.kernel_contracts_path().read_text(encoding="utf-8"))
    lf = kc["ledger_format"]
    assert lf["identity"] == "manifest-v1"
    assert lf["strict_parse"] == {"reject_duplicate_keys": True, "reject_nan_infinity": True, "root_must_be_object": True}
    tx = kc["transaction"]
    assert set(tx["states"]) == {"REJECTED_PRE_COMMIT", "INTERRUPTED_PENDING_RECOVERY", "COMMITTED", "COMMITTED_IDEMPOTENT"}
    assert "under lock" in tx["recovery"]["runs"]
    adm = tx["admission"]
    assert "SUPPORTS" in adm["to_SUPPORTED"] and adm["to_VERIFIED"].startswith("VERIFIED_LOCKED_P1")
    assert "REFUTES" in adm["to_REFUTED"] and "reinstate_basis" in adm["REFUTED_to_SUPPORTED"]
    q = kc["query"]
    assert set(q["views"]) == {"active_claim_ids", "default_visible_claim_ids", "actionable_claim_ids"}
    assert set(q["support_chain_statuses"]) == {"CHAIN_COMPLETE", "CHAIN_INCOMPLETE", "UNSUPPORTED"}
    assert "结构完整" in q["chain_complete_disclaimer"] and "不代表" in q["chain_complete_disclaimer"]
    assert adm["applies_to"] == ["support_updates", "add_entities", "final_staged_graph"]
    assert adm["qualifying_evidence"]["MetricResult"]["equals"] == "AVAILABLE"
    rec = tx["recovery"]
    assert rec["corrupt_marker"] == "FAIL_CLOSED"
    assert "per_file_target_sha256" in rec["verify"]
    assert tx["lock"]["path"] == "kb/data/.lock"
    assert "stale" in tx["lock"] and "NEVER force-delete" in tx["lock"]["stale"]
    assert tx["lock"]["guard"]["path"] == "kb/data/.lock.reclaim"
    assert "only the guard holder" in tx["lock"]["guard"]["policy"]
    assert "RECLAIM_RACE" in tx["lock"]["changed_owner"]
    assert tx["durability_scope"]["process_crash"].startswith("GUARANTEED")
    assert "NOT_GUARANTEED" in tx["durability_scope"]["power_loss"]
    assert tx["marker_fields"] == ["transaction_id", "plan_digest", "previous_sha", "new_sha", "staging", "files"]
    assert tx["same_txid_digest_binding"] == "TXID_REUSE_CONFLICT"
    assert tx["tx_log_statuses"]["committed"] == ["COMMITTED", "COMMITTED_RECOVERED"]
    assert adm["qualifying_evidence"]["EvidenceArtifact"]["and"].startswith("OBTAINABLE")
    assert kc["artifact_integrity"]["validate_checks"] == [
        "ART_UNOBTAINABLE", "ART_SHA_MISMATCH", "ART_REVISION_MISSING", "ART_REVISION_MISMATCH"]


def test_belief_weights_uncalibrated():
    w = json.loads(path.belief_weights_path().read_text(encoding="utf-8"))
    assert w["profile"] == "ML_BELIEF_V0_UNCALIBRATED" and w["status"] == "UNCALIBRATED"
    assert w["w_max"] == 4.0 and w["humility_floor_u"] == 0.2
    assert w["independence_group_dedup"] is True
    assert "不得解释为校准概率" in w["note"]


def test_f2r_protocol():
    p = json.loads(path.f2r_protocol_path().read_text(encoding="utf-8"))
    assert p["nature"] == "RETROSPECTIVE_DIAGNOSTIC"
    assert set(p["coding_categories"]) == {"USEFUL", "NON_USEFUL", "INDETERMINATE"}
    assert len(p["prohibits"]) >= 3
