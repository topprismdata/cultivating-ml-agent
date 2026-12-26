"""Unified ledger write entry. Semantics (this module) + persistence (Task 7)."""
import hashlib
import json
import sys
from pathlib import Path

import ledger as ledger_mod
import ontology as onto_mod
import path
import validate as validate_mod

EVIDENCE_REL = {"to_SUPPORTED": "SUPPORTS", "to_REFUTED": "REFUTES"}
_HEX64 = "0123456789abcdef"


class CommitRefused(Exception):
    def __init__(self, reason, findings=None):
        super().__init__(reason)
        self.reason, self.findings = reason, findings or []


def _art_obtainable(ent, kb_root=None):
    """R3-02: recorded sha256 alone is not evidence — the file must exist and match."""
    base = Path(kb_root) if kb_root is not None else path.kb_root()
    apath = Path(ent.get("path", ""))
    if not apath.is_absolute():
        apath = base / apath
    return apath.is_file() and hashlib.sha256(apath.read_bytes()).hexdigest() == ent.get("sha256")


def _qualifies(src, kb_root=None):
    """qualifying_evidence predicate — frozen in kernel-contracts.transaction.admission."""
    t = src.get("type")
    if t == "MetricResult":
        return src.get("evidence_state") == "AVAILABLE"
    if t == "EvidenceArtifact":
        s = src.get("sha256")
        if not (isinstance(s, str) and len(s) == 64 and all(c in _HEX64 for c in s)):
            return False
        return _art_obtainable(src, kb_root)
    if t == "LiteratureSource":
        return src.get("verify_state") == "VERIFIED"
    if t == "LeaderboardSnapshot":
        return bool(str(src.get("score", "")).strip())
    if t == "Submission":
        return bool(src.get("prediction_artifact_ref"))
    return False  # ExperimentRun / LearningResource 等不是合格证据源


def _qualifying_evidence_edges(staged, claim_id, rel_type, kb_root=None):
    out = []
    for r in staged.relations:
        if r["type"] == rel_type and r["to"] == claim_id:
            src = staged.entities.get(r["from"])
            if src is not None and _qualifies(src, kb_root):
                out.append(r)
    return out


def _check_admission(staged, claim_id, cur_state, frm_state=None, reinstate_basis=None, kb_root=None):
    if cur_state == "VERIFIED":
        raise CommitRefused("VERIFIED_LOCKED_P1", [claim_id])
    if frm_state == "REFUTED" and cur_state == "SUPPORTED" and not reinstate_basis:
        raise CommitRefused("REINSTATE_BASIS_REQUIRED", [claim_id])
    edge = EVIDENCE_REL.get("to_" + cur_state)
    if edge is not None and not _qualifying_evidence_edges(staged, claim_id, edge, kb_root):
        raise CommitRefused("ADMISSION_FAILED", [f"{claim_id} needs qualifying {edge} edge"])


def _build_staged(ldg, plan, onto, vocab, kb_root=None):
    staged = ledger_mod.Ledger()
    staged.missing_files = list(ldg.missing_files)
    for eid, ent in ldg.entities.items():
        staged.add_entity(dict(ent), ldg.entity_file[eid])
    staged.relations = [dict(r) for r in ldg.relations]

    for rel in plan.get("add_relations", []):
        staged.add_relation(dict(rel))

    created_claims = []
    for ent in plan.get("add_entities", []):
        stem = onto_mod.type_to_file(onto).get(ent.get("type"))
        if stem is None:
            raise CommitRefused("UNKNOWN_TYPE", [f"{ent.get('id')} type={ent.get('type')!r}"])
        if ent["type"] == "EvidenceArtifact" and ent["id"] in staged.entities:
            old = staged.entities[ent["id"]]
            if old.get("sha256") != ent.get("sha256") or old.get("path") != ent.get("path"):
                raise CommitRefused("ART_IDENTITY_CONFLICT", [ent["id"]])
        staged.add_entity(dict(ent), stem)
        if ent["type"] == "Claim":
            created_claims.append(ent["id"])

    for upd in plan.get("lifecycle_updates", []) + plan.get("support_updates", []):
        ent = staged.entities.get(upd["id"])
        if ent is None:
            raise CommitRefused("UNKNOWN_ENTITY", [upd["id"]])
        field, frm, to = upd["field"], upd.get("from"), upd["to"]
        if ent.get(field) != frm:
            raise CommitRefused("ILLEGAL_TRANSITION", [f"{upd['id']} {field}={ent.get(field)!r}"])
        spec = vocab.get(field, {}).get("transitions", {})
        if to not in spec.get(frm, []):
            raise CommitRefused("ILLEGAL_TRANSITION", [f"{field}: {frm}->{to}"])
        ent[field] = to
        if field == "support_state":
            _check_admission(staged, upd["id"], to, frm_state=frm,
                             reinstate_basis=upd.get("reinstate_basis"), kb_root=kb_root)

    for cid in created_claims:  # 准入覆盖新建 Claim（PLAN-R2 B03-R2），在最终暂存全图上判定
        _check_admission(staged, cid, staged.entities[cid].get("support_state"), kb_root=kb_root)

    findings = validate_mod.validate_ledger(staged, onto, vocab, kb_root)
    hard = [validate_mod.fmt(f) for f in findings if f.severity == validate_mod.HARD]
    if hard:
        raise CommitRefused("VALIDATION_FAILED", hard)
    return staged


def main(argv=None):  # CLI 在 Task 7 补全持久化后启用
    print("persistence lands in Task 7")
    return 2


if __name__ == "__main__":
    sys.exit(main())
