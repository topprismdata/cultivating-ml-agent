"""Unified ledger write entry. Semantics (this module) + persistence (Task 7)."""
import hashlib
import json
import re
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


def plan_digest(plan):
    """同 transaction_id 必须绑定相同事务内容摘要（plan 去 expected_base_sha）。"""
    body = {k: v for k, v in plan.items() if k != "expected_base_sha"}
    return hashlib.sha256(ledger_mod.dumps(body).encode("utf-8")).hexdigest()


_TXID_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")


def _check_txid(txid):
    """TXID_INVALID：transaction_id 会成为 .staging-<txid> 目录名（Windows 保留字符
    : \\/ * ? " < > | 与空白/控制字符会让 mkdir 直接 OSError）。加锁前 fail-closed。"""
    if txid and not _TXID_RE.fullmatch(str(txid)):
        raise ledger_mod.LedgerError(
            f"TXID_INVALID: transaction_id must match ^[A-Za-z0-9._-]{{1,120}}$, got {txid!r}")


def apply_plan(plan, kb_root=None):
    txid = plan.get("transaction_id")
    if not txid:
        return _result(None, None, "REJECTED_PRE_COMMIT", "TXID_REQUIRED")
    _check_txid(txid)
    d = ledger_mod._data(kb_root)
    with ledger_mod.lock(kb_root):
        return _apply_locked(plan, kb_root, txid, d)


def _apply_locked(plan, kb_root, txid, d):
    digest = plan_digest(plan)
    logged = ledger_mod._tx_entry(d, txid)
    if logged:
        if logged.get("plan_digest") != digest:
            return _result(logged.get("previous_sha"), None, "REJECTED_PRE_COMMIT", "TXID_REUSE_CONFLICT")
        return {"committed": True, "state": "COMMITTED_IDEMPOTENT", "reason": None,
                "previous_sha": logged["previous_sha"], "new_sha": logged["new_sha"], "findings": []}
    ledger_mod._recover_locked(kb_root)
    # 恢复可能刚补记 COMMITTED_RECOVERED（回执丢失窗口）——必须在 BASE_SHA 检查前重新查账
    logged = ledger_mod._tx_entry(d, txid)
    if logged:
        if logged.get("plan_digest") != digest:
            return _result(logged.get("previous_sha"), None, "REJECTED_PRE_COMMIT", "TXID_REUSE_CONFLICT")
        return {"committed": True, "state": "COMMITTED_IDEMPOTENT", "reason": None,
                "previous_sha": logged["previous_sha"], "new_sha": logged["new_sha"], "findings": []}
    previous = ledger_mod.ledger_identity_sha(kb_root)
    if plan.get("expected_base_sha") != previous:
        return _result(previous, None, "REJECTED_PRE_COMMIT", "BASE_SHA_CONFLICT")

    ldg = ledger_mod._load_unlocked(kb_root)  # 已持锁 + 已恢复
    onto = onto_mod.load_ontology(kb_root)
    vocab = onto_mod.load_state_vocab(kb_root)
    try:
        staged = _build_staged(ldg, plan, onto, vocab, kb_root)
    except CommitRefused as e:
        return _result(previous, None, "REJECTED_PRE_COMMIT", e.reason, e.findings)

    payloads = ledger_mod.serialize(staged)
    new_sha = ledger_mod.identity_from_bytes(payloads)
    if ledger_mod.ledger_identity_sha(kb_root) != previous:  # TOCTOU 收窄
        return _result(previous, None, "REJECTED_PRE_COMMIT", "BASE_MOVED")

    staging = d / (".staging-" + txid)
    staging.mkdir(parents=True, exist_ok=True)
    files = []
    for stem in ledger_mod.FILES:
        raw = payloads[stem].encode("utf-8")
        with (staging / f"{stem}.jsonl").open("wb") as fh:
            fh.write(raw)
        files.append({"name": f"{stem}.jsonl", "bytes": len(raw),
                      "sha256": hashlib.sha256(raw).hexdigest()})
    marker = {"transaction_id": txid, "plan_digest": digest, "previous_sha": previous,
              "new_sha": new_sha, "staging": staging.name, "files": files}
    with (d / (".commit-" + txid + ".json")).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(ledger_mod.dumps(marker))

    try:
        for stem in ledger_mod.FILES:
            ledger_mod.os_replace(staging / f"{stem}.jsonl", d / f"{stem}.jsonl")
    except OSError:
        return _result(previous, None, "INTERRUPTED_PENDING_RECOVERY", "SWAP_INTERRUPTED")
    ledger_mod._log_tx(d, {"transaction_id": txid, "plan_digest": digest, "previous_sha": previous,
                           "new_sha": new_sha, "status": "COMMITTED"})
    (d / (".commit-" + txid + ".json")).unlink()
    import shutil as _sh
    _sh.rmtree(staging, ignore_errors=True)
    return {"committed": True, "state": "COMMITTED", "reason": None,
            "previous_sha": previous, "new_sha": new_sha, "findings": []}


def _result(previous, new, state, reason=None, findings=None):
    return {"committed": state in ("COMMITTED", "COMMITTED_IDEMPOTENT"), "state": state,
            "reason": reason, "previous_sha": previous, "new_sha": new, "findings": findings or []}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--expected-sha", required=True)
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    with open(args.plan, encoding="utf-8") as fh:
        plan = json.load(fh)
    plan["expected_base_sha"] = args.expected_sha
    result = apply_plan(plan, args.kb_root)
    print(ledger_mod.dumps({k: v for k, v in result.items()}))
    for f in result["findings"]:
        print(f)
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
