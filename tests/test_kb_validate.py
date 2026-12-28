"""tests/test_kb_validate.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import ledger  # noqa: E402
import ontology as onto_mod  # noqa: E402
import validate as val  # noqa: E402
import kb_fixtures as fx  # noqa: E402

ONTO = onto_mod.load_ontology(ROOT)
VOCAB = onto_mod.load_state_vocab(ROOT)


def seeded(tmp_path):
    import test_kb_ledger as L
    d = L.scaffold(tmp_path)
    L.write_rows(d, {"knowledge": [fx.claim_ffill(), fx.claim_zero_fill()],
                     "domain": [fx.scope_entity(), fx.metric_def(), fx.val_protocol()],
                     "evaluations": [fx.res(2.67192, "v1"), fx.res(2.83107, "v2"), fx.res(1.90248, "v3")],
                     "experiments": [fx.plan_entity(), fx.run_entity()],
                     "relations": fx.seed_relations()})
    return ledger.load_ledger(tmp_path)


def codes(findings):
    return {f.code for f in findings}


def test_seed_clean(tmp_path):
    fs = val.validate_ledger(seeded(tmp_path), ONTO, VOCAB)
    assert [val.fmt(f) for f in fs if f.severity == "HARD"] == []


def test_bad_prefix(tmp_path):
    ldg = seeded(tmp_path)
    bad = fx.scope_entity(); bad["id"] = "XXX:store-sales:weird"
    ldg.entities.pop("SCP:store-sales:ffill-fix"); ldg.add_entity(bad, "domain")
    assert "BAD_PREFIX" in codes(val.validate_ledger(ldg, ONTO, VOCAB))


def test_ref_missing_target(tmp_path):
    ldg = seeded(tmp_path)
    ldg.entities.pop("SCP:store-sales:ffill-fix")
    assert "REF_MISSING_TARGET" in codes(val.validate_ledger(ldg, ONTO, VOCAB))


def test_ref_bad_type(tmp_path):
    ldg = seeded(tmp_path)
    bad = fx.claim_ffill(); bad["scope_ref"] = "MET:store-sales:rmsle"  # 指向非 Scope
    ldg.entities.pop(bad["id"]); ldg.add_entity(bad, "knowledge")
    assert "REF_BAD_TYPE" in codes(val.validate_ledger(ldg, ONTO, VOCAB))


def test_bad_vocab_and_missing_field(tmp_path):
    ldg = seeded(tmp_path)
    bad = dict(fx.claim_ffill(), claim_type="GUESS_CLAIM"); del bad["limitations"]
    ldg.entities.pop(bad["id"]); ldg.add_entity(bad, "knowledge")
    c = codes(val.validate_ledger(ldg, ONTO, VOCAB))
    assert {"BAD_VOCAB", "MISSING_FIELD"} <= c


def test_supersedes_cycle(tmp_path):
    ldg = seeded(tmp_path)
    a = {"id": "CLM:t:a", "type": "Claim", "statement": "a", "claim_type": "MECHANISM_CLAIM",
         "scope_ref": "SCP:store-sales:ffill-fix", "limitations": "t", "lifecycle_status": "ACTIVE",
         "support_state": "UNSUPPORTED"}
    b = dict(a, id="CLM:t:b", statement="b")
    ldg.add_entity(a, "knowledge"); ldg.add_entity(b, "knowledge")
    ldg.add_relation({"from": "CLM:t:a", "to": "CLM:t:b", "type": "SUPERSEDES"})
    ldg.add_relation({"from": "CLM:t:b", "to": "CLM:t:a", "type": "SUPERSEDES"})
    assert "REL_CYCLE" in codes(val.validate_ledger(ldg, ONTO, VOCAB))


def test_supersedes_diamond_is_not_a_cycle(tmp_path):
    """无环菱形 DAG（合流）不得被误报 REL_CYCLE。"""
    ldg = seeded(tmp_path)
    base = {"type": "Claim", "claim_type": "MECHANISM_CLAIM",
            "scope_ref": "SCP:store-sales:ffill-fix", "limitations": "t",
            "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED"}
    for n in ("a", "b", "c", "d"):
        ldg.add_entity(dict(base, id=f"CLM:d:{n}", statement=n), "knowledge")
    for frm, to in (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")):
        ldg.add_relation({"from": f"CLM:d:{frm}", "to": f"CLM:d:{to}", "type": "SUPERSEDES"})
    assert "REL_CYCLE" not in codes(val.validate_ledger(ldg, ONTO, VOCAB))


def test_dup_rel_self_loop_missing_endpoint(tmp_path):
    ldg = seeded(tmp_path)
    ldg.add_relation({"from": "RES:store-sales:v3", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    ldg.add_relation({"from": "CLM:store-sales:ffill-fix", "to": "CLM:store-sales:ffill-fix", "type": "SUPERSEDES"})
    ldg.add_relation({"from": "RES:store-sales:v9", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    c = codes(val.validate_ledger(ldg, ONTO, VOCAB))
    assert {"DUP_REL", "REL_SELF_LOOP", "REL_MISSING_ENDPOINT"} <= c


def test_wrong_file_and_missing_file(tmp_path):
    ldg = seeded(tmp_path)
    ldg.entity_file["CLM:store-sales:ffill-fix"] = "domain"
    ldg.missing_files.append("learning")
    c = codes(val.validate_ledger(ldg, ONTO, VOCAB))
    assert {"WRONG_FILE", "MISSING_FILE"} <= c


def test_cli(tmp_path, capsys):
    seeded(tmp_path)
    assert val.main(["--kb-root", str(tmp_path)]) == 0
    assert "OK 10 entities 6 relations" in capsys.readouterr().out


def test_art_unobtainable_sha_mismatch_and_revision_missing(tmp_path):
    import hashlib
    import test_kb_ledger as L
    d = L.scaffold(tmp_path)
    (tmp_path / "lesson.md").write_bytes(b"hello\n")  # 字节写入：避免 Windows 文本模式 CRLF 翻译
    good = {"id": "ART:t:ok", "type": "EvidenceArtifact", "path": "lesson.md",
            "sha256": hashlib.sha256(b"hello\n").hexdigest(), "role": "LESSON_DOC"}
    bad_sha = dict(good, id="ART:t:badsha", sha256="0" * 64)
    missing = dict(good, id="ART:t:missing", path="nope.md")
    norev = dict(good, id="ART:t:norev", recoverable_from="git")
    L.write_rows(d, {"assets": [good, bad_sha, missing, norev]})
    fs = val.validate_ledger(ledger.load_ledger(tmp_path), ONTO, VOCAB, kb_root=tmp_path)
    c = codes(fs)
    assert {"ART_SHA_MISMATCH", "ART_UNOBTAINABLE", "ART_REVISION_MISSING"} <= c
    assert not [f for f in fs if f.code.startswith("ART_") and "t:ok" in f.message]


def test_art_git_revision_consistency(tmp_path):
    import hashlib
    import subprocess
    import test_kb_ledger as L
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    doc = tmp_path / "lesson.md"
    doc.write_bytes(b"lesson v1\n")  # 字节写入：避免 Windows CRLF 翻译改变内容哈希
    subprocess.run(["git", "-C", str(tmp_path), "add", "lesson.md"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-q", "-m", "doc"], check=True)
    rev = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    d = L.scaffold(tmp_path)
    good = {"id": "ART:t:good", "type": "EvidenceArtifact", "path": "lesson.md",
            "sha256": hashlib.sha256(b"lesson v1\n").hexdigest(), "role": "LESSON_DOC",
            "recoverable_from": "git", "revision": rev}
    L.write_rows(d, {"assets": [good]})
    fs = val.validate_ledger(ledger.load_ledger(tmp_path), ONTO, VOCAB, kb_root=tmp_path)
    assert not [f for f in fs if f.severity == "HARD"]
    doc.write_bytes(b"lesson v2\n")  # working tree changes, git blob stays v1
    L.write_rows(d, {"assets": [dict(good, id="ART:t:drift",
                                     sha256=hashlib.sha256(b"lesson v2\n").hexdigest())]})
    c = codes(val.validate_ledger(ledger.load_ledger(tmp_path), ONTO, VOCAB, kb_root=tmp_path))
    assert "ART_REVISION_MISMATCH" in c


def test_shallow_clone_marks_git_revision_unchecked_not_hard(tmp_path):
    """CI checks out shallow (fetch-depth 1): old revisions aren't in the clone.
    ART_REVISION_MISMATCH must not fire there; degrade to WARN ART_GIT_UNCHECKED."""
    import hashlib
    import subprocess
    import test_kb_ledger as L
    src = tmp_path / "src"
    src.mkdir()
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    doc = src / "lesson.md"
    doc.write_bytes(b"lesson v1\n")
    subprocess.run(["git", "-C", str(src), "add", "lesson.md"], check=True)
    subprocess.run(["git", "-C", str(src), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-q", "-m", "v1"], check=True)
    rev1 = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    doc.write_bytes(b"lesson v2\n")
    subprocess.run(["git", "-C", str(src), "add", "lesson.md"], check=True)
    subprocess.run(["git", "-C", str(src), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-q", "-m", "v2"], check=True)
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", src.as_uri(), str(shallow)], check=True)
    d = L.scaffold(shallow)
    art = {"id": "ART:t:shallow", "type": "EvidenceArtifact", "path": "lesson.md",
           "sha256": hashlib.sha256(b"lesson v2\n").hexdigest(), "role": "LESSON_DOC",
           "recoverable_from": "git", "revision": rev1}
    L.write_rows(d, {"assets": [art]})
    fs = val.validate_ledger(ledger.load_ledger(shallow), ONTO, VOCAB, kb_root=shallow)
    c = codes(fs)
    assert "ART_GIT_UNCHECKED" in c
    assert "ART_REVISION_MISMATCH" not in c
    assert not val.has_hard(fs), [val.fmt(f) for f in fs if f.severity == "HARD"]


def test_streamed_sha256_matches_one_shot_digest(tmp_path):
    """_sha256_file streams in chunks (188 MB ART no longer loads whole into
    RAM); it must return exactly the digest of sha256(file bytes)."""
    import hashlib
    data = bytes(range(256)) * 1000  # 256 KB, spans several chunks below
    p = tmp_path / "blob.bin"
    p.write_bytes(data)
    assert val._sha256_file(p, chunk=1024) == hashlib.sha256(data).hexdigest()
    assert val._sha256_file(p) == hashlib.sha256(data).hexdigest()
