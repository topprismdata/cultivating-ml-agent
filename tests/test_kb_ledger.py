"""tests/test_kb_ledger.py"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import ledger  # noqa: E402
import kb_fixtures as fx  # noqa: E402


def scaffold(tmp_path):
    d = tmp_path / "kb" / "data"
    d.mkdir(parents=True)
    for f in ledger.FILES:
        (d / f"{f}.jsonl").write_bytes(b"")
    return d


def write_rows(d, rows):
    for stem, objs in rows.items():
        with (d / f"{stem}.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            for o in objs:
                fh.write(ledger.dumps(o) + "\n")


def test_load_empty_scaffold(tmp_path):
    scaffold(tmp_path)
    ldg = ledger.load_ledger(tmp_path)
    assert ldg.entities == {} and ldg.relations == [] and ldg.missing_files == []


def test_load_seed_and_identity_changes_with_content(tmp_path):
    d = scaffold(tmp_path)
    write_rows(d, {"knowledge": [fx.claim_ffill()], "domain": [fx.scope_entity()]})
    s1 = ledger.ledger_identity_sha(tmp_path)
    write_rows(d, {"learning": [dict(fx.scope_entity(), id="LRN:x:y", type="LearningResource",
                                     source_kind="lesson", verbatim_path="kb/README.md",
                                     origin="SELF", independence_group="g1")]})
    assert ledger.ledger_identity_sha(tmp_path) != s1


def test_identity_is_order_independent(tmp_path):
    d1, d2 = scaffold(tmp_path / "a"), scaffold(tmp_path / "b")
    ents = [fx.claim_ffill(), fx.scope_entity(), fx.metric_def()]
    write_rows(d1, {"knowledge": [ents[0]], "domain": [ents[1], ents[2]]})   # 顺序 1
    write_rows(d2, {"knowledge": [ents[0]], "domain": [ents[2], ents[1]]})   # 域内不同顺序
    # 原始字节身份绑定磁盘内容（有意如此）；逻辑顺序无关由 serialize 规范化保证
    s1 = ledger.identity_from_bytes(ledger.serialize(ledger.load_ledger(tmp_path / "a")))
    s2 = ledger.identity_from_bytes(ledger.serialize(ledger.load_ledger(tmp_path / "b")))
    assert s1 == s2


def test_strict_parse_rejects_duplicate_keys(tmp_path):
    d = scaffold(tmp_path)
    (d / "knowledge.jsonl").write_text(
        '{"id":"CLM:a:b","type":"Claim","id":"CLM:a:b"}\n', encoding="utf-8")
    try:
        ledger.load_ledger(tmp_path)
        assert False, "expected LedgerError"
    except ledger.LedgerError as e:
        assert "duplicate" in str(e)


def test_strict_parse_rejects_nan_and_bad_root(tmp_path):
    d = scaffold(tmp_path)
    (d / "knowledge.jsonl").write_text('{"id":"CLM:a:b","score":NaN}\n', encoding="utf-8")
    try:
        ledger.load_ledger(tmp_path)
        assert False, "expected LedgerError for NaN"
    except ledger.LedgerError as e:
        assert "malformed" in str(e) and "NaN" in str(e)
    (d / "knowledge.jsonl").write_text('"just a string"\n', encoding="utf-8")
    try:
        ledger.load_ledger(tmp_path)
        assert False, "expected LedgerError for non-object root"
    except ledger.LedgerError as e:
        assert "root" in str(e)


def test_missing_file_reported(tmp_path):
    d = scaffold(tmp_path)
    (d / "learning.jsonl").unlink()
    ldg = ledger.load_ledger(tmp_path)
    assert ldg.missing_files == ["learning"]


def test_corrupt_marker_fails_closed(tmp_path):
    d = scaffold(tmp_path)
    bad = d / ".commit-tx-bad.json"
    bad.write_text("{not json", encoding="utf-8")
    try:
        ledger.load_ledger(tmp_path)
        assert False, "expected LedgerError"
    except ledger.LedgerError as e:
        assert "CORRUPT_MARKER" in str(e)
    assert bad.exists()  # fail-closed: marker is kept, not deleted


def test_unrecoverable_mixed_state_fails_closed(tmp_path):
    import hashlib
    d = scaffold(tmp_path)
    (d / "knowledge.jsonl").write_text("tampered\n", encoding="utf-8")  # 既非旧也非新
    files = []
    for s in ledger.FILES:
        content = b"" if s != "knowledge" else b'{"id":"CLM:a:new","type":"Claim"}\n'
        files.append({"name": f"{s}.jsonl", "bytes": len(content),
                      "sha256": hashlib.sha256(content).hexdigest()})
    marker = {"transaction_id": "tx-mix", "plan_digest": "d", "previous_sha": "p", "new_sha": "n",
              "staging": ".staging-tx-mix", "files": files}
    (d / ".commit-tx-mix.json").write_text(ledger.dumps(marker), encoding="utf-8")
    try:
        ledger.load_ledger(tmp_path)
        assert False, "expected LedgerError"
    except ledger.LedgerError as e:
        assert "UNRECOVERABLE_MIXED_STATE" in str(e)
    assert (d / ".commit-tx-mix.json").exists()


def test_stdlib_only_imports():
    import ast
    allowed = {"hashlib", "json", "shutil", "sys", "pathlib", "re", "os", "argparse", "time",
               "ctypes", "subprocess", "collections", "path", "ledger", "kb_commit", "ontology",
               "validate", "query", "build"}
    for py in sorted((ROOT / "scripts" / "kb").glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module.split(".")[0]] if node.module else []
            else:
                continue
            for n in names:
                assert n in allowed, f"{py.name}: forbidden import {n}"


def test_stale_lock_from_dead_subprocess_is_reclaimed(tmp_path):
    import subprocess
    d = scaffold(tmp_path)
    code = (
        "import os, sys; sys.path.insert(0, %r); import ledger; "
        "ctx = ledger.lock(%r); os._exit(7)" % (str(ROOT / "scripts" / "kb"), str(tmp_path))
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert proc.returncode == 7
    assert (d / ".lock").exists()  # dead process left its lock behind
    ldg = ledger.load_ledger(tmp_path)  # stale lock reclaimed safely, ledger readable
    assert ldg.entities == {}
    assert not (d / ".lock").exists()


def test_live_lock_is_not_stolen(tmp_path, monkeypatch):
    scaffold(tmp_path)
    monkeypatch.setenv("KB_LOCK_TIMEOUT", "0.3")
    with ledger.lock(tmp_path):
        try:
            ledger.lock(tmp_path)
            assert False, "expected LOCK_TIMEOUT"
        except ledger.LedgerError as e:
            assert "LOCK_TIMEOUT" in str(e)


def test_reclaim_never_removes_lock_that_changed_owner(tmp_path):
    """P1-FINAL-01：判定 stale 到 rename 之间锁被换属主 → 不得删除/吞掉新锁。"""
    import json
    d = scaffold(tmp_path)
    lf = d / ".lock"
    dead_bytes = json.dumps({"pid": 999999, "started": "1"}).encode("utf-8")
    live_bytes = json.dumps({"pid": os.getpid(), "started": ledger._proc_start_token(os.getpid())}).encode("utf-8")
    # 模拟：判定时是 dead 内容，真正 rename 前被另一进程换成存活锁
    lf.write_bytes(live_bytes)
    reclaimed = ledger._reclaim_stale_lock(lf, dead_bytes)
    assert reclaimed is False
    assert lf.exists() and lf.read_bytes() == live_bytes  # 新属主的锁必须完好
    assert not list(d.glob(".lock.stale-*"))  # 无残留


def test_concurrent_stale_lock_reclaim_is_mutually_exclusive(tmp_path):
    """两个以上独立进程同时回收同一失效锁并持锁：互斥始终成立（无 START/START 重叠）。"""
    import subprocess
    scaffold(tmp_path)
    code_dead = ("import os, sys; sys.path.insert(0, %r); import ledger; "
                 "ctx = ledger.lock(%r); os._exit(7)" % (str(ROOT / "scripts" / "kb"), str(tmp_path)))
    assert subprocess.run([sys.executable, "-c", code_dead], capture_output=True).returncode == 7
    events = tmp_path / "events.log"
    child = (
        "import os, sys, time\n"
        "sys.path.insert(0, %r)\n"
        "import ledger\n"
        "for _ in range(3):\n"
        "    with ledger.lock(%r):\n"
        "        with open(%r, 'a') as fh:\n"
        "            fh.write('START %%d\\n' %% os.getpid()); fh.flush()\n"
        "        time.sleep(0.05)\n"
        "        with open(%r, 'a') as fh:\n"
        "            fh.write('END %%d\\n' %% os.getpid()); fh.flush()\n"
        % (str(ROOT / "scripts" / "kb"), str(tmp_path), str(events), str(events))
    )
    procs = [subprocess.Popen([sys.executable, "-c", child]) for _ in range(3)]
    for p in procs:
        assert p.wait(timeout=90) == 0
    lines = events.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3 * 3 * 2
    inside = None
    for line in lines:
        kind, pid = line.split()
        if kind == "START":
            assert inside is None, f"overlap: {inside} vs {pid}"
            inside = pid
        else:
            assert inside == pid
            inside = None
    assert inside is None
    assert not (tmp_path / "kb" / "data" / ".lock").exists()


def test_corrupt_lock_fails_closed(tmp_path):
    d = scaffold(tmp_path)
    (d / ".lock").write_text("not-json", encoding="utf-8")
    try:
        ledger.lock(tmp_path)
        assert False, "expected CORRUPT_LOCK"
    except ledger.LedgerError as e:
        assert "CORRUPT_LOCK" in str(e)
    assert (d / ".lock").exists()
