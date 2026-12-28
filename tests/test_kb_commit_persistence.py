"""tests/test_kb_commit_persistence.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import kb_commit  # noqa: E402
import ledger  # noqa: E402
import kb_fixtures as fx  # noqa: E402
import test_kb_ledger as L  # noqa: E402


def seeded_root(tmp_path):
    d = L.scaffold(tmp_path)
    L.write_rows(d, {"knowledge": [fx.claim_ffill()],
                     "domain": [fx.scope_entity(), fx.metric_def(), fx.val_protocol()],
                     "evaluations": [fx.res(2.67192, "v1"), fx.res(1.90248, "v3")],
                     "experiments": [fx.plan_entity(), fx.run_entity()],
                     "relations": [r for r in fx.seed_relations() if r["to"] == "CLM:store-sales:ffill-fix"
                                   and r["type"] in ("SUPPORTS", "APPLIES_TO")]})
    return tmp_path


def bare_claim(cid="CLM:t:added"):
    """中性新增主张：UNSUPPORTED 创建（命中准入前不触发证据要求）。"""
    return dict(fx.claim_zero_fill(), id=cid, lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED", statement="测试用新增主张")


def test_txid_invalid_chars_refused_fail_closed(tmp_path):
    """TXID_INVALID: transaction_id 进入 staging 目录名（Windows 禁 : 等保留字符），
    必须在加锁/建目录前 fail-closed 拒绝，而不是 mkdir 阶段 OSError。"""
    root = seeded_root(tmp_path)
    base = ledger.ledger_identity_sha(root)
    for bad in ("tx:colon", "tx/slash", "tx\\back", "tx space", "tx*star", "tx?q", 'tx"q',
                "tx<lt>", "tx|pipe", "tx\nnl", "x" * 121):
        plan = {"transaction_id": bad, "add_entities": [bare_claim()],
                "add_relations": [], "support_updates": []}
        plan["expected_base_sha"] = base
        try:
            kb_commit.apply_plan(plan, root)
        except ledger.LedgerError as e:
            assert "TXID_INVALID" in str(e), (bad, e)
        else:
            raise AssertionError(f"txid {bad!r} was accepted")
    # 且账本未被污染（identity 不变）
    assert ledger.ledger_identity_sha(root) == base


def test_commit_and_idempotent_replay(tmp_path):
    root = seeded_root(tmp_path)
    plan = {"transaction_id": "tx-1", "add_entities": [bare_claim()], "add_relations": [], "support_updates": []}
    plan["expected_base_sha"] = ledger.ledger_identity_sha(root)
    r1 = kb_commit.apply_plan(plan, root)
    assert r1["state"] == "COMMITTED" and r1["committed"] is True
    after = ledger.ledger_identity_sha(root)
    r2 = kb_commit.apply_plan(plan, root)  # 回执丢失重放
    assert r2["state"] == "COMMITTED_IDEMPOTENT"
    assert r2["new_sha"] == r1["new_sha"] == after


def test_stale_base_sha_refuses_unchanged(tmp_path):
    root = seeded_root(tmp_path)
    before = ledger.ledger_identity_sha(root)
    plan = {"transaction_id": "tx-2", "add_entities": [bare_claim()],
            "add_relations": [], "support_updates": [], "expected_base_sha": "0" * 64}
    r = kb_commit.apply_plan(plan, root)
    assert r["state"] == "REJECTED_PRE_COMMIT" and r["reason"] == "BASE_SHA_CONFLICT"
    assert ledger.ledger_identity_sha(root) == before


def test_validation_failure_refuses(tmp_path):
    root = seeded_root(tmp_path)
    before = ledger.ledger_identity_sha(root)
    bad = dict(fx.claim_zero_fill(), id="CLM:t:bad", claim_type="GUESS_CLAIM",
               lifecycle_status="ACTIVE", support_state="UNSUPPORTED")
    plan = {"transaction_id": "tx-3", "add_entities": [bad], "add_relations": [],
            "support_updates": [], "expected_base_sha": ledger.ledger_identity_sha(root)}
    r = kb_commit.apply_plan(plan, root)
    assert r["state"] == "REJECTED_PRE_COMMIT" and r["reason"] == "VALIDATION_FAILED"
    assert ledger.ledger_identity_sha(root) == before


def test_interrupt_mid_swap_recovers_to_new_state(tmp_path, monkeypatch):
    root = seeded_root(tmp_path)
    plan = {"transaction_id": "tx-4", "add_entities": [bare_claim()], "add_relations": [],
            "support_updates": [], "expected_base_sha": ledger.ledger_identity_sha(root)}
    real_replace = kb_commit.ledger_mod.os_replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("simulated crash")
        return real_replace(src, dst)

    monkeypatch.setattr(kb_commit.ledger_mod, "os_replace", flaky)
    r = kb_commit.apply_plan(plan, root)
    assert r["state"] == "INTERRUPTED_PENDING_RECOVERY"
    monkeypatch.undo()
    ldg = ledger.load_ledger(root)  # load 触发 recover → 按逐文件 sha 补完替换
    assert "CLM:t:added" in ldg.entities
    log = (root / "kb" / "data" / ".transactions.jsonl").read_text(encoding="utf-8")
    assert "COMMITTED_RECOVERED" in log


def test_crash_after_full_swap_before_log_recovers_committed(tmp_path, monkeypatch):
    """advisor 回执窗口：7 次替换全完成、日志追加前崩溃 → 不得记成 ROLLED_BACK。"""
    root = seeded_root(tmp_path)
    plan = {"transaction_id": "tx-crash-log", "add_entities": [bare_claim()],
            "add_relations": [], "support_updates": [],
            "expected_base_sha": ledger.ledger_identity_sha(root)}

    def boom(d, entry):
        raise OSError("simulated crash before tx log append")

    monkeypatch.setattr(kb_commit.ledger_mod, "_log_tx", boom)
    raised = False
    try:
        kb_commit.apply_plan(plan, root)
    except OSError:
        raised = True
    assert raised, "expected OSError from simulated crash"
    monkeypatch.undo()
    ldg = ledger.load_ledger(root)  # 按内容 identity 判定 → COMMITTED_RECOVERED（补回执）
    assert "CLM:t:added" in ldg.entities
    log = (root / "kb" / "data" / ".transactions.jsonl").read_text(encoding="utf-8")
    assert "COMMITTED_RECOVERED" in log and "ROLLED_BACK" not in log
    r = kb_commit.apply_plan(plan, root)  # 同 txid 同内容重放幂等
    assert r["state"] == "COMMITTED_IDEMPOTENT"


def test_replay_after_receipt_loss_window_without_load(tmp_path, monkeypatch):
    """回执丢失窗口后的第一次重放（中间没有 load_ledger）必须幂等成功，不得 BASE_SHA_CONFLICT。"""
    root = seeded_root(tmp_path)
    plan = {"transaction_id": "tx-receipt", "add_entities": [bare_claim()],
            "add_relations": [], "support_updates": [],
            "expected_base_sha": ledger.ledger_identity_sha(root)}

    def boom(d, entry):
        raise OSError("simulated crash before tx log append")

    monkeypatch.setattr(kb_commit.ledger_mod, "_log_tx", boom)
    raised = False
    try:
        kb_commit.apply_plan(plan, root)
    except OSError:
        raised = True
    assert raised
    monkeypatch.undo()
    # 直接重放：恢复在同一调用内补记 COMMITTED_RECOVERED，必须按幂等返回
    r = kb_commit.apply_plan(plan, root)
    assert r["state"] == "COMMITTED_IDEMPOTENT" and r["committed"] is True
    assert r["new_sha"] == ledger.ledger_identity_sha(root)
    # 同 txid 不同内容仍必须被拒（同一回执窗口内）
    other = dict(fx.claim_ffill(), id="CLM:t:other", statement="different content",
                 support_state="UNSUPPORTED")
    r2 = kb_commit.apply_plan(dict(plan, add_entities=[bare_claim(), other]), root)
    assert r2["state"] == "REJECTED_PRE_COMMIT" and r2["reason"] == "TXID_REUSE_CONFLICT"


def test_txid_reuse_with_different_content_refused(tmp_path):
    root = seeded_root(tmp_path)
    plan = {"transaction_id": "tx-5", "add_entities": [bare_claim()],
            "add_relations": [], "support_updates": [],
            "expected_base_sha": ledger.ledger_identity_sha(root)}
    assert kb_commit.apply_plan(plan, root)["state"] == "COMMITTED"
    other = dict(fx.claim_ffill(), id="CLM:t:other", statement="different content",
                 support_state="UNSUPPORTED")
    plan2 = dict(plan, add_entities=[bare_claim(), other])
    r2 = kb_commit.apply_plan(plan2, root)
    assert r2["state"] == "REJECTED_PRE_COMMIT" and r2["reason"] == "TXID_REUSE_CONFLICT"


def test_corrupt_marker_fails_closed(tmp_path):
    root = seeded_root(tmp_path)
    (root / "kb" / "data" / ".commit-tx-bad.json").write_text("{not json", encoding="utf-8")
    try:
        ledger.load_ledger(root)
        assert False, "expected LedgerError"
    except ledger.LedgerError as e:
        assert "CORRUPT_MARKER" in str(e)


def test_subprocess_crash_mid_swap_recovers(tmp_path):
    """R3-01：独立子进程在 swap 中途 os._exit —— 遗留失效锁 + 标记 + 部分新文件，
    父进程 load 必须安全回收锁并按内容补完（不是 monkeypatch 崩溃）。"""
    import subprocess
    root = seeded_root(tmp_path)
    plan = {"transaction_id": "tx-proc", "add_entities": [bare_claim()],
            "add_relations": [], "support_updates": [],
            "expected_base_sha": ledger.ledger_identity_sha(root)}
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    code = "\n".join([
        "import json, os, sys",
        "sys.path.insert(0, %r)" % str(ROOT / "scripts" / "kb"),
        "import kb_commit",
        "plan = json.load(open(%r, encoding='utf-8'))" % str(plan_path),
        "real = kb_commit.ledger_mod.os_replace",
        "n = {'c': 0}",
        "def die(src, dst):",
        "    n['c'] += 1",
        "    if n['c'] == 3:",
        "        os._exit(9)",
        "    return real(src, dst)",
        "kb_commit.ledger_mod.os_replace = die",
        "kb_commit.apply_plan(plan, %r)" % str(root),
    ])
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert proc.returncode == 9, proc.stderr.decode("utf-8", "replace")
    assert (root / "kb" / "data" / ".lock").exists()  # dead process left its lock
    ldg = ledger.load_ledger(root)  # stale lock reclaimed + swap completed by identity
    assert "CLM:t:added" in ldg.entities
    log = (root / "kb" / "data" / ".transactions.jsonl").read_text(encoding="utf-8")
    assert "COMMITTED_RECOVERED" in log


def test_abandoned_staging_discarded_on_load(tmp_path):
    root = seeded_root(tmp_path)
    before = ledger.ledger_identity_sha(root)
    staging = root / "kb" / "data" / ".staging-tx-x"
    staging.mkdir()
    (staging / "knowledge.jsonl").write_text("garbage\n", encoding="utf-8")
    ldg = ledger.load_ledger(root)  # recover 丢弃
    assert "CLM:t:added" not in ldg.entities
    assert ledger.ledger_identity_sha(root) == before
    assert not staging.exists()
