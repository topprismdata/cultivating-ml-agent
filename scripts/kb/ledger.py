"""Ledger loading: fixed 7-file JSONL store. Strict parse + manifest identity."""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import path

FILES = ("assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations")
ID_RE = __import__("re").compile(r"^[A-Z]{2,6}:[a-z0-9][a-z0-9._-]*:[a-z0-9][a-z0-9._-]*$")
_REL_KEYS = ("type", "from", "to")
STAGING_PREFIX = ".staging-"
MARKER_PREFIX = ".commit-"
TX_LOG = ".transactions.jsonl"
LOCK_NAME = ".lock"


class LedgerError(Exception):
    pass


def dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _pairs_no_dup(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate json key")
    return dict(pairs)


def _reject_const(name):
    raise ValueError(f"non-standard json constant: {name}")


def _loads_strict(line):
    ent = json.loads(line, object_pairs_hook=_pairs_no_dup, parse_constant=_reject_const)
    if not isinstance(ent, dict):
        raise ValueError("json root must be object")
    return ent


class Ledger:
    def __init__(self):
        self.entities = {}
        self.relations = []
        self.entity_file = {}
        self.missing_files = []

    def add_entity(self, ent, stem):
        eid = ent.get("id", "")
        if not ID_RE.match(eid):
            raise LedgerError(f"bad id: {eid!r}")
        if eid in self.entities:
            raise LedgerError(f"duplicate id: {eid}")
        self.entities[eid] = ent
        self.entity_file[eid] = stem

    def add_relation(self, rel):
        for k in _REL_KEYS:
            if not rel.get(k):
                raise LedgerError(f"relation missing {k}: {rel!r}")
        self.relations.append(rel)

    def entities_by_file(self):
        out = {stem: [] for stem in FILES if stem != "relations"}
        for eid, stem in self.entity_file.items():
            out[stem].append(self.entities[eid])
        for stem in out:
            out[stem].sort(key=lambda e: e["id"])
        return out


def _data(kb_root):
    return path.data_dir() if kb_root is None else Path(kb_root) / "kb" / "data"


def _read_rows(f, strict=True):
    rows = []
    raw = f.read_bytes()
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(_loads_strict(line) if strict else json.loads(line))
        except ValueError as e:
            raise LedgerError(f"{f.name}:{lineno} malformed: {e}")
    return rows


def _read_bytes_retry(p, attempts=100):
    """Windows gives transient PermissionError while another process renames/unlinks a
    lock file; retry briefly. Returns None when the file is gone."""
    for _ in range(attempts):
        try:
            return p.read_bytes()
        except FileNotFoundError:
            return None
        except PermissionError:
            time.sleep(0.01)
    raise LedgerError(f"LOCK_READ_FAILED {p.name}")


def _unlink_retry(p, attempts=100):
    """True when removed (or already gone); False when still locked after retries."""
    for _ in range(attempts):
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return True  # already gone (e.g. reclaimed externally) — nothing to do
        except PermissionError:
            time.sleep(0.01)
    return False


class _Lock:
    def __init__(self, lf):
        self._lf = lf

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # 存活持有者的锁不可能被合法置换（回收需通过内容校验 + .lock.reclaim 守卫，
        # 且仅当属主已死/start-token 不匹配才判失效），故直接 unlink 不会误删他人锁。
        if not _unlink_retry(self._lf):
            raise LedgerError(f"LOCK_RELEASE_FAILED {self._lf.name}")


def _k32():
    import ctypes
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = ctypes.c_void_p
    k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    k.CloseHandle.restype = ctypes.c_int
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.GetExitCodeProcess.restype = ctypes.c_int
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    k.GetProcessTimes.restype = ctypes.c_int
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
    return k


def _pid_alive(pid):
    if os.name == "nt":
        import ctypes
        k = _k32()
        h = k.OpenProcess(0x1000, 0, pid)  # QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
        finally:
            k.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _proc_start_token(pid):
    """Start-time token to detect pid reuse; '' if unavailable."""
    if os.name == "nt":
        import ctypes
        k = _k32()
        h = k.OpenProcess(0x1000, 0, pid)
        if not h:
            return ""
        try:
            created, exited = ctypes.c_ulonglong(0), ctypes.c_ulonglong(0)
            kern, user = ctypes.c_ulonglong(0), ctypes.c_ulonglong(0)
            ok = k.GetProcessTimes(h, ctypes.byref(created), ctypes.byref(exited),
                                   ctypes.byref(kern), ctypes.byref(user))
            return str(created.value) if ok else ""
        finally:
            k.CloseHandle(h)
    try:
        fields = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        return fields[19]  # starttime
    except (OSError, IndexError):
        return ""


def _lock_is_stale(lf, raw=None):
    if raw is None:
        raw = lf.read_bytes()
    try:
        info = json.loads(raw.decode("utf-8"))
        pid = int(info["pid"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        raise LedgerError("CORRUPT_LOCK")  # fail-closed: never steal an unidentified lock
    if not _pid_alive(pid):
        return True
    tok, cur = info.get("started") or "", _proc_start_token(pid)
    return bool(tok) and bool(cur) and tok != cur  # pid reused by another process


def _try_create_lock(d, lf, payload):
    """Atomically create lf with full content: temp file + hard link (no empty-file
    window). Falls back to O_EXCL only where hard links are unsupported."""
    tmp = d / (".lock.tmp-" + str(os.getpid()))
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)
    try:
        try:
            os.link(str(tmp), str(lf))
            return True
        except (FileExistsError, PermissionError):
            return False  # exists, or transient Windows sharing conflict -> retry later
        except OSError:
            pass  # 文件系统不支持硬链接 → 走 O_EXCL 回退
        try:
            fd = os.open(str(lf), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):
            return False
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
        return True
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass  # 临时文件已被并发回收者清理（无害）


def _reclaim_stale_lock(lf, judged_raw):
    """P1-FINAL-01: never delete a lock whose owner changed between the staleness
    check and the rename. After rename, verify the moved bytes are exactly the
    judged-stale bytes; otherwise restore atomically via hard link (never clobber)."""
    stale_path = str(lf) + ".stale-" + str(os.getpid())
    try:
        os.rename(str(lf), stale_path)
    except FileNotFoundError:
        return False  # another reclaimer already moved it
    except PermissionError:
        return False  # Windows: file held open by a reader right now -> transient, retry
    moved = _read_bytes_retry(Path(stale_path))
    if moved is None:
        moved = b""
    if moved != judged_raw:
        try:
            os.link(stale_path, str(lf))  # 原子放回；lf 若已被再次占用则 fail-closed
        except OSError:
            raise LedgerError("RECLAIM_RACE")
        if not _unlink_retry(Path(stale_path)):
            raise LedgerError(f"LOCK_RELEASE_FAILED {Path(stale_path).name}")
        return False
    if not _unlink_retry(Path(stale_path)):
        raise LedgerError(f"LOCK_RELEASE_FAILED {Path(stale_path).name}")
    return True


_RECLAIM_NAME = LOCK_NAME + ".reclaim"


def _try_reclaim(kb_root, d, lf, payload):
    """P1-FINAL-01 mutual exclusion: only the holder of the short-lived reclaim
    guard may move a stale lock. While the guard is held no acquirer can create a
    fresh lock (lf still exists) and no other reclaimer can rename it — so the
    judged-stale lock cannot change owner between check and rename."""
    guard = d / _RECLAIM_NAME
    if guard.exists():
        guard_raw = _read_bytes_retry(guard)
        if guard_raw is None:
            return
        if _lock_is_stale(guard, guard_raw):  # 持回收互斥者崩溃 → 按同一规则回收它
            _reclaim_stale_lock(guard, guard_raw)
        return
    if not _try_create_lock(d, guard, payload):
        return
    try:
        raw = _read_bytes_retry(lf)
        if raw is not None and _lock_is_stale(lf, raw):
            _reclaim_stale_lock(lf, raw)
    finally:
        if not _unlink_retry(guard):
            raise LedgerError(f"LOCK_RELEASE_FAILED {guard.name}")


def lock(kb_root=None):
    """Exclusive ledger lock with safe stale reclaim (R3-01 + P1-FINAL-01). Never
    force-deletes a live or unidentified lock. KB_LOCK_TIMEOUT (default 5s)."""
    d = _data(kb_root)
    d.mkdir(parents=True, exist_ok=True)
    lf = d / LOCK_NAME
    timeout = float(os.environ.get("KB_LOCK_TIMEOUT", "5"))
    deadline = time.time() + timeout
    payload = json.dumps({"pid": os.getpid(), "started": _proc_start_token(os.getpid())})
    while True:
        if _try_create_lock(d, lf, payload):
            return _Lock(lf)
        raw = _read_bytes_retry(lf)
        if raw is None:
            continue  # released meanwhile
        stale = _lock_is_stale(lf, raw)
        if stale:
            _try_reclaim(kb_root, d, lf, payload)
            time.sleep(0.01)
            continue
        if time.time() > deadline:
            raise LedgerError("LOCK_TIMEOUT")
        time.sleep(0.05)


def _sha256_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _parse_marker(mf):
    try:
        marker = json.loads(mf.read_text(encoding="utf-8"))
    except ValueError:
        raise LedgerError(f"CORRUPT_MARKER {mf.name}")
    files = marker.get("files") if isinstance(marker, dict) else None
    ok = (isinstance(marker, dict)
          and isinstance(marker.get("transaction_id"), str) and bool(marker.get("transaction_id"))
          and isinstance(marker.get("previous_sha"), str) and isinstance(marker.get("new_sha"), str)
          and isinstance(marker.get("staging"), str) and bool(marker.get("staging"))
          and isinstance(files, list) and len(files) == len(FILES)
          and all(isinstance(e, dict) and isinstance(e.get("name"), str)
                  and isinstance(e.get("sha256"), str) and len(e["sha256"]) == 64 for e in files)
          and sorted(e["name"] for e in files) == sorted(f"{s}.jsonl" for s in FILES))
    if not ok:
        raise LedgerError(f"CORRUPT_MARKER {mf.name}")
    return marker


def _tx_entry(d, txid):
    log = d / TX_LOG
    if not log.exists():
        return None
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            raise LedgerError("CORRUPT_TX_LOG")
        if entry.get("transaction_id") == txid and str(entry.get("status", "")).startswith("COMMITTED"):
            return entry
    return None


def _recover_locked(kb_root=None):
    """Recovery under lock. State is decided by content identity, never by mere
    presence/absence of staging files. Corrupt marker or unrecoverable mixed
    state -> fail-closed LedgerError (marker kept, no reads/writes allowed)."""
    d = _data(kb_root)
    actions = []
    if not d.exists():
        return actions
    for mf in sorted(d.glob(MARKER_PREFIX + "*.json")):
        marker = _parse_marker(mf)  # raises CORRUPT_MARKER -> fail-closed
        staging = d / marker["staging"]
        new_manifest = {e["name"]: e["sha256"] for e in marker["files"]}
        todo, can_complete = [], True
        for stem in FILES:
            name = f"{stem}.jsonl"
            target, staged = d / name, staging / name
            if target.exists() and _sha256_file(target) == new_manifest[name]:
                continue  # target already at new content
            if staged.exists() and _sha256_file(staged) == new_manifest[name]:
                todo.append((staged, target))  # verified per-file sha before replace
            else:
                can_complete = False
        if can_complete:
            for src, dst in todo:
                os_replace(src, dst)
            identity = marker["new_sha"]
            for stem in FILES:  # post-replace: verify every target sha == new manifest
                e = next(x for x in marker["files"] if x["name"] == f"{stem}.jsonl")
                if _sha256_file(d / f"{stem}.jsonl") != e["sha256"]:
                    raise LedgerError(f"UNRECOVERABLE_MIXED_STATE {marker['transaction_id']}")
        else:
            identity = ledger_identity_sha(kb_root)  # decide from actual content, no mutation
        logged = _tx_entry(d, marker["transaction_id"])
        if identity == marker["new_sha"]:
            if logged is None:  # e.g. crash after full swap, before tx log append
                _log_tx(d, {"transaction_id": marker["transaction_id"],
                            "plan_digest": marker.get("plan_digest"),
                            "previous_sha": marker["previous_sha"],
                            "new_sha": marker["new_sha"],
                            "status": "COMMITTED_RECOVERED"})
                actions.append("COMMITTED_RECOVERED")
            else:  # crash after log append, before marker unlink
                actions.append("CLEANUP_AFTER_LOGGED_COMMIT")
        elif identity == marker["previous_sha"]:
            if logged is None:
                _log_tx(d, {"transaction_id": marker["transaction_id"],
                            "plan_digest": marker.get("plan_digest"),
                            "previous_sha": marker["previous_sha"],
                            "new_sha": None,
                            "status": "ROLLED_BACK_INCOMPLETE_STAGING"})
            actions.append("ROLLED_BACK_INCOMPLETE_STAGING")
        else:
            raise LedgerError(f"UNRECOVERABLE_MIXED_STATE {marker['transaction_id']}")
        shutil.rmtree(staging, ignore_errors=True)
        mf.unlink()
    for s in sorted(d.glob(STAGING_PREFIX + "*")):
        shutil.rmtree(s, ignore_errors=True)
        actions.append("DISCARDED_ABANDONED_STAGING")
    return actions


def recover(kb_root=None):
    with lock(kb_root):
        return _recover_locked(kb_root)


def os_replace(src, dst):
    os.replace(str(src), str(dst))


def _log_tx(d, entry):
    with (d / TX_LOG).open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps(entry) + "\n")


def _load_unlocked(kb_root=None):
    ldg = Ledger()
    d = _data(kb_root)
    for stem in FILES:
        f = d / f"{stem}.jsonl"
        if not f.exists():
            ldg.missing_files.append(stem)
            continue
        rows = _read_rows(f)
        if stem == "relations":
            for rel in rows:
                ldg.add_relation(rel)
        else:
            for ent in rows:
                ldg.add_entity(ent, stem)
    return ldg


def load_ledger(kb_root=None):
    with lock(kb_root):
        _recover_locked(kb_root)
        return _load_unlocked(kb_root)


def serialize(ldg):
    by_file = ldg.entities_by_file()
    out = {}
    for stem in FILES:
        if stem == "relations":
            rows = sorted(ldg.relations, key=lambda r: (r["type"], r["from"], r["to"]))
        else:
            rows = by_file.get(stem, [])
        out[stem] = "".join(dumps(r) + "\n" for r in rows)
    return out


def _identity(entries):
    return hashlib.sha256(dumps(entries).encode("utf-8")).hexdigest()


def identity_from_bytes(payloads):
    """payloads: dict[stem, str] — manifest over exact bytes (used for staged content)."""
    entries = [{"path": f"kb/data/{s}.jsonl", "bytes": len(payloads[s].encode("utf-8")),
                "sha256": hashlib.sha256(payloads[s].encode("utf-8")).hexdigest()}
               for s in FILES]
    return _identity(entries)


def ledger_identity_sha(kb_root=None):
    d = _data(kb_root)
    payloads = {}
    for s in FILES:
        f = d / f"{s}.jsonl"
        payloads[s] = f.read_text(encoding="utf-8") if f.exists() else ""
    return identity_from_bytes(payloads)


if __name__ == "__main__":
    print(ledger_identity_sha())
    sys.exit(0)
