"""Ontology-driven ledger validation. HARD findings => exit 1."""
import sys
from pathlib import Path

import ledger as ledger_mod
import ontology as onto_mod
import path

HARD, WARN, INFO = "HARD", "WARN", "INFO"
CYCLE_RELS = ("SUPERSEDES", "EVOLVED_INTO")


class Finding:
    def __init__(self, severity, code, message):
        self.severity, self.code, self.message = severity, code, message

    def __repr__(self):
        return f"Finding({self.severity}, {self.code}, {self.message})"


def fmt(f):
    return f"{f.severity} {f.code} {f.message}"


def has_hard(findings):
    return any(f.severity == HARD for f in findings)


def _check_cycles(ldg, out):
    graph = {}
    for rel in ldg.relations:
        if rel["type"] in CYCLE_RELS:
            graph.setdefault(rel["from"], []).append((rel["to"], rel["type"]))
    done = set()
    for start in sorted(graph):
        if start in done:
            continue
        onstack, stack = set(), [(start, "")]
        while stack:
            node, via = stack.pop()
            if via is None:  # 收尾标记：离开节点，从递归栈移除
                onstack.discard(node)
                done.add(node)
                continue
            if node in onstack:
                out.append(Finding(HARD, "REL_CYCLE", f"{via} cycle at {node}"))
                return
            if node in done:
                continue  # 已完成的子树：菱形合流不是环
            onstack.add(node)
            stack.append((node, None))
            for nxt, rel_type in graph.get(node, []):
                stack.append((nxt, rel_type))


def _sha256_file(apath, chunk=1 << 20):
    """Streamed sha256 — same digest as ``sha256(apath.read_bytes())`` but the
    largest ART here is a 188 MB OOF csv, so read_bytes() peaks at 188 MB RSS
    while chunked reads peak at ~1 MB."""
    import hashlib
    h = hashlib.sha256()
    with apath.open("rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _check_artifacts(ldg, kb_root, out):
    """R3-02: artifacts must be actually obtainable; git revisions must bind immutably."""
    import hashlib
    import subprocess
    base = Path(kb_root) if kb_root is not None else path.kb_root()
    for eid in sorted(ldg.entities):
        ent = ldg.entities[eid]
        if ent.get("type") != "EvidenceArtifact":
            continue
        apath = Path(ent.get("path", ""))
        if not apath.is_absolute():
            apath = base / apath
        if not apath.is_file():
            out.append(Finding(HARD, "ART_UNOBTAINABLE", f"{eid} path missing: {ent.get('path')}"))
        elif _sha256_file(apath) != ent.get("sha256"):
            out.append(Finding(HARD, "ART_SHA_MISMATCH", f"{eid} content != recorded sha256"))
        if ent.get("recoverable_from") == "git":
            rev = str(ent.get("revision", ""))
            if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
                out.append(Finding(HARD, "ART_REVISION_MISSING", f"{eid} needs 40-hex revision"))
                continue
            rel = str(ent.get("path", ""))
            try:
                blob = subprocess.run(["git", "-C", str(base), "show", f"{rev}:{rel}"],
                                      capture_output=True)
            except OSError:
                out.append(Finding(WARN, "ART_GIT_UNCHECKED", f"{eid} git unavailable"))
                continue
            if blob.returncode != 0:
                # 浅克隆（CI 默认 fetch-depth=1）里旧 revision 不可达属环境限制，不是账本缺陷：
                # 降级为 WARN ART_GIT_UNCHECKED（与 git 不可用同码），完整克隆下仍是 HARD。
                shallow = subprocess.run(
                    ["git", "-C", str(base), "rev-parse", "--is-shallow-repository"],
                    capture_output=True, text=True,
                )
                if shallow.returncode == 0 and shallow.stdout.strip() == "true":
                    out.append(Finding(WARN, "ART_GIT_UNCHECKED",
                                       f"{eid} {rev}:{rel} not reachable in shallow clone"))
                else:
                    out.append(Finding(HARD, "ART_REVISION_MISMATCH", f"{eid} {rev}:{rel} not in git"))
            elif hashlib.sha256(blob.stdout).hexdigest() != ent.get("sha256"):
                out.append(Finding(HARD, "ART_REVISION_MISMATCH", f"{eid} git blob != recorded sha256"))


def validate_ledger(ldg, onto, vocab, kb_root=None):
    out = []
    t2f = onto_mod.type_to_file(onto)
    matrix = {rel: [tuple(p) for p in pairs]
              for rel, pairs in onto_mod.endpoint_matrix(onto).items()}

    for stem in ledger_mod.FILES:
        if stem in ldg.missing_files:
            out.append(Finding(HARD, "MISSING_FILE", f"{stem}.jsonl missing"))

    seen_pairs = set()
    for rel in ldg.relations:
        key = (rel["type"], rel["from"], rel["to"])
        if key in seen_pairs:
            out.append(Finding(HARD, "DUP_REL", str(key)))
        seen_pairs.add(key)

    for eid, ent in ldg.entities.items():
        t = ent.get("type")
        if t not in t2f:
            out.append(Finding(HARD, "UNKNOWN_TYPE", f"{eid} type={t!r}"))
            continue
        if ldg.entity_file.get(eid) != t2f[t]:
            out.append(Finding(HARD, "WRONG_FILE", f"{eid} in {ldg.entity_file.get(eid)} expected {t2f[t]}"))
        if not ledger_mod.ID_RE.match(eid):
            out.append(Finding(HARD, "BAD_ID", eid))
        prefix = onto_mod.prefix_of(onto, t)
        if eid.split(":", 1)[0] != prefix:
            out.append(Finding(HARD, "BAD_PREFIX", f"{eid} expected {prefix}"))
        for field in onto_mod.required_fields(onto, t):
            v = ent.get(field)
            if v is None or (isinstance(v, str) and not v.strip()):
                out.append(Finding(HARD, "MISSING_FIELD", f"{eid}.{field}"))
        for field, vkey in onto_mod.vocab_fields(onto, t).items():
            v = ent.get(field)
            if v is None:
                continue
            spec = vocab.get(vkey, {})
            values = spec["values"] if isinstance(spec, dict) else spec
            if v not in values:
                out.append(Finding(HARD, "BAD_VOCAB", f"{eid}.{field}={v!r}"))
        for field, expected_type in onto_mod.ref_fields(onto, t).items():
            ref = ent.get(field)
            if not ref or (isinstance(ref, str) and not ref.strip()):
                out.append(Finding(HARD, "REF_EMPTY", f"{eid}.{field}"))
                continue
            target = ldg.entities.get(ref)
            if target is None:
                out.append(Finding(HARD, "REF_MISSING_TARGET", f"{eid}.{field} -> {ref}"))
            elif target.get("type") != expected_type:
                out.append(Finding(HARD, "REF_BAD_TYPE",
                                   f"{eid}.{field} -> {ref} type={target.get('type')} expected {expected_type}"))

    for rel in ldg.relations:
        rtype, frm, to = rel["type"], rel["from"], rel["to"]
        if rtype not in matrix:
            out.append(Finding(HARD, "UNKNOWN_REL", f"{rtype} {frm}->{to}"))
            continue
        if frm == to:
            out.append(Finding(HARD, "REL_SELF_LOOP", f"{rtype} {frm}"))
        fe, te = ldg.entities.get(frm), ldg.entities.get(to)
        if fe is None or te is None:
            out.append(Finding(HARD, "REL_MISSING_ENDPOINT", f"{rtype} {frm}->{to}"))
            continue
        if (fe["type"], te["type"]) not in matrix[rtype]:
            out.append(Finding(HARD, "REL_BAD_ENDPOINT", f"{rtype} ({fe['type']},{te['type']}) {frm}->{to}"))

    _check_cycles(ldg, out)
    _check_artifacts(ldg, kb_root, out)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    ldg = ledger_mod.load_ledger(args.kb_root)
    onto = onto_mod.load_ontology(args.kb_root)
    vocab = onto_mod.load_state_vocab(args.kb_root)
    findings = validate_ledger(ldg, onto, vocab, args.kb_root)
    for f in findings:
        print(fmt(f))
    if has_hard(findings):
        return 1
    print(f"OK {len(ldg.entities)} entities {len(ldg.relations)} relations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
