"""Ontology + contract loading. JSON contracts are the single machine source."""
import json

import path


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load_ontology(kb_root=None):
    return _load(path.ontology_path())


def load_state_vocab(kb_root=None):
    return _load(path.state_vocab_path())


def load_kernel_contracts(kb_root=None):
    return _load(path.kernel_contracts_path())


def files_map(onto):
    return onto["files"]


def type_to_file(onto):
    return {t: stem for stem, types in onto["files"].items() for t in types}


def endpoint_matrix(onto):
    return {rel: spec["endpoints"] for rel, spec in onto["relations"].items()}


def required_fields(onto, type_):
    return list(onto["types"][type_]["required"])


def vocab_fields(onto, type_):
    return dict(onto["types"][type_].get("vocab_fields", {}))


def ref_fields(onto, type_):
    return dict(onto["types"][type_].get("ref_fields", {}))


def prefix_of(onto, type_):
    return onto["types"][type_]["prefix"]
