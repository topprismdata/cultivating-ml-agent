"""KB path resolution — the only module that knows where things live."""
import os
import sys
from pathlib import Path


def kb_root() -> Path:
    env = os.environ.get("KB_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2]


def kb_dir() -> Path:
    return kb_root() / "kb"


def data_dir() -> Path:
    return kb_dir() / "data"


def ontology_dir() -> Path:
    return kb_dir() / "ontology"


def ontology_path() -> Path:
    return ontology_dir() / "ontology.json"


def state_vocab_path() -> Path:
    return ontology_dir() / "state-vocab.json"


def kernel_contracts_path() -> Path:
    return ontology_dir() / "kernel-contracts.json"


def belief_weights_path() -> Path:
    return ontology_dir() / "belief-weights.json"


def f2r_protocol_path() -> Path:
    return ontology_dir() / "f2r-protocol.json"


def generated_dir() -> Path:
    return kb_dir() / "generated"


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
