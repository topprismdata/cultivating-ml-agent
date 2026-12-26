# 可审计知识账本 Phase 1 实施计划（P−1 合同冻结 + P0 账本内核 + P1 查询视图）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立 `kb/` 可审计知识账本的冻结合同（本体/状态词表/信念权重/F2-R 协议）与运行内核（校验器、统一写入、证据链查询、生成视图），并在种子数据上验证端到端证据链。

**Architecture:** 固定 7 文件 JSONL 账本 + JSON 机器契约（ontology.json / state-vocab.json / belief-weights.json / f2r-protocol.json）+ 扁平 stdlib-only 脚本（scripts/kb/，duckbench 风格）。所有写入经 `kb_commit.py` 单一入口（乐观锁 + 提交前全图校验 + 原子替换）。本计划对应 spec `docs/superpowers/specs/2026-12-26-auditable-kb-upgrade-design.md` §4–§6、§9.2 的 P−1/P0/P1；P2–P7 后续独立成计划。

**Tech Stack:** Python ≥3.8 stdlib（json/re/hashlib/os/sys/pathlib/dataclasses）、pytest（仓库既有）。

**Spec:** `docs/superpowers/specs/2026-12-26-auditable-kb-upgrade-design.md`

## Global Constraints

- `scripts/kb/` 运行时模块 **stdlib-only**：禁 import yaml/pyyaml/mlflow/sklearn/pandas；有回归测试守护（对齐 `tests/test_experiment_ir.py::test_runtime_module_imports_no_mlflow_or_sklearn` 的做法）。
- 机器契约单一来源且为 **JSON**（spec 中的 state-vocab.yaml 落地为 `state-vocab.json`——stdlib json 解析，无 PyYAML 依赖；此为已批准 spec 的实现级偏差，记录于此）。
- ID 一律 `<PREFIX>:<doc>:<slug>`，**无 uuid4、无墙钟进 ID**；实体可有 `created_at` 数据字段（ISO-8601 日期）但不得进任何 ID。
- **校验器先于第一次账本写入存在**（duckbench 最小复刻路径第 1 条）。
- 全部命令输出 **byte-deterministic**：排序一切、无时间戳字段、`json.dumps(sort_keys=True, separators=(",",":"), ensure_ascii=False)`。
- ART 内容身份不可变；内容变化=新 ART ID（本计划只实现不可变加载与哈希审计基础；`refresh_refs --check/--register-version` 在 P2 计划）。
- 交付分支 `upgrade/auditable-kb`；文档中文；每任务结束测试全绿并提交。
- pytest 已是仓库 CI 入口（`.github/workflows/ci.yml` 跑 `python -m pytest tests/ -q`），本计划测试文件放 `tests/` 即自动入 CI，无需改 workflow。

## Review Focus

1. **空账本/缺文件**：7 个 jsonl 任一缺失或含坏行时，validate 必须给 HARD finding（MISSING_FILE / MALFORMED_LINE），不得 crash 也不得静默通过 → Task 4 `test_missing_file_is_hard`、`test_malformed_line_reports_file_and_lineno`。
2. **并发写漂移**：`expected_base_sha` 与磁盘不符时 kb_commit 必须拒绝且账本零字节变化 → Task 5 `test_stale_base_sha_refuses_and_ledger_unchanged`。
3. **被推翻主张的可见性**：默认查询不返回 RETRACTED/REFUTED 主张；`--history` 必须返回且带 REFUTES/RETRACTED 标记 → Task 6 `test_history_shows_refuted_default_hides`。
4. **重复边**：同 (type, from, to) 登记两次必须 HARD → Task 4 `test_duplicate_relation_is_hard`。
5. **空账本生成视图**：全空账本上 build 不 crash、输出确定、重跑逐字节相同 → Task 7 `test_render_empty_ledger_stable`。

---

### Task 1: kb 骨架 + state-vocab.json（B01 合同冻结）

**Files:**
- Create: `kb/ontology/state-vocab.json`
- Create: `kb/data/assets.jsonl` `domain.jsonl` `evaluations.jsonl` `experiments.jsonl` `knowledge.jsonl` `learning.jsonl` `relations.jsonl`（全部 0 字节空文件）
- Create: `scripts/kb/path.py`
- Test: `tests/test_kb_state_vocab.py`

**Interfaces:**
- Produces: `path.kb_root() -> Path`、`path.kb_dir() -> Path`、`path.data_dir() -> Path`、`path.ontology_path() -> Path`、`path.state_vocab_path() -> Path`、`path.generated_dir() -> Path`、`path.belief_weights_path() -> Path`、`path.f2r_protocol_path() -> Path`（后续所有任务消费）；`kb_root()` 读环境变量 `KB_ROOT`，缺省为仓库根（`Path(__file__).resolve().parents[2]`）。

- [ ] **Step 1: Write the failing test**

```python
"""tests/test_kb_state_vocab.py — B01 合同：状态词表与转换表自洽。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import path  # noqa: E402


def _vocab():
    return json.loads(path.state_vocab_path().read_text(encoding="utf-8"))


def test_lifecycle_values_and_transitions_closed():
    v = _vocab()["lifecycle_status"]
    assert set(v["values"]) == {"ACTIVE", "SUPERSEDED", "RETRACTED", "ARCHIVED"}
    for frm, targets in v["transitions"].items():
        assert frm in v["values"]
        for to in targets:
            assert to in v["values"], f"unknown transition target {frm}->{to}"
    assert v["transitions"]["SUPERSEDED"] == []  # 终态：新版本=新实体


def test_support_state_transitions_closed():
    v = _vocab()["support_state"]
    assert set(v["values"]) == {"UNSUPPORTED", "SUPPORTED", "VERIFIED", "REFUTED"}
    for frm, targets in v["transitions"].items():
        assert frm in v["values"]
        for to in targets:
            assert to in v["values"]
    assert "VERIFIED" in v["transitions"]["SUPPORTED"]
    assert "UNSUPPORTED" in v["transitions"]["SUPPORTED"]  # 支撑证据失效可回退


def test_claim_type_has_five_values():
    assert _vocab()["claim_type"] == [
        "PERFORMANCE_CLAIM", "METHODOLOGY_EFFECTIVENESS_CLAIM",
        "DATA_PROPERTY_CLAIM", "MECHANISM_CLAIM", "APPLICABILITY_CLAIM",
    ]


def test_evidence_state_six_values():
    assert _vocab()["evidence_state"] == [
        "AVAILABLE", "UNSUPPORTED", "UNAVAILABLE", "STALE", "INVALID", "UNKNOWN",
    ]


def test_lit_audit_mapping_covers_all_verdicts():
    m = _vocab()["lit_audit_mapping"]
    assert m == {
        "FOUND": "VERIFIED", "MISMATCH": "IDENTIFIER_MISMATCH",
        "NOT_FOUND": "NOT_FOUND", "BLOCKED": "UNVERIFIED_BLOCKED",
        "BAD_KEY": "UNVERIFIED_BLOCKED", "NO_INDEX": "UNVERIFIED_BLOCKED",
    }
    assert set(_vocab()["verify_state"]) == set(m.values())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_kb_state_vocab.py -v`
Expected: FAIL（`FileNotFoundError`——state-vocab.json 不存在）

- [ ] **Step 3: Write contracts + path.py**

`scripts/kb/path.py`：

```python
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


def belief_weights_path() -> Path:
    return ontology_dir() / "belief-weights.json"


def f2r_protocol_path() -> Path:
    return ontology_dir() / "f2r-protocol.json"


def generated_dir() -> Path:
    return kb_dir() / "generated"


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
```

`kb/ontology/state-vocab.json`（全文，B01 冻结载体）：

```json
{
  "version": "1.0.0",
  "frozen_at": "2026-12-26",
  "lifecycle_status": {
    "values": ["ACTIVE", "SUPERSEDED", "RETRACTED", "ARCHIVED"],
    "transitions": {
      "ACTIVE": ["SUPERSEDED", "RETRACTED", "ARCHIVED"],
      "SUPERSEDED": [],
      "RETRACTED": [],
      "ARCHIVED": []
    }
  },
  "epistemic_status": {
    "values": ["NOT_ESTABLISHED", "SELF_REVIEWED", "CROSS_MODEL_CHALLENGED", "INDEPENDENTLY_VERIFIED"]
  },
  "support_state": {
    "values": ["UNSUPPORTED", "SUPPORTED", "VERIFIED", "REFUTED"],
    "transitions": {
      "UNSUPPORTED": ["SUPPORTED", "REFUTED"],
      "SUPPORTED": ["VERIFIED", "REFUTED", "UNSUPPORTED"],
      "VERIFIED": ["REFUTED", "SUPPORTED"],
      "REFUTED": ["SUPPORTED", "UNSUPPORTED"]
    }
  },
  "claim_type": [
    "PERFORMANCE_CLAIM",
    "METHODOLOGY_EFFECTIVENESS_CLAIM",
    "DATA_PROPERTY_CLAIM",
    "MECHANISM_CLAIM",
    "APPLICABILITY_CLAIM"
  ],
  "evidence_state": [
    "AVAILABLE", "UNSUPPORTED", "UNAVAILABLE", "STALE", "INVALID", "UNKNOWN"
  ],
  "submission_purpose": ["OFFICIAL", "TECHNICAL_VERIFICATION"],
  "run_kind": ["PLANNED", "EXECUTED", "RECONSTRUCTED"],
  "governance_status": ["DRAFT", "SOPCandidate", "PILOT_TESTED", "PROJECT_VALIDATED", "ACTIVE"],
  "derivation_type": ["DIRECT_FINDING", "AUTHOR_INTERPRETATION", "CROSS_DOMAIN_INFERENCE", "ENGINEERING_HYPOTHESIS"],
  "verify_state": ["VERIFIED", "IDENTIFIER_MISMATCH", "NOT_FOUND", "UNVERIFIED_BLOCKED"],
  "lit_audit_mapping": {
    "FOUND": "VERIFIED",
    "MISMATCH": "IDENTIFIER_MISMATCH",
    "NOT_FOUND": "NOT_FOUND",
    "BLOCKED": "UNVERIFIED_BLOCKED",
    "BAD_KEY": "UNVERIFIED_BLOCKED",
    "NO_INDEX": "UNVERIFIED_BLOCKED"
  }
}
```

再创建 7 个空 jsonl：`kb/data/{assets,domain,evaluations,experiments,knowledge,learning,relations}.jsonl`（0 字节）。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_kb_state_vocab.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

`feat(kb): freeze state vocabulary contract (B01) + kb scaffold`

---

### Task 2: ontology.json v1.0.0 + 加载器（合同冻结）

**Files:**
- Create: `kb/ontology/ontology.json`
- Create: `scripts/kb/ontology.py`
- Test: `tests/test_kb_ontology.py`

**Interfaces:**
- Consumes: Task 1 的 `path.ontology_path()`。
- Produces: `ontology.load_ontology() -> dict`、`ontology.load_state_vocab() -> dict`、`ontology.files_map(onto) -> dict[stem, list[type]]`、`ontology.type_to_file(onto) -> dict[type, stem]`、`ontology.endpoint_matrix(onto) -> dict[rel, list[[fromType, toType]]]`、`ontology.required_fields(onto, type_) -> list[str]`、`ontology.vocab_fields(onto, type_) -> dict[field, vocabKey]`。22 实体类型 / 10 关系（spec §5.1/§5.2 全量）。

- [ ] **Step 1: Write the failing test**

```python
"""tests/test_kb_ontology.py — 本体合同完备性。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import ontology  # noqa: E402

EXPECTED_TYPES = {
    "Competition", "MLTask", "DatasetSnapshot", "FeatureSet", "ValidationProtocol",
    "MetricDefinition", "ExperimentPlan", "ExperimentRun", "EvidenceArtifact",
    "MetricResult", "Submission", "LeaderboardSnapshot", "ModelAsset", "Claim",
    "Scope", "Hypothesis", "Decision", "Skill", "LiteratureSource",
    "LearningResource", "PolicyAsset", "Authority",
}
EXPECTED_RELS = {
    "SUPPORTS", "REFUTES", "SUPERSEDES", "PRODUCES", "DEPENDS_ON",
    "YIELDS_KNOWLEDGE", "DERIVED_FROM", "APPLIES_TO", "MEASURED_UNDER", "EVOLVED_INTO",
}


def _onto():
    return ontology.load_ontology()


def test_22_types_10_relations():
    o = _onto()
    assert set(o["types"]) == EXPECTED_TYPES
    assert set(o["relations"]) == EXPECTED_RELS


def test_prefixes_unique_and_uppercase():
    o = _onto()
    prefixes = [t["prefix"] for t in o["types"].values()]
    assert len(prefixes) == len(set(prefixes))
    assert all(p.isupper() or p[0].isupper() for p in prefixes)


def test_every_type_mapped_to_exactly_one_file():
    o = _onto()
    t2f = ontology.type_to_file(o)
    assert set(t2f) == EXPECTED_TYPES
    assert set(t2f.values()) <= {"assets", "domain", "evaluations", "experiments", "knowledge", "learning"}


def test_endpoint_matrix_pairs_are_known_types():
    o = _onto()
    matrix = ontology.endpoint_matrix(o)
    for rel, pairs in matrix.items():
        assert rel in EXPECTED_RELS
        for frm, to in pairs:
            assert frm in EXPECTED_TYPES, (rel, frm)
            assert to in EXPECTED_TYPES, (rel, to)


def test_measured_under_matrix():
    assert ontology.endpoint_matrix(_onto())["MEASURED_UNDER"] == [
        ["MetricResult", "ValidationProtocol"],
        ["MetricResult", "MetricDefinition"],
        ["LeaderboardSnapshot", "ValidationProtocol"],
        ["LeaderboardSnapshot", "MetricDefinition"],
    ]


def test_claim_required_fields_carry_state_contract():
    o = _onto()
    req = ontology.required_fields(o, "Claim")
    for f in ("statement", "claim_type", "scope_ref", "limitations", "support_state", "lifecycle_status"):
        assert f in req, f
    vf = ontology.vocab_fields(o, "Claim")
    assert vf["claim_type"] == "claim_type"
    assert vf["support_state"] == "support_state"
    assert vf["lifecycle_status"] == "lifecycle_status"


def test_same_type_relations_flagged():
    o = _onto()
    assert o["relations"]["SUPERSEDES"]["same_type_only"] is True
    assert o["relations"]["EVOLVED_INTO"]["same_type_only"] is True
    assert o["relations"]["SUPPORTS"].get("same_type_only", False) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_kb_ontology.py -v`
Expected: FAIL（ontology.json 不存在）

- [ ] **Step 3: Write ontology.json + loader**

`scripts/kb/ontology.py`：

```python
"""Ontology + state-vocab loading. JSON contracts are the single machine source."""
import json

import path


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load_ontology(kb_root=None):
    return _load(path.ontology_path())


def load_state_vocab(kb_root=None):
    return _load(path.state_vocab_path())


def files_map(onto):
    return onto["files"]


def type_to_file(onto):
    out = {}
    for stem, types in onto["files"].items():
        for t in types:
            out[t] = stem
    return out


def endpoint_matrix(onto):
    return {rel: spec["endpoints"] for rel, spec in onto["relations"].items()}


def required_fields(onto, type_):
    return list(onto["types"][type_]["required"])


def vocab_fields(onto, type_):
    return dict(onto["types"][type_].get("vocab_fields", {}))


def prefix_of(onto, type_):
    return onto["types"][type_]["prefix"]
```

`kb/ontology/ontology.json`（全文冻结；required 即 spec §5.1 草案的落地）：

```json
{
  "version": "1.0.0",
  "frozen_at": "2026-12-26",
  "id_pattern": "^[A-Z]{2,6}:[a-z0-9][a-z0-9._-]*:[a-z0-9][a-z0-9._-]*$",
  "files": {
    "assets": ["EvidenceArtifact", "ModelAsset", "PolicyAsset", "Authority"],
    "domain": ["Competition", "MLTask", "DatasetSnapshot", "FeatureSet", "ValidationProtocol", "MetricDefinition", "Scope"],
    "evaluations": ["ExperimentRun", "MetricResult", "Submission", "LeaderboardSnapshot"],
    "experiments": ["ExperimentPlan", "Hypothesis", "Decision"],
    "knowledge": ["Claim", "Skill", "LiteratureSource"],
    "learning": ["LearningResource"],
    "relations": []
  },
  "types": {
    "Competition": {"prefix": "COMP", "required": ["platform", "namespace", "official_url"], "vocab_fields": {}},
    "MLTask": {"prefix": "TASK", "required": ["task_family", "objective"], "vocab_fields": {}},
    "DatasetSnapshot": {"prefix": "DATA", "required": ["data_ref", "fingerprint", "freeze_at"], "vocab_fields": {}},
    "FeatureSet": {"prefix": "FEAT", "required": ["construction_ref", "columns_digest"], "vocab_fields": {}},
    "ValidationProtocol": {"prefix": "VAL", "required": ["split_strategy", "folds", "leakage_guard"], "vocab_fields": {}},
    "MetricDefinition": {"prefix": "MET", "required": ["name", "direction", "aggregation", "failure_policy"], "vocab_fields": {}},
    "ExperimentPlan": {"prefix": "PLAN", "required": ["ir_ref", "content_hash"], "vocab_fields": {}},
    "ExperimentRun": {"prefix": "RUN", "required": ["plan_ref", "run_kind"], "vocab_fields": {"run_kind": "run_kind"}},
    "EvidenceArtifact": {"prefix": "ART", "required": ["path", "sha256", "role"], "vocab_fields": {}},
    "MetricResult": {"prefix": "RES", "required": ["value", "protocol_ref", "pool_id", "direction", "evidence_state"], "vocab_fields": {"evidence_state": "evidence_state"}},
    "Submission": {"prefix": "SUB", "required": ["competition_ref", "run_ref", "prediction_artifact_ref", "submission_purpose", "submitted_at"], "vocab_fields": {"submission_purpose": "submission_purpose"}},
    "LeaderboardSnapshot": {"prefix": "LB", "required": ["competition_ref", "captured_at", "public_or_private", "metric_ref", "score", "evidence_artifact_ref"], "vocab_fields": {}},
    "ModelAsset": {"prefix": "MOD", "required": ["format", "weight_ref"], "vocab_fields": {}},
    "Claim": {"prefix": "CLM", "required": ["statement", "claim_type", "scope_ref", "limitations", "support_state", "lifecycle_status"], "vocab_fields": {"claim_type": "claim_type", "support_state": "support_state", "lifecycle_status": "lifecycle_status", "epistemic_status": "epistemic_status"}},
    "Scope": {"prefix": "SCP", "required": ["applicability", "exclusions"], "vocab_fields": {}},
    "Hypothesis": {"prefix": "HYP", "required": ["prediction", "plan_ref"], "vocab_fields": {}},
    "Decision": {"prefix": "DEC", "required": ["trace_ref", "options_considered"], "vocab_fields": {}},
    "Skill": {"prefix": "SKL", "required": ["skill_path", "sha256", "governance_status"], "vocab_fields": {"governance_status": "governance_status", "derivation_type": "derivation_type"}},
    "LiteratureSource": {"prefix": "LIT", "required": ["identifier", "title", "verify_state", "independence_group"], "vocab_fields": {"verify_state": "verify_state"}},
    "LearningResource": {"prefix": "LRN", "required": ["source_kind", "verbatim_path", "origin", "independence_group"], "vocab_fields": {}},
    "PolicyAsset": {"prefix": "POL", "required": ["policy_ref", "sha256", "locked_at"], "vocab_fields": {}},
    "Authority": {"prefix": "AUT", "required": ["identity", "role"], "vocab_fields": {}}
  },
  "relations": {
    "SUPPORTS": {"endpoints": [["MetricResult", "Claim"], ["EvidenceArtifact", "Claim"], ["LiteratureSource", "Claim"], ["LeaderboardSnapshot", "Claim"], ["Submission", "Claim"], ["ExperimentRun", "Claim"], ["LearningResource", "Claim"]]},
    "REFUTES": {"endpoints": [["MetricResult", "Claim"], ["EvidenceArtifact", "Claim"], ["LiteratureSource", "Claim"], ["LeaderboardSnapshot", "Claim"], ["ExperimentRun", "Claim"], ["LearningResource", "Claim"]]},
    "SUPERSEDES": {"endpoints": [["Claim", "Claim"], ["Skill", "Skill"], ["ValidationProtocol", "ValidationProtocol"], ["MetricDefinition", "MetricDefinition"]], "same_type_only": true},
    "PRODUCES": {"endpoints": [["ExperimentRun", "EvidenceArtifact"], ["ExperimentRun", "MetricResult"], ["ExperimentRun", "ModelAsset"], ["ExperimentPlan", "Hypothesis"], ["Submission", "EvidenceArtifact"], ["Submission", "LeaderboardSnapshot"]]},
    "DEPENDS_ON": {"endpoints": [["ExperimentRun", "ExperimentPlan"], ["ExperimentRun", "DatasetSnapshot"], ["ExperimentRun", "FeatureSet"], ["ExperimentRun", "ValidationProtocol"], ["ExperimentRun", "MetricDefinition"], ["ExperimentRun", "EvidenceArtifact"], ["ExperimentPlan", "DatasetSnapshot"]]},
    "YIELDS_KNOWLEDGE": {"endpoints": [["LearningResource", "Claim"], ["LearningResource", "Skill"], ["LiteratureSource", "Claim"], ["LiteratureSource", "Skill"]]},
    "DERIVED_FROM": {"endpoints": [["Skill", "LiteratureSource"], ["Skill", "LearningResource"], ["Skill", "Claim"], ["Claim", "Claim"], ["Claim", "LiteratureSource"]]},
    "APPLIES_TO": {"endpoints": [["Claim", "Scope"], ["Claim", "MLTask"], ["Claim", "Competition"], ["Skill", "Scope"], ["Skill", "MLTask"], ["Hypothesis", "MLTask"]]},
    "MEASURED_UNDER": {"endpoints": [["MetricResult", "ValidationProtocol"], ["MetricResult", "MetricDefinition"], ["LeaderboardSnapshot", "ValidationProtocol"], ["LeaderboardSnapshot", "MetricDefinition"]]},
    "EVOLVED_INTO": {"endpoints": [["Skill", "Skill"]], "same_type_only": true}
  }
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_kb_ontology.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

`feat(kb): freeze ontology v1.0.0 (22 types, 10 relations, endpoint matrix)`

---

### Task 3: belief-weights.json + f2r-protocol.json 冻结（P−1 收尾）

**Files:**
- Create: `kb/ontology/belief-weights.json`
- Create: `kb/ontology/f2r-protocol.json`
- Test: `tests/test_kb_contracts.py`

**Interfaces:**
- Produces: belief 权重权威配置（P4 的 belief.py 只读消费）；F2-R 编码标准（P6 的 F2-R 执行脚本只读消费）。

- [ ] **Step 1: Write the failing test**

```python
"""tests/test_kb_contracts.py — P−1 冻结契约存在且自洽。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import path  # noqa: E402


def test_belief_weights_frozen_uncalibrated():
    w = json.loads(path.belief_weights_path().read_text(encoding="utf-8"))
    assert w["profile"] == "ML_BELIEF_V0_UNCALIBRATED"
    assert w["status"] == "UNCALIBRATED"
    assert w["prior_pseudo_count"] == 1.0
    assert w["w_max"] == 4.0
    assert w["humility_floor_u"] == 0.2
    assert w["independence_group_dedup"] is True
    assert "不得解释为校准概率" in w["note"]


def test_f2r_protocol_retrospective_only():
    p = json.loads(path.f2r_protocol_path().read_text(encoding="utf-8"))
    assert p["id"] == "F2-R"
    assert p["nature"] == "RETROSPECTIVE_DIAGNOSTIC"
    assert set(p["coding_categories"]) == {"USEFUL", "NON_USEFUL", "INDETERMINATE"}
    assert p["metrics"] == [
        "confirm_useful_rate", "usable_sample_useful_rate",
        "indeterminate_rate", "identification_interval",
    ]
    assert p["statistical_unit"] == "ExperimentPlan 或独立研究问题"
    assert any("不得" in x or "禁止" in x for x in p["prohibits"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_kb_contracts.py -v`
Expected: FAIL（两个 json 不存在）

- [ ] **Step 3: Write the two contracts**

`kb/ontology/belief-weights.json`：

```json
{
  "profile": "ML_BELIEF_V0_UNCALIBRATED",
  "status": "UNCALIBRATED",
  "frozen_at": "2026-12-26",
  "type_weights": {
    "MetricResult": 1.0,
    "LeaderboardSnapshot": 0.75,
    "Submission": 0.75,
    "EvidenceArtifact": 0.5,
    "ExperimentRun": 0.5,
    "LiteratureSource": 0.5,
    "LearningResource": 0.25
  },
  "verified_source_discount": 0.5,
  "prior_pseudo_count": 1.0,
  "w_max": 4.0,
  "humility_floor_u": 0.2,
  "base_rate_a": 0.5,
  "independence_group_dedup": true,
  "note": "权重为工程判断而非本域标定值；标定五步（30-50 条异质主张盲评→排序一致性→敏感性分析→回写新档+dated note）完成前，belief 分数不得解释为校准概率。u>=0.2 是模型保留的最低不确定性质量，不是真实错误概率下界。"
}
```

`kb/ontology/f2r-protocol.json`：

```json
{
  "id": "F2-R",
  "version": "1.0.0",
  "frozen_at": "2026-12-26",
  "nature": "RETROSPECTIVE_DIAGNOSTIC",
  "purpose": "对存量实验时间线得到可信的基线估计（有用实验率），不是因果证明",
  "prohibits": [
    "禁止据 F2-R 结果宣称账本或审计机制提高了实验效率",
    "禁止把 F2-R 作为 METHODOLOGY_EFFECTIVENESS_CLAIM 标 VERIFIED 的支撑（封顶 SUPPORTED）",
    "禁止按结果反向修改编码标准或实验清单"
  ],
  "coding_categories": {
    "USEFUL": "有可追溯证据表明实验解决了事前问题、缩小了不确定性或支撑了决策",
    "NON_USEFUL": "现有证据足以判定其未提供有效的新知识",
    "INDETERMINATE": "历史记录不完整，无法可靠判断"
  },
  "metrics": ["confirm_useful_rate", "usable_sample_useful_rate", "indeterminate_rate", "identification_interval"],
  "statistical_unit": "ExperimentPlan 或独立研究问题",
  "population": "冻结的连续实验清单（experiments.md 全量登记，非挑选取样）",
  "evidence_cutoff": "尽可能以实验发生当时的 commit 为证据截点；不可得时显式声明 contemporaneous 缺失",
  "source_tagging": ["contemporaneous", "retrospective"]
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_kb_contracts.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

`feat(kb): freeze belief weights (UNCALIBRATED) and F2-R retrospective protocol`

---

### Task 4: ledger.py 装载器 + validate.py 校验器（P0 内核）

**Files:**
- Create: `scripts/kb/ledger.py`
- Create: `scripts/kb/validate.py`
- Test: `tests/test_kb_ledger.py` `tests/test_kb_validate.py`
- Create: `tests/kb_fixtures.py`（共享夹具：合法种子实体/关系构造器）

**Interfaces:**
- Consumes: Task 1/2 的 path/ontology。
- Produces:
  - `ledger.Ledger`（属性 `entities: dict[str, dict]`、`relations: list[dict]`、`entity_file: dict[str, str]`、`missing_files: list[str]`；方法 `add_entity(ent: dict, stem: str) -> None`（校验 ID 正则/重复/保留字）、`add_relation(rel: dict) -> None`（校验三字段存在）、`entities_by_file() -> dict[stem, list[dict]]`）、
  - `ledger.load_ledger(kb_root=None) -> Ledger`（坏行抛 `LedgerError("file:lineno ...")`）、
  - `ledger.ledger_bytes_sha(kb_root=None) -> str`、
  - `validate.Finding(severity, code, message)` 与 `validate.fmt(f) -> "<SEVERITY> <CODE> <message>"`、
  - `validate.validate_ledger(ldg, onto, vocab) -> list[Finding]`、
  - `validate.has_hard(findings) -> bool`、
  - `validate.main(argv=None) -> int`（CLI：`python scripts/kb/validate.py`，有 HARD 时打印全部 findings 并返回 1，否则打印 `OK <n_entities> entities <n_relations> relations` 返回 0）。

- [ ] **Step 1: Write the shared fixture + failing ledger tests**

```python
"""tests/kb_fixtures.py — 共享夹具：合法最小链（真数据，来自 store-sales ffill 教训）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))


def claim_ffill():
    return {
        "id": "CLM:store-sales:ffill-fix",
        "type": "Claim",
        "created_at": "2024-08-15",
        "statement": "v1→v3 ffill 修复使 Public LB 从 2.67192 改善至 1.90248（-0.77）",
        "claim_type": "PERFORMANCE_CLAIM",
        "scope_ref": "SCP:store-sales:ffill-fix",
        "limitations": "单一竞赛单一提交时刻的公开榜分数；未含 Private 复核",
        "lifecycle_status": "ACTIVE",
        "support_state": "SUPPORTED",
        "epistemic_status": "SELF_REVIEWED",
    }


def claim_zero_fill():
    return {
        "id": "CLM:store-sales:zero-fill",
        "type": "Claim",
        "created_at": "2024-08-15",
        "statement": "用 sales=0 填充 lag 特征可改善 LB",
        "claim_type": "PERFORMANCE_CLAIM",
        "scope_ref": "SCP:store-sales:ffill-fix",
        "limitations": "仅 v2 单次对照",
        "lifecycle_status": "RETRACTED",
        "support_state": "REFUTED",
        "epistemic_status": "SELF_REVIEWED",
    }


def scope_entity():
    return {
        "id": "SCP:store-sales:ffill-fix",
        "type": "Scope",
        "applicability": "Kaggle 时序竞赛的 lag 特征管线",
        "exclusions": "非时序表格任务；test 集无滞后真值的场景",
    }


def metric_def():
    return {
        "id": "MET:store-sales:rmsle",
        "type": "MetricDefinition",
        "name": "RMSLE", "direction": "minimize",
        "aggregation": "mean", "failure_policy": "error",
    }


def val_protocol():
    return {
        "id": "VAL:store-sales:public-lb",
        "type": "ValidationProtocol",
        "split_strategy": "official_public_lb",
        "folds": "1",
        "leakage_guard": "Kaggle LB 为唯一真值来源",
    }


def res(value, rid):
    return {
        "id": f"RES:store-sales:{rid}",
        "type": "MetricResult",
        "value": str(value),
        "protocol_ref": "VAL:store-sales:public-lb",
        "pool_id": "public-lb-2024",
        "direction": "minimize",
        "evidence_state": "AVAILABLE",
    }


def plan_entity():
    return {"id": "PLAN:store-sales:v3", "type": "ExperimentPlan",
            "ir_ref": "unrecorded-pre-v0.11", "content_hash": "unrecorded"}


def run_entity():
    return {"id": "RUN:store-sales:v3", "type": "ExperimentRun",
            "plan_ref": "PLAN:store-sales:v3", "run_kind": "RECONSTRUCTED"}


def seed_entities():
    return [
        claim_ffill(), claim_zero_fill(), scope_entity(), metric_def(),
        val_protocol(), res(2.67192, "v1"), res(2.83107, "v2"), res(1.90248, "v3"),
        plan_entity(), run_entity(),
    ]


def seed_relations():
    return [
        {"from": "RES:store-sales:v3", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v1", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v2", "to": "CLM:store-sales:zero-fill", "type": "REFUTES"},
        {"from": "RUN:store-sales:v3", "to": "RES:store-sales:v3", "type": "PRODUCES"},
        {"from": "RUN:store-sales:v3", "to": "PLAN:store-sales:v3", "type": "DEPENDS_ON"},
        {"from": "CLM:store-sales:ffill-fix", "to": "SCP:store-sales:ffill-fix", "type": "APPLIES_TO"},
    ]
```

```python
"""tests/test_kb_ledger.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import ledger  # noqa: E402
import kb_fixtures as fx  # noqa: E402


def test_load_empty_scaffold(tmp_path):
    for f in ("assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations"):
        (tmp_path / "kb" / "data").mkdir(parents=True, exist_ok=True)
        (tmp_path / "kb" / "data" / f"{f}.jsonl").write_bytes(b"")
    ldg = ledger.load_ledger(tmp_path)
    assert ldg.entities == {} and ldg.relations == [] and ldg.missing_files == []


def test_load_seed_and_sha_changes_with_content(tmp_path):
    # 写入种子到正确文件（Claim→knowledge，Scope/MET/VAL→domain，RES→evaluations，PLAN/RUN→experiments，关系→relations）
    data = tmp_path / "kb" / "data"
    data.mkdir(parents=True)
    rows = {
        "knowledge": [fx.claim_ffill(), fx.claim_zero_fill()],
        "domain": [fx.scope_entity(), fx.metric_def(), fx.val_protocol()],
        "evaluations": [fx.res(2.67192, "v1"), fx.res(2.83107, "v2"), fx.res(1.90248, "v3")],
        "experiments": [fx.plan_entity(), fx.run_entity()],
    }
    for stem, ents in rows.items():
        data.joinpath(f"{stem}.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for e in ents),
            encoding="utf-8")
    data.joinpath("relations.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for r in fx.seed_relations()),
        encoding="utf-8")
    for f in ("assets", "learning"):
        data.joinpath(f"{f}.jsonl").write_bytes(b"")
    ldg = ledger.load_ledger(tmp_path)
    assert len(ldg.entities) == 10
    assert len(ldg.relations) == 6
    sha1 = ledger.ledger_bytes_sha(tmp_path)
    data.joinpath("assets.jsonl").write_text("\n", encoding="utf-8")
    assert ledger.ledger_bytes_sha(tmp_path) != sha1


def test_bad_id_rejected_on_add(tmp_path):
    ldg = ledger.Ledger()
    bad = fx.scope_entity()
    bad["id"] = "SCP:Bad ID"
    try:
        ldg.add_entity(bad, "domain")
        assert False, "expected LedgerError"
    except ledger.LedgerError:
        pass


def test_malformed_line_raises_with_location(tmp_path):
    data = tmp_path / "kb" / "data"
    data.mkdir(parents=True)
    for f in ("assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations"):
        data.joinpath(f"{f}.jsonl").write_bytes(b"")
    data.joinpath("knowledge.jsonl").write_text("{not json}\n", encoding="utf-8")
    try:
        ledger.load_ledger(tmp_path)
        assert False, "expected LedgerError"
    except ledger.LedgerError as e:
        assert "knowledge.jsonl:1" in str(e)
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_kb_ledger.py -v`
Expected: FAIL（`ModuleNotFoundError: ledger`）

- [ ] **Step 3: Implement ledger.py**

```python
"""Ledger loading: fixed 7-file JSONL store. No uuid4/wall-clock in IDs."""
import hashlib
import json
import re

import path

FILES = ("assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations")
ID_RE = re.compile(r"^[A-Z]{2,6}:[a-z0-9][a-z0-9._-]*:[a-z0-9][a-z0-9._-]*$")
_REL_KEYS = ("type", "from", "to")


class LedgerError(Exception):
    pass


def dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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


def _data_dir(kb_root):
    return (path.data_dir() if kb_root is None else kb_root / "kb" / "data")


def load_ledger(kb_root=None):
    ldg = Ledger()
    d = _data_dir(kb_root)
    for stem in FILES:
        f = d / f"{stem}.jsonl"
        if not f.exists():
            ldg.missing_files.append(stem)
            continue
        raw = f.read_bytes()
        if stem == "relations":
            _load_relations(ldg, raw, f)
        else:
            _load_entities(ldg, raw, f, stem)
    return ldg


def _load_entities(ldg, raw, f, stem):
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            ent = json.loads(line)
        except json.JSONDecodeError as e:
            raise LedgerError(f"{f.name}:{lineno} malformed json: {e}")
        ldg.add_entity(ent, stem)


def _load_relations(ldg, raw, f):
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rel = json.loads(line)
        except json.JSONDecodeError as e:
            raise LedgerError(f"{f.name}:{lineno} malformed json: {e}")
        ldg.add_relation(rel)


def ledger_bytes_sha(kb_root=None):
    d = _data_dir(kb_root)
    h = hashlib.sha256()
    for stem in FILES:
        f = d / f"{stem}.jsonl"
        h.update(f.read_bytes() if f.exists() else b"")
    return h.hexdigest()
```

- [ ] **Step 4: Run ledger tests to green**

Run: `python -m pytest tests/test_kb_ledger.py -v`
Expected: 4 passed

- [ ] **Step 5: Write failing validate tests**

```python
"""tests/test_kb_validate.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import ledger  # noqa: E402
import ontology as onto_mod  # noqa: E402
import validate as val  # noqa: E402
import kb_fixtures as fx  # noqa: E402


def _scaffold(tmp_path):
    data = tmp_path / "kb" / "data"
    data.mkdir(parents=True)
    for f in ("assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations"):
        data.joinpath(f"{f}.jsonl").write_bytes(b"")
    return tmp_path


def _write(tmp_path, stem, objs):
    p = tmp_path / "kb" / "data" / f"{stem}.jsonl"
    with p.open("a", encoding="utf-8") as fh:
        for o in objs:
            fh.write(json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")


def _seed(tmp_path):
    _scaffold(tmp_path)
    _write(tmp_path, "knowledge", [fx.claim_ffill(), fx.claim_zero_fill()])
    _write(tmp_path, "domain", [fx.scope_entity(), fx.metric_def(), fx.val_protocol()])
    _write(tmp_path, "evaluations", [fx.res(2.67192, "v1"), fx.res(2.83107, "v2"), fx.res(1.90248, "v3")])
    _write(tmp_path, "experiments", [fx.plan_entity(), fx.run_entity()])
    _write(tmp_path, "relations", fx.seed_relations())
    ldg = ledger.load_ledger(tmp_path)
    onto = onto_mod.load_ontology(ROOT)
    vocab = onto_mod.load_state_vocab(ROOT)
    return ldg, onto, vocab


def test_seed_ledger_is_clean(tmp_path):
    ldg, onto, vocab = _seed(_scaffold(tmp_path))
    findings = val.validate_ledger(ldg, onto, vocab)
    hard = [f for f in findings if f.severity == "HARD"]
    assert hard == [], [val.fmt(f) for f in hard]


def test_missing_file_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    (tmp_path / "kb" / "data" / "learning.jsonl").unlink()
    ldg2 = ledger.load_ledger(tmp_path)
    codes = {f.code for f in val.validate_ledger(ldg2, onto, vocab)}
    assert "MISSING_FILE" in codes


def test_unknown_type_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    bad = fx.scope_entity(); bad = dict(bad, id="XXX:new:weird", type="Alien")
    ldg.add_entity(bad, "domain")
    codes = {f.code for f in val.validate_ledger(ldg, onto, vocab)}
    assert "UNKNOWN_TYPE" in codes


def test_missing_required_field_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    bad = fx.claim_ffill(); del bad["limitations"]
    ldg.entities.pop(bad["id"])
    ldg.add_entity(bad, "knowledge")
    codes = {f.code for f in val.validate_ledger(ldg, onto, vocab)}
    assert "MISSING_FIELD" in codes


def test_bad_vocab_value_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    bad = dict(fx.claim_ffill(), claim_type="GUESS_CLAIM")
    ldg.entities.pop(bad["id"])
    ldg.add_entity(bad, "knowledge")
    codes = {f.code for f in val.validate_ledger(ldg, onto, vocab)}
    assert "BAD_VOCAB" in codes


def test_wrong_file_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    ldg.entity_file["CLM:store-sales:ffill-fix"] = "domain"  # Claim 误入 domain.jsonl
    codes = {f.code for f in val.validate_ledger(ldg, onto, vocab)}
    assert "WRONG_FILE" in codes


def test_relation_bad_endpoint_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    ldg.add_relation({"from": "SCP:store-sales:ffill-fix", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    codes = {f.code for f in val.validate_ledger(ldg, onto, vocab)}
    assert "REL_BAD_ENDPOINT" in codes


def test_duplicate_relation_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    ldg.add_relation({"from": "RES:store-sales:v3", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    codes = {f.code for f in val.validate_ledger(ldg, onto, vocab)}
    assert "DUP_REL" in codes


def test_self_loop_is_hard(tmp_path):
    ldg, onto, vocab = _seed(tmp_path)
    ldg.add_relation({"from": "CLM:store-sales:ffill-fix", "to": "CLM:store-sales:ffill-fix", "type": "SUPERSEDES"})
    codes = {f.code for f in val.validate_ledger(ldg, onto, vocab)}
    assert "REL_SELF_LOOP" in codes


def test_cli_exit_codes(tmp_path, capsys):
    _seed(tmp_path)
    rc = val.main(["--kb-root", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OK 10 entities 6 relations" in out
```

- [ ] **Step 6: Run validate tests to verify failure**

Run: `python -m pytest tests/test_kb_validate.py -v`
Expected: FAIL（`ModuleNotFoundError: validate`）

- [ ] **Step 7: Implement validate.py**

```python
"""Ontology-driven ledger validation. HARD findings => exit 1."""
import sys

import ledger as ledger_mod
import ontology as onto_mod
import path

HARD, WARN, INFO = "HARD", "WARN", "INFO"


class Finding:
    def __init__(self, severity, code, message):
        self.severity, self.code, self.message = severity, code, message

    def __repr__(self):
        return f"Finding({self.severity}, {self.code}, {self.message})"


def fmt(f):
    return f"{f.severity} {f.code} {f.message}"


def has_hard(findings):
    return any(f.severity == HARD for f in findings)


def validate_ledger(ldg, onto, vocab):
    out = []
    t2f = onto_mod.type_to_file(onto)
    matrix = onto_mod.endpoint_matrix(onto)

    for stem in ledger_mod.FILES:
        if stem in ldg.missing_files:
            out.append(Finding(HARD, "MISSING_FILE", f"{stem}.jsonl missing"))

    seen_pairs = set()
    for rel in ldg.relations:
        key = (rel["type"], rel["from"], rel["to"])
        if key in seen_pairs:
            out.append(Finding(HARD, "DUP_REL", f"{key}"))
        seen_pairs.add(key)

    for eid, ent in ldg.entities.items():
        t = ent.get("type")
        if t not in t2f:
            out.append(Finding(HARD, "UNKNOWN_TYPE", f"{eid} type={t!r}"))
            continue
        if ldg.entity_file.get(eid) != t2f[t]:
            out.append(Finding(HARD, "WRONG_FILE",
                               f"{eid} type={t} in {ldg.entity_file.get(eid)}, expected {t2f[t]}"))
        if not ledger_mod.ID_RE.match(eid):
            out.append(Finding(HARD, "BAD_ID", eid))
        for field in onto_mod.required_fields(onto, t):
            v = ent.get(field)
            if v is None or (isinstance(v, str) and not v.strip()):
                out.append(Finding(HARD, "MISSING_FIELD", f"{eid}.{field}"))
        for field, vkey in onto_mod.vocab_fields(onto, t).items():
            v = ent.get(field)
            if v is None:
                continue  # optional vocab field
            allowed = vocab.get(vkey, {})
            values = allowed["values"] if isinstance(allowed, dict) else allowed
            if v not in values:
                out.append(Finding(HARD, "BAD_VOCAB", f"{eid}.{field}={v!r}"))

    for rel in ldg.relations:
        rtype, frm, to = rel["type"], rel["from"], rel["to"]
        if rtype not in matrix:
            out.append(Finding(HARD, "UNKNOWN_REL", f"{rtype} {frm}->{to}"))
            continue
        if frm == to:
            out.append(Finding(HARD, "REL_SELF_LOOP", f"{rtype} {frm}"))
        fe, te = ldg.entities.get(frm), ldg.entities.get(to)
        if fe is None or te is None:
            out.append(Finding(HARD, "REL_MISSING_ENDPOINT",
                               f"{rtype} {frm}->{to} (missing {'from' if fe is None else 'to'})"))
            continue
        pair = (fe["type"], te["type"])
        if pair not in matrix[rtype]:
            out.append(Finding(HARD, "REL_BAD_ENDPOINT", f"{rtype} {pair} {frm}->{to}"))
    return out


def main(argv=None):
    root = None
    if argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--kb-root", default=None)
        args = ap.parse_args(argv)
        root = args.kb_root
    ldg = ledger_mod.load_ledger(root)
    onto = onto_mod.load_ontology(root)
    vocab = onto_mod.load_state_vocab(root)
    findings = validate_ledger(ldg, onto, vocab)
    for f in findings:
        print(fmt(f))
    if has_hard(findings):
        return 1
    print(f"OK {len(ldg.entities)} entities {len(ldg.relations)} relations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 8: Run all kb tests to green**

Run: `python -m pytest tests/test_kb_state_vocab.py tests/test_kb_ontology.py tests/test_kb_contracts.py tests/test_kb_ledger.py tests/test_kb_validate.py -v`
Expected: all passed

- [ ] **Step 9: stdlib-only 守护测试（并入本任务）**

```python
"""tests/test_kb_stdlib_only.py — scripts/kb 运行时模块禁第三方 import。"""
import ast
import sys
from pathlib import Path

ALLOWED = {  # 本仓模块 + stdlib
    "path", "ontology", "ledger", "validate", "kb_commit", "query", "build", "belief",
    "json", "re", "hashlib", "os", "sys", "argparse", "pathlib", "dataclasses", "typing",
    "collections", "itertools", "math", "datetime", "__future__",
}


def test_kb_scripts_import_stdlib_only():
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "kb"
    for py in scripts.glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module.split(".")[0]]
            for m in mods:
                assert m in ALLOWED, f"{py.name} imports {m}"
```

Run: `python -m pytest tests/test_kb_stdlib_only.py -v` — Expected: passed

- [ ] **Step 10: Commit**

`feat(kb): ledger loader + ontology-driven validator (HARD/WARN/INFO)`

---

### Task 5: kb_commit.py 统一写入入口（乐观锁 + 全图校验）

**Files:**
- Create: `scripts/kb/kb_commit.py`
- Test: `tests/test_kb_commit.py`

**Interfaces:**
- Consumes: ledger/validate/ontology/path。
- Produces: `kb_commit.apply_plan(plan: dict, kb_root=None) -> dict`；plan 形如 `{"transaction_id": str, "expected_base_sha": str, "add_entities": [ent...], "add_relations": [rel...], "lifecycle_updates": [{"id", "field": "lifecycle_status"|"support_state", "to": value}]}`；返回 `{"committed": bool, "previous_sha": str, "new_sha": str|None, "reason": str, "findings": [fmt...], "written_files": [stem...]}`。拒绝时**账本字节零变化**。CLI：`python scripts/kb/kb_commit.py --plan <file> --expected-sha <sha>`。

- [ ] **Step 1: Write the failing tests**

```python
"""tests/test_kb_commit.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import kb_commit  # noqa: E402
import ledger  # noqa: E402
import ontology as onto_mod  # noqa: E402
import kb_fixtures as fx  # noqa: E402


def _seed_root(tmp_path):
    data = tmp_path / "kb" / "data"
    data.mkdir(parents=True)
    for f in ("assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations"):
        data.joinpath(f"{f}.jsonl").write_bytes(b"")
    for stem, objs in {
        "knowledge": [fx.claim_ffill()],
        "domain": [fx.scope_entity(), fx.metric_def(), fx.val_protocol()],
        "evaluations": [fx.res(1.90248, "v3")],
        "experiments": [fx.plan_entity(), fx.run_entity()],
    }.items():
        with (data / f"{stem}.jsonl").open("a", encoding="utf-8") as fh:
            for o in objs:
                fh.write(json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    return tmp_path


def _plan(root, add_entities=(), add_relations=(), updates=()):
    return {
        "transaction_id": "tx-test-001",
        "expected_base_sha": ledger.ledger_bytes_sha(root),
        "add_entities": list(add_entities),
        "add_relations": list(add_relations),
        "lifecycle_updates": list(updates),
    }


def test_commit_appends_and_returns_new_sha(tmp_path):
    root = _seed_root(tmp_path)
    plan = _plan(root, add_entities=[fx.claim_zero_fill()],
                 add_relations=[{"from": "RES:store-sales:v3", "to": "CLM:store-sales:zero-fill", "type": "SUPPORTS"}])
    result = kb_commit.apply_plan(plan, root)
    assert result["committed"] is True, result
    ldg = ledger.load_ledger(root)
    assert "CLM:store-sales:zero-fill" in ldg.entities
    assert result["new_sha"] == ledger.ledger_bytes_sha(root)


def test_stale_base_sha_refuses_and_ledger_unchanged(tmp_path):
    root = _seed_root(tmp_path)
    before = ledger.ledger_bytes_sha(root)
    plan = _plan(root, add_entities=[fx.claim_zero_fill()])
    plan["expected_base_sha"] = "0" * 64
    result = kb_commit.apply_plan(plan, root)
    assert result["committed"] is False and result["reason"] == "BASE_SHA_CONFLICT"
    assert ledger.ledger_bytes_sha(root) == before


def test_invalid_plan_refuses_via_full_graph_validation(tmp_path):
    root = _seed_root(tmp_path)
    before = ledger.ledger_bytes_sha(root)
    bad = dict(fx.claim_zero_fill(), claim_type="GUESS_CLAIM")
    plan = _plan(root, add_entities=[bad])
    result = kb_commit.apply_plan(plan, root)
    assert result["committed"] is False and result["reason"] == "VALIDATION_FAILED"
    assert any("BAD_VOCAB" in f for f in result["findings"])
    assert ledger.ledger_bytes_sha(root) == before


def test_illegal_support_transition_refused(tmp_path):
    root = _seed_root(tmp_path)
    plan = _plan(root, updates=[{"id": "CLM:store-sales:ffill-fix", "field": "support_state", "to": "REFUTED"}])
    # ffill-fix 当前 SUPPORTED -> REFUTED 合法；改测非法跳变：UNSUPPORTED -> VERIFIED 不在转移表
    plan["lifecycle_updates"] = []
    plan["support_updates"] = [{"id": "CLM:store-sales:ffill-fix", "field": "support_state", "from": "UNSUPPORTED", "to": "VERIFIED"}]
    result = kb_commit.apply_plan(plan, root)
    assert result["committed"] is False and result["reason"] == "ILLEGAL_TRANSITION"


def test_legal_support_transition_commits(tmp_path):
    root = _seed_root(tmp_path)
    plan = _plan(root, updates=[{"id": "CLM:store-sales:ffill-fix", "field": "support_state", "from": "SUPPORTED", "to": "VERIFIED"}])
    result = kb_commit.apply_plan(plan, root)
    assert result["committed"] is True
    ldg = ledger.load_ledger(root)
    assert ldg.entities["CLM:store-sales:ffill-fix"]["support_state"] == "VERIFIED"
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_kb_commit.py -v`
Expected: FAIL（`ModuleNotFoundError: kb_commit`）

- [ ] **Step 3: Implement kb_commit.py**

```python
"""Unified ledger write entry: optimistic lock + full-graph validation + atomic swap."""
import json
import os
import sys

import ledger as ledger_mod
import ontology as onto_mod
import path
import validate as validate_mod


def _canonical_line(obj):
    return ledger_mod.dumps(obj) + "\n"


def _entity_stem(onto, ent):
    t2f = onto_mod.type_to_file(onto)
    t = ent.get("type")
    if t not in t2f:
        raise ledger_mod.LedgerError(f"unknown type: {t!r}")
    return t2f[t]


def _check_transition(vocab, entity, field, frm, to):
    spec = vocab.get(field, {})
    transitions = spec.get("transitions", {})
    current = entity.get(field)
    if current != frm:
        return f"stale current value: {field}={current!r} (plan said {frm!r})"
    if to not in transitions.get(frm, []):
        return f"illegal transition {field}: {frm} -> {to}"
    return None


def apply_plan(plan, kb_root=None):
    root = kb_root
    previous = ledger_mod.ledger_bytes_sha(root)
    result = {"committed": False, "previous_sha": previous, "new_sha": None,
              "reason": None, "findings": [], "written_files": []}
    if plan.get("expected_base_sha") != previous:
        result["reason"] = "BASE_SHA_CONFLICT"
        return result

    ldg = ledger_mod.load_ledger(root)
    onto = onto_mod.load_ontology(root)
    vocab = onto_mod.load_state_vocab(root)

    try:
        staged = {}  # stem -> list of entity dicts (copy-on-write)
        for ent in plan.get("add_entities", []):
            stem = _entity_stem(onto, ent)
            probe = ledger_mod.Ledger()
            probe.add_entity(ent, stem)  # ID/重复校验
            staged.setdefault(stem, []).append(ent)
        for rel in plan.get("add_relations", []):
            ldg.add_relation(rel)
        for upd in plan.get("lifecycle_updates", []) + plan.get("support_updates", []):
            ent = ldg.entities.get(upd["id"])
            if ent is None:
                result["reason"] = "UNKNOWN_ENTITY"
                result["findings"] = [f"unknown id {upd['id']}"]
                return result
            err = _check_transition(vocab, ent, upd["field"], upd.get("from"), upd["to"])
            if err:
                result["reason"] = "ILLEGAL_TRANSITION"
                result["findings"] = [err]
                return result
            ent[upd["field"]] = upd["to"]
        for stem, ents in staged.items():
            for ent in ents:
                ldg.add_entity(ent, stem)
    except ledger_mod.LedgerError as e:
        result["reason"] = "PLAN_INVALID"
        result["findings"] = [str(e)]
        return result

    findings = validate_mod.validate_ledger(ldg, onto, vocab)
    hard = [validate_mod.fmt(f) for f in findings if f.severity == validate_mod.HARD]
    if hard:
        result["reason"] = "VALIDATION_FAILED"
        result["findings"] = hard
        return result

    # 序列化（排序确定）→ 全部临时文件就绪后逐一原子替换
    by_file = ldg.entities_by_file()
    d = path.data_dir() if root is None else root / "kb" / "data"
    payloads = {}
    for stem in ledger_mod.FILES:
        if stem == "relations":
            rows = sorted(ldg.relations, key=lambda r: (r["type"], r["from"], r["to"]))
            payloads[stem] = "".join(_canonical_line(r) for r in rows)
        else:
            payloads[stem] = "".join(_canonical_line(e) for e in by_file.get(stem, []))
    tmps = {}
    try:
        for stem, payload in payloads.items():
            tmp = d / f"{stem}.jsonl.commit-tmp"
            with tmp.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            tmps[stem] = tmp
        for stem, tmp in tmps.items():
            os.replace(tmp, d / f"{stem}.jsonl")
    finally:
        for tmp in tmps.values():
            if tmp.exists():
                tmp.unlink()
    result["committed"] = True
    result["new_sha"] = ledger_mod.ledger_bytes_sha(root)
    result["written_files"] = sorted(tmps)
    return result


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--expected-sha", required=True)
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    plan = json.loads(open(args.plan, encoding="utf-8").read())
    plan["expected_base_sha"] = args.expected_sha
    result = apply_plan(plan, args.kb_root)
    print(json.dumps({k: v for k, v in result.items() if k != "findings"},
                     sort_keys=True, ensure_ascii=False))
    for f in result["findings"]:
        print(f)
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run commit tests to green**

Run: `python -m pytest tests/test_kb_commit.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

`feat(kb): kb_commit unified write entry (optimistic lock, transition checks, full-graph validation)`

---

### Task 6: query.py 证据链查询（support / claim / --history）

**Files:**
- Create: `scripts/kb/query.py`
- Test: `tests/test_kb_query.py`

**Interfaces:**
- Consumes: ledger/ontology/path + `kb_fixtures.seed_*`。
- Produces:
  - `query.support_chain(ldg, claim_id) -> list[str]`：确定性文本行；从 Claim 沿入边走证据（SUPPORTS 来源、RES 的 PRODUCES Run、Run 的 DEPENDS_ON Plan），行格式 `<REL(reverse arrow)> <TYPE>:<doc>:<slug> [key=val ...]`（字段取 statement/value/sha256/protocol_ref/plan_ref/run_kind/evidence_state，按字母序）；
  - `query.claim_block(ldg, claim_id, history=False) -> list[str]`：第一行 `<id> [support_state=... lifecycle=... epistemic_status=...]`，statement 行；`history=True` 追加指向该 Claim 的 REFUTES 行与 `RETRACTED` 标记；
  - `query.active_claim_ids(ldg) -> list[str]`（lifecycle==ACTIVE 且 support_state!=REFUTED，排序）；
  - `query.main(argv) -> int`：`support <CLM>` / `claim <id> [--history]` / `claims`（列出 active ids）。

- [ ] **Step 1: Write the failing tests**

```python
"""tests/test_kb_query.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import ledger  # noqa: E402
import query  # noqa: E402
import kb_fixtures as fx  # noqa: E402


def _seeded(tmp_path):
    data = tmp_path / "kb" / "data"
    data.mkdir(parents=True)
    rows = {
        "knowledge": [fx.claim_ffill(), fx.claim_zero_fill()],
        "domain": [fx.scope_entity(), fx.metric_def(), fx.val_protocol()],
        "evaluations": [fx.res(2.67192, "v1"), fx.res(2.83107, "v2"), fx.res(1.90248, "v3")],
        "experiments": [fx.plan_entity(), fx.run_entity()],
        "relations": fx.seed_relations(),
    }
    import json
    for stem, objs in rows.items():
        with (data / f"{stem}.jsonl").open("a", encoding="utf-8") as fh:
            for o in objs:
                fh.write(json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    for f in ("assets", "learning"):
        data.joinpath(f"{f}.jsonl").write_bytes(b"")
    return ledger.load_ledger(tmp_path)


def test_support_chain_walks_to_plan(tmp_path):
    ldg = _seeded(tmp_path)
    lines = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    text = "\n".join(lines)
    assert "CLM:store-sales:ffill-fix [support_state=SUPPORTED" in text
    assert "<-SUPPORTS-- RES:store-sales:v1" in text
    assert "<-SUPPORTS-- RES:store-sales:v3" in text
    assert "value=1.90248" in text and "protocol_ref=VAL:store-sales:public-lb" in text
    assert "<-PRODUCES-- RUN:store-sales:v3" in text
    assert "<-DEPENDS_ON-- PLAN:store-sales:v3" in text
    # 确定性：排序稳定，重跑一致
    assert lines == query.support_chain(ldg, "CLM:store-sales:ffill-fix")


def test_default_hides_refuted_history_shows(tmp_path):
    ldg = _seeded(tmp_path)
    ids = query.active_claim_ids(ldg)
    assert "CLM:store-sales:ffill-fix" in ids
    assert "CLM:store-sales:zero-fill" not in ids  # RETRACTED + REFUTED
    block = query.claim_block(ldg, "CLM:store-sales:zero-fill", history=True)
    text = "\n".join(block)
    assert "RETRACTED" in text and "REFUTED" in text
    assert "<-REFUTES-- RES:store-sales:v2" in text
    block_default = query.claim_block(ldg, "CLM:store-sales:zero-fill")
    assert "REFUTES" not in "\n".join(block_default)
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_kb_query.py -v`
Expected: FAIL（`ModuleNotFoundError: query`）

- [ ] **Step 3: Implement query.py**

```python
"""Query: evidence chains, claim summaries, history. Byte-deterministic output."""
import sys

import ledger as ledger_mod

_SUMMARY_FIELDS = ("statement", "value", "sha256", "protocol_ref", "plan_ref",
                   "run_kind", "evidence_state", "verify_state", "governance_status")
_IN_EDGE_ORDER = sorted(["SUPPORTS", "REFUTES", "PRODUCES", "DEPENDS_ON", "MEASURED_UNDER", "YIELDS_KNOWLEDGE"])


def _kv(ent):
    fields = sorted(k for k in _SUMMARY_FIELDS if k in ent)
    inner = " ".join(f"{k}={ent[k]}" for k in fields)
    return f" [{inner}]" if inner else ""


def support_chain(ldg, claim_id):
    ent = ldg.entities.get(claim_id)
    if ent is None:
        return [f"NOT_FOUND {claim_id}"]
    lines = [f"{claim_id} [support_state={ent.get('support_state', 'n/a')} lifecycle={ent.get('lifecycle_status', 'n/a')}]"]
    incoming = sorted(
        (r for r in ldg.relations if r["to"] == claim_id and r["type"] in ("SUPPORTS", "REFUTES")),
        key=lambda r: (r["type"], r["from"]))
    for rel in incoming:
        src = ldg.entities.get(rel["from"])
        if src is None:
            continue
        lines.append(f"  <-{rel['type']}-- {rel['from']}{_kv(src)}")
        if src["type"] == "MetricResult":
            for rel2 in sorted((r for r in ldg.relations if r["to"] == rel["from"] and r["type"] == "PRODUCES"),
                               key=lambda r: r["from"]):
                run = ldg.entities.get(rel2["from"])
                if run:
                    lines.append(f"    <-PRODUCES-- {rel2['from']}{_kv(run)}")
                    for rel3 in sorted((r for r in ldg.relations if r["from"] == rel2["from"] and r["type"] == "DEPENDS_ON"),
                                       key=lambda r: r["to"]):
                        plan = ldg.entities.get(rel3["to"])
                        if plan:
                            lines.append(f"      <-DEPENDS_ON-- {rel3['to']}{_kv(plan)}")
    return lines


def claim_block(ldg, claim_id, history=False):
    ent = ldg.entities.get(claim_id)
    if ent is None:
        return [f"NOT_FOUND {claim_id}"]
    lines = [f"{claim_id} [support_state={ent.get('support_state', 'n/a')} "
             f"lifecycle={ent.get('lifecycle_status', 'n/a')} "
             f"epistemic_status={ent.get('epistemic_status', 'n/a')}]",
             f"  {ent.get('statement', '')}"]
    if ent.get("limitations"):
        lines.append(f"  limitations: {ent['limitations']}")
    if history:
        for rel in sorted((r for r in ldg.relations if r["to"] == claim_id and r["type"] == "REFUTES"),
                          key=lambda r: r["from"]):
            lines.append(f"  <-REFUTES-- {rel['from']}")
    return lines


def active_claim_ids(ldg):
    out = []
    for eid, ent in ldg.entities.items():
        if ent.get("type") != "Claim":
            continue
        if ent.get("lifecycle_status") == "ACTIVE" and ent.get("support_state") != "REFUTED":
            out.append(eid)
    return sorted(out)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["support", "claim", "claims"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    ldg = ledger_mod.load_ledger(args.kb_root)
    if args.cmd == "support" and args.target:
        lines = support_chain(ldg, args.target)
    elif args.cmd == "claim" and args.target:
        lines = claim_block(ldg, args.target, history=args.history)
    elif args.cmd == "claims":
        lines = active_claim_ids(ldg)
    else:
        ap.error("target required for support/claim")
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run query tests to green**

Run: `python -m pytest tests/test_kb_query.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

`feat(kb): evidence-chain query (support/claims/history, deterministic)`

---

### Task 7: build.py 生成视图（GRAPH.md / GROWTH.md）

**Files:**
- Create: `scripts/kb/build.py`
- Test: `tests/test_kb_build.py`

**Interfaces:**
- Consumes: ledger/ontology/query。
- Produces: `build.render_graph_md(ldg, onto) -> str`、`build.render_growth_md(ldg) -> str`、`build.main(argv) -> int`（`--write` 时写入 `kb/generated/GRAPH.md` 与 `GROWTH.md`；无 `--write` 打印到 stdout）。输出按 ID/类型排序、零时间戳。

- [ ] **Step 1: Write the failing tests**

```python
"""tests/test_kb_build.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import build  # noqa: E402
import ontology as onto_mod  # noqa: E402
import test_kb_query as q  # noqa: E402  # 复用 _seeded


def test_render_graph_md_stable_and_sorted(tmp_path):
    ldg = q._seeded(tmp_path)
    onto = onto_mod.load_ontology(ROOT)
    a = build.render_graph_md(ldg, onto)
    b = build.render_graph_md(ldg, onto)
    assert a == b
    assert "# KB Graph" in a
    assert "| Claim | 2 |" in a
    assert "CLM:store-sales:ffill-fix" in a  # 证据链示例


def test_render_empty_ledger_stable(tmp_path):
    (tmp_path / "kb" / "data").mkdir(parents=True)
    for f in ("assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations"):
        (tmp_path / "kb" / "data" / f"{f}.jsonl").write_bytes(b"")
    import ledger
    ldg = ledger.load_ledger(tmp_path)
    onto = onto_mod.load_ontology(ROOT)
    a = build.render_graph_md(ldg, onto)
    assert "| Claim | 0 |" in a
    assert a == build.render_graph_md(ldg, onto)


def test_growth_counts_by_doc(tmp_path):
    ldg = q._seeded(tmp_path)
    g = build.render_growth_md(ldg)
    assert "store-sales" in g
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_kb_build.py -v`
Expected: FAIL（`ModuleNotFoundError: build`）

- [ ] **Step 3: Implement build.py**

```python
"""Generated views: GRAPH.md (counts + sample chains), GROWTH.md (by doc). No timestamps."""
import sys
from collections import Counter

import ledger as ledger_mod
import ontology as onto_mod
import path
import query


def render_graph_md(ldg, onto):
    lines = ["# KB Graph", ""]
    counts = Counter(e["type"] for e in ldg.entities.values())
    lines += ["## Entities", "", "| type | count |", "|---|---|"]
    for t in sorted(onto["types"]):
        lines.append(f"| {t} | {counts.get(t, 0)} |")
    rel_counts = Counter(r["type"] for r in ldg.relations)
    lines += ["", "## Relations", "", "| type | count |", "|---|---|"]
    for r in sorted(onto["relations"]):
        lines.append(f"| {r} | {rel_counts.get(r, 0)} |")
    lines += ["", "## Sample evidence chains", ""]
    for cid in query.active_claim_ids(ldg)[:3]:
        lines.append("```text")
        lines.extend(query.support_chain(ldg, cid))
        lines.append("```")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def render_growth_md(ldg):
    docs = Counter(eid.split(":")[1] for eid in ldg.entities)
    lines = ["# KB Growth", "", "| doc | entities |", "|---|---|"]
    for doc in sorted(docs):
        lines.append(f"| {doc} | {docs[doc]} |")
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    ldg = ledger_mod.load_ledger(args.kb_root)
    onto = onto_mod.load_ontology(args.kb_root)
    graph, growth = render_graph_md(ldg, onto), render_growth_md(ldg)
    if args.write:
        gen = path.generated_dir() if args.kb_root is None else args.kb_root / "kb" / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        with (gen / "GRAPH.md").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(graph)
        with (gen / "GROWTH.md").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(growth)
        print(f"written {gen / 'GRAPH.md'} {gen / 'GROWTH.md'}")
    else:
        print(graph, end="")
        print(growth, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run build tests to green**

Run: `python -m pytest tests/test_kb_build.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

`feat(kb): generated views GRAPH/GROWTH (deterministic, empty-ledger safe)`

---

### Task 8: 种子账本入库 + kb/README.md + 端到端验证

**Files:**
- Create: `kb/seed/seed-plan.json`（kb_commit 计划）
- Create: `kb/README.md`
- Modify: `kb/data/*.jsonl`（经 kb_commit 写入，不手改）

**Interfaces:**
- Consumes: Task 4/5/6/7 全部产物。
- Produces: 0 校验错误的种子账本（10 实体 / 6 关系，真数据：store-sales ffill 教训），GRAPH.md/GROWTH.md 生成视图，`kb/README.md` 索引（含 not_established 指针）。

- [ ] **Step 1: 生成 seed-plan.json**

用 Python 脚本从 `tests/kb_fixtures.py` 生成（**复用夹具避免两处漂移**）：

```bash
python - <<'PY'
import json, sys
sys.path.insert(0, "tests")
import kb_fixtures as fx
plan = {
    "transaction_id": "tx-seed-2026-12-26",
    "expected_base_sha": "__FILL_AFTER_SCAFFOLD__",
    "add_entities": fx.seed_entities(),
    "add_relations": fx.seed_relations(),
    "lifecycle_updates": [],
}
open("kb/seed/seed-plan.json", "w", encoding="utf-8").write(
    json.dumps(plan, sort_keys=True, ensure_ascii=False, indent=2))
print("entities:", len(plan["add_entities"]), "relations:", len(plan["add_relations"]))
PY
```

（`mkdir -p kb/seed` 先行；`__FILL_AFTER_SCAFFOLD__` 在下一步用真实 sha 替换。）

- [ ] **Step 2: 校验器先行确认空账本干净，再写入**

```bash
python scripts/kb/validate.py          # 空账本：OK 0 entities 0 relations
SHA=$(python -c "import sys; sys.path.insert(0,'scripts/kb'); import ledger; print(ledger.ledger_bytes_sha())")
echo "$SHA" > kb/seed/base-sha.txt    # ① 先落盘真实 sha
python - <<'PY'
# ② 再把 seed-plan.json 的占位 sha 换成真实值
import json
p = json.load(open("kb/seed/seed-plan.json", encoding="utf-8"))
p["expected_base_sha"] = open("kb/seed/base-sha.txt", encoding="utf-8").read().strip()
json.dump(p, open("kb/seed/seed-plan.json", "w", encoding="utf-8"), sort_keys=True, ensure_ascii=False, indent=2)
PY
python scripts/kb/kb_commit.py --plan kb/seed/seed-plan.json --expected-sha "$SHA"
python scripts/kb/validate.py          # 期望：OK 10 entities 6 relations
```

- [ ] **Step 3: 端到端证据链验证**

```bash
python scripts/kb/query.py support CLM:store-sales:ffill-fix
# 期望：CLM 行 + <-SUPPORTS-- RES:v1/v3 + value/protocol_ref + <-PRODUCES-- RUN + <-DEPENDS_ON-- PLAN
python scripts/kb/query.py claim CLM:store-sales:zero-fill --history
# 期望：RETRACTED + REFUTED 标记 + <-REFUTES-- RES:v2
python scripts/kb/build.py --write
python -m pytest tests/ -q   # 全仓测试（含既有 ExperimentIR/DecisionTrace/governance 套件）全绿
```

- [ ] **Step 4: 写 kb/README.md**

```markdown
# KB — 可审计知识账本

机器账本：`kb/data/*.jsonl`（7 文件，ontology 驱动）。合同：`kb/ontology/`（本体/状态词表/信念权重/F2-R 协议）。

## 查询

    python scripts/kb/query.py support <CLM_ID>   # 结论 → 证据 → 工件（sha256）
    python scripts/kb/query.py claim <ID> [--history]
    python scripts/kb/query.py claims              # 当前有效主张
    python scripts/kb/validate.py                  # 0 errors 为绿线
    python scripts/kb/build.py --write             # 重建 generated/ 视图

## 纪律

- 推翻而非删除：REFUTES/SUPERSEDES 边 + 历史保留；query 默认只回 ACTIVE。
- ACTIVE ≠ VERIFIED：support_state 与 belief 标记必须一起看。
- 写入只走 `scripts/kb/kb_commit.py`（乐观锁 + 全图校验）；禁止手改 jsonl。
- not_established 清单：`sop-package/manifest.yaml`（P2 落地前见 spec §7.1）。

## 计划与进度

spec：`docs/superpowers/specs/2026-12-26-auditable-kb-upgrade-design.md`；
计划：`docs/superpowers/plans/2026-12-26-auditable-kb-phase1.md`（P−1/P0/P1）。
```

- [ ] **Step 5: Commit**

`feat(kb): seed ledger with real store-sales evidence chain + README (validate 0 errors)`

---

## 后续计划（本计划不含，逐期另文）

- **Plan 2（P2 治理）**：sop-package manifest + 13 条规则映射 + 每规则 ≥1 变异体（test_gates.py）+ verify_citations/lit_audit 移植（OpenAlex 客户端、三态判定、离线 replay fixture）。
- **Plan 3（P3 审计）**：audit.py D1–D6 + test_audit_gates 负例（KB_ROOT 副本变异注入）+ --record + 字段引用完整性（D5 扩展：scope_ref/protocol_ref/competition_ref 等 field-ref 解析检查）。
- **Plan 4（P4 信念层）**：belief.py（消费 belief-weights.json + independence_group 去重）+ known_unknowns 进 query + 敏感性分析。
- **Plan 5（P5 迁移）**：lessons/competitions/experiments/principles 回填 + skills L0/L1/L2 三级登记 + 迁移报告。
- **Plan 6（P6 运行时）**：AGENTS.md 重写 + MCP 4 工具 + F2-R 执行 + D7/D8 CI job。

## Self-Review 记录（写计划后自检）

1. **Spec 覆盖**：P−1 四合同（ontology/state-vocab/belief-weights/f2r-protocol）→ Task 1/2/3；P0（校验器先于写入、kb_commit 事务）→ Task 4/5；P1（query/build 字节稳定）→ Task 6/7；种子端到端 → Task 8。spec 的 known_unknowns 依赖 belief（P4），从 P1 挪到 Plan 4——已在 Task 6 接口处留 `claims` 命令，`known_unknowns` 随 belief 落地。
2. **占位符扫描**：无 TBD/TODO；所有代码步均给全文。`__FILL_AFTER_SCAFFOLD__` 是 seed-plan 的运行时占位符，Task 8 Step 2 给出了确定性的填充命令序列。
3. **类型一致性**：`Ledger.add_entity/add_relation/entities_by_file`、`validate.validate_ledger/Finding/fmt/has_hard/main`、`kb_commit.apply_plan`、`query.support_chain/claim_block/active_claim_ids`、`build.render_graph_md/render_growth_md` 在定义任务与消费任务间签名一致；夹具 `kb_fixtures.seed_entities/seed_relations` 被 Task 4/5/6/7/8 复用。
4. **Review Focus**：五项全部落测——缺文件（Task 4 `test_missing_file_is_hard`）、sha 漂移（Task 5 `test_stale_base_sha_refuses_and_ledger_unchanged`）、推翻可见性（Task 6 `test_default_hides_refuted_history_shows`）、重复边（Task 4 `test_duplicate_relation_is_hard`）、空账本视图（Task 7 `test_render_empty_ledger_stable`）。
