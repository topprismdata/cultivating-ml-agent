# 可审计知识账本 Phase 1 实施计划 v3.1（P−1 合同冻结 + P0 账本内核 + P1 查询视图）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立 `kb/` 可审计知识账本的冻结合同（本体/状态词表/内核契约/信念权重/F2-R 协议）与运行内核（严格装载、校验、带恢复的事务写入、证据链查询、生成视图），并用真实数据种子完成端到端验收。

**Architecture:** 固定 7 文件 JSONL 账本 + JSON 机器契约 + 扁平 stdlib-only 脚本（scripts/kb/）。写入唯一入口 `kb_commit.py`：乐观锁 → 内存暂存（转移表+证据准入+ART 不可变+全图校验）→ 世代暂存目录 + commit 标记 → 原子替换 → 事务日志；**任何中断后 load 必恢复到完整旧态或完整新态**（GPT PLAN-R1 B01）。

**Tech Stack:** Python ≥3.8 stdlib、pytest（仓库既有）。

**Spec:** `docs/superpowers/specs/2026-12-26-auditable-kb-upgrade-design.md`

**GPT 评审证据：** 设计 R1 `docs/superpowers/gpt-reviews/2026-12-26-kb-upgrade-design-reply.md`；计划 R1 `…/2026-12-26-kb-phase1-plan-reply.md`；计划 R2 `…/2026-12-26-kb-phase1-plan-v2-reply.md`；计划 R3 `…/2026-12-26-kb-phase1-plan-v3-reply.md`（**AUTHORIZED**：按 v3 十任务实施，无须再重审；两项执行期强制关闭条件——R3-01 锁异常退出恢复+持久化保证范围、R3-02 ART 可取得性+git 不可变版本 sha 一致性——已折入 Global Constraints / Review Focus / T4a / T4b / T5a / T5b / T10 / Release Gate；代码与测试结果下一轮提交验收）。

## Global Constraints

- `scripts/kb/` 运行时模块 **stdlib-only**（禁 yaml/mlflow/sklearn/pandas）；AST 守护测试锁定。
- 机器契约 JSON 单一来源：`kb/ontology/{ontology,state-vocab,kernel-contracts,belief-weights,f2r-protocol}.json`；spec 的 state-vocab.yaml 落地为 .json（已记录偏差）。
- **严格 JSON 解析**：拒绝重复键、`NaN`/`Infinity`、根非对象（GPT R03）。
- **身份摘要 manifest-v1**：`ledger_identity_sha = sha256(canonical([{path,bytes,sha256}×7 固定序]))`，绑定文件边界与长度（GPT R02）；`build.py` 另写 `contract_bundle_sha256` 覆盖五份契约（GPT R07）。
- ID 一律 `<PREFIX>:<doc>:<slug>`，无 uuid4/墙钟；ID 前缀段必须等于类型的 prefix（BAD_PREFIX，GPT I03）。
- **校验器先于第一次写入存在**；**结构性引用完整性在 P0（HARD）**：ref_fields 存在性+目标类型（GPT B02）；语义/质量检查留 P2/P3 audit。
- **证据准入**（GPT B03 + PLAN-R2 B03-R2）：同一准入门用于 `support_updates` 与 `add_entities` 里新建的 Claim，且在**最终拟提交全图**上判定。→SUPPORTED/→REFUTED 需 ≥1 条**合格证据边**（ONTOLOGY-legal 关系且源实体通过 qualify 谓词：MetricResult.evidence_state==AVAILABLE / EvidenceArtifact.sha256 为 64 位小写十六进制 / LiteratureSource.verify_state==VERIFIED / LeaderboardSnapshot.score 非空 / Submission.prediction_artifact_ref 可解析；ExperimentRun、LearningResource 等**不算**合格证据源——仅存在关系边≠证据充分）；→VERIFIED 在 P1 锁定（VERIFIED_LOCKED_P1）；REFUTED→SUPPORTED 需 `reinstate_basis` 且边只增不删。**CHAIN_COMPLETE 仅表示证据链结构完整，不代表工件内容已获独立核验**（输出必须带该声明）。
- **ART 不可变**：已存在 EvidenceArtifact 的 id 以不同 sha256/path 再登记 → ART_IDENTITY_CONFLICT 拒绝（GPT B03/B04）。
- **锁与失效应答**（GPT R3-01）：`.lock` 记录 `{pid, started}`；失效判定=属主进程已死或 start-token 不匹配（同主机）；回收走原子 rename（`.lock.stale-<pid>`）再 unlink 再重试；活锁/无法识别的锁**绝不强删**（`LOCK_TIMEOUT` / `CORRUPT_LOCK` fail-closed）；`KB_LOCK_TIMEOUT` 环境变量可调（默认 5s）。**持久化保证范围**：进程崩溃=保证（原子文件操作+标记恢复）；断电=**不保证**（P1 无 fsync 合同，事后用 `ledger_identity_sha`+validate 检查）。
- **ART 可取得性**（GPT R3-02）：`_qualifies(EvidenceArtifact)` = sha256 为 64 位小写十六进制**且** path（相对 kb_root）可读且文件内容哈希等于记录 sha256；validate HARD 校验 `ART_UNOBTAINABLE` / `ART_SHA_MISMATCH`；`recoverable_from=git` 必须带 40 位小写十六进制 `revision`（不可变 git 对象）且 validate 校验 `git show revision:path` 的 sha256 与记录一致（`ART_REVISION_MISSING` / `ART_REVISION_MISMATCH`；git 不可用 → WARN `ART_GIT_UNCHECKED`）。
- **事务恢复**（GPT B01 + PLAN-R2 B01-R2 + advisor 回执窗口）：暂存目录 `.staging-<txid>/` + 提交标记 `.commit-<txid>.json`（字段 `transaction_id/plan_digest/previous_sha/new_sha/staging/files`，files 为 7 文件新 sha256 manifest）+ 事务日志 `.transactions.jsonl` + 排他锁 `.lock`。持久化顺序：暂存写全 → 写标记 → 逐文件 os.replace → 追加日志 → 删标记 → 清暂存。recover 在读/写前持锁执行，**状态由内容 identity 判定而非暂存文件是否存在**：逐文件校验——目标 sha256 已等于新 manifest 的跳过；否则暂存文件须校验等于新 manifest 才替换；全部可补完则替换后 `identity==new_sha → COMMITTED_RECOVERED`（已登记则只清理）；不可补完且 `identity==previous_sha → ROLLED_BACK_INCOMPLETE_STAGING`；两者皆非 → **fail-closed 抛 LedgerError UNRECOVERABLE_MIXED_STATE**（标记与暂存保留，禁止读写）。**标记损坏 → fail-closed（保留标记不删，禁止继续读写）**；日志已有同 txid 的 COMMITTED\* → 只清理不重复记日志；同 txid 重放必须 plan_digest 相同，否则 TXID_REUSE_CONFLICT；无标记遗弃暂存 → 丢弃。load/validate/query/commit 均经同一锁，恢复期间无中间态被观察。
- 全部输出 byte-deterministic（`sort_keys`、无时间戳）；查询/校验使用同一恢复后快照。
- 测试输入三类分离（GPT I06）：共享正向 fixture / 独立负例（各测试内联）/ 真实冻结样本（T10 独立脚本，不复用 fixture 构造代码）。
- pytest 自动入 CI；文档中文；分支 `upgrade/auditable-kb`；每任务结束全绿并提交。

## Review Focus

1. **中断一致性**：替换中途崩溃/重启后，读者只会得到完整旧态或完整新态，绝不出现 7 文件新旧混合；回执丢失窗口（全替换完、日志追加前崩溃）必须按内容补记 COMMITTED_RECOVERED，不得记成 ROLLED_BACK；损坏标记与无恢复依据的混合态必须 fail-closed 拒绝读写而非删标记继续 → T7 `test_interrupt_mid_swap_recovers_to_new_state`、`test_crash_after_full_swap_before_log_recovers_committed`、`test_corrupt_marker_fails_closed`、`test_unrecoverable_mixed_state_fails_closed`。
2. **重复提交**：回执丢失后同 transaction_id 同内容重放 → 幂等返回已登记 new_sha；同 txid 不同内容 → TXID_REUSE_CONFLICT → T7 `test_commit_and_idempotent_replay`、`test_txid_reuse_with_different_content_refused`。
3. **证据状态不可空升**：无合格证据边的 UNSUPPORTED→SUPPORTED（含 add_entities 直接建 SUPPORTED/REFUTED/VERIFIED）、无条件→VERIFIED、无 REFUTES→REFUTED、非合格证据源（evidence_state!=AVAILABLE 的 RES、坏 sha 的 ART）全部拒绝 → T6 `test_admission_*`、`test_entity_created_*`、`test_non_qualifying_evidence_source_refused`。
4. **证据链诚实**：支持链必须报告 CHAIN_COMPLETE / CHAIN_INCOMPLETE / UNSUPPORTED 三态，CHAIN_COMPLETE 必须附"结构完整≠内容已核验"声明，环必须截断标注，不得把链缺失渲染成正常结束 → T8 `test_chain_status_and_walk`、`test_chain_complete_carries_disclaimer`、`test_cycle_terminated`。
5. **规范 JSON**：重复键/NaN/Infinity/根非对象全部拒载 → T4 `test_strict_parse_*`。
6. **失效锁与子进程崩溃**（R3-01）：持有锁的进程 `os._exit` 后，遗留锁必须被安全回收且账本恢复完成；活着的持有者不得被抢占；损坏锁 fail-closed → T4a `test_stale_lock_from_dead_subprocess_is_reclaimed`、`test_live_lock_is_not_stolen`、`test_corrupt_lock_fails_closed`；T7 `test_subprocess_crash_mid_swap_recovers`。
7. **合法格式但不可取得的工件**（R3-02）：64 位合法 sha 但文件不存在的 ART 不得充当合格证据；git 版本必须绑定不可变对象并校验一致性 → T6 `test_valid_format_but_unobtainable_artifact_refused`、`test_obtainable_artifact_passes_admission`；T5b `test_art_unobtainable_sha_mismatch_and_revision_missing`、`test_art_git_revision_consistency`。

---

### Task 1: kb 骨架 + state-vocab.json（B01 合同冻结）

**Files:**
- Create: `kb/ontology/state-vocab.json`
- Create: `kb/data/{assets,domain,evaluations,experiments,knowledge,learning,relations}.jsonl`（0 字节）
- Create: `kb/data/.gitignore`（内容：`.staging-*`、`.commit-*`、`.transactions.jsonl`）
- Create: `scripts/kb/path.py`
- Test: `tests/test_kb_state_vocab.py`

**Interfaces:**
- Produces: `path.kb_root() -> Path`（`KB_ROOT` 环境变量优先，缺省仓库根）、`path.kb_dir() / data_dir() / ontology_dir() / ontology_path() / state_vocab_path() / kernel_contracts_path() / belief_weights_path() / f2r_protocol_path() / generated_dir()`。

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
            assert to in v["values"]
    assert v["transitions"]["SUPERSEDED"] == []


def test_support_state_transitions_closed():
    v = _vocab()["support_state"]
    assert set(v["values"]) == {"UNSUPPORTED", "SUPPORTED", "VERIFIED", "REFUTED"}
    for frm, targets in v["transitions"].items():
        for to in targets:
            assert to in v["values"]
    assert "UNSUPPORTED" in v["transitions"]["SUPPORTED"]


def test_claim_type_evidence_state_sub_purpose():
    v = _vocab()
    assert len(v["claim_type"]) == 5
    assert len(v["evidence_state"]) == 6
    assert v["submission_purpose"] == ["OFFICIAL", "TECHNICAL_VERIFICATION"]


def test_lit_audit_mapping_covers_all_verdicts():
    m = _vocab()["lit_audit_mapping"]
    assert set(m) == {"FOUND", "MISMATCH", "NOT_FOUND", "BLOCKED", "BAD_KEY", "NO_INDEX"}
    assert set(_vocab()["verify_state"]) == set(m.values())


def test_kernel_contracts_exist(tmp_path):
    kc = json.loads(path.kernel_contracts_path().read_text(encoding="utf-8"))
    assert set(kc) >= {"ledger_format", "transaction", "query"}
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_kb_state_vocab.py -v`
Expected: FAIL（文件不存在）

- [ ] **Step 3: Write path.py + state-vocab.json + 空文件**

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
```

`kb/ontology/state-vocab.json`：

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
  "claim_type": ["PERFORMANCE_CLAIM", "METHODOLOGY_EFFECTIVENESS_CLAIM", "DATA_PROPERTY_CLAIM", "MECHANISM_CLAIM", "APPLICABILITY_CLAIM"],
  "evidence_state": ["AVAILABLE", "UNSUPPORTED", "UNAVAILABLE", "STALE", "INVALID", "UNKNOWN"],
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

再创建 7 个 0 字节 jsonl 与 `kb/data/.gitignore`（`.staging-*` / `.commit-*` / `.transactions.jsonl` 三行）。

- [ ] **Step 4: Run to green** — `python -m pytest tests/test_kb_state_vocab.py -v` → 5 passed（kernel_contracts 断言先删去或放到 T3？**放 T3**：本任务测试只留前 4 个。）
- [ ] **Step 5: Commit** — `feat(kb): freeze state vocabulary + kb scaffold`

---

### Task 2: ontology.json v1.0.0 + 加载器

**Files:**
- Create: `kb/ontology/ontology.json`
- Create: `scripts/kb/ontology.py`
- Test: `tests/test_kb_ontology.py`

**Interfaces:**
- Produces: `ontology.load_ontology() / load_state_vocab() -> dict`、`files_map(onto) / type_to_file(onto) / endpoint_matrix(onto) / required_fields(onto, t) / vocab_fields(onto, t) / ref_fields(onto, t) -> dict[field, expected_type] / prefix_of(onto, t)`。

- [ ] **Step 1: Write the failing test**

```python
"""tests/test_kb_ontology.py"""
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
EXPECTED_RELS = {"SUPPORTS", "REFUTES", "SUPERSEDES", "PRODUCES", "DEPENDS_ON",
                 "YIELDS_KNOWLEDGE", "DERIVED_FROM", "APPLIES_TO", "MEASURED_UNDER", "EVOLVED_INTO"}


def test_types_and_relations():
    o = ontology.load_ontology()
    assert set(o["types"]) == EXPECTED_TYPES
    assert set(o["relations"]) == EXPECTED_RELS


def test_prefix_matches_id_namespace():
    o = ontology.load_ontology()
    assert o["types"]["Claim"]["prefix"] == "CLM"
    assert o["types"]["LeaderboardSnapshot"]["prefix"] == "LB"
    assert o["format"]["identity"] == "manifest-v1"


def test_ref_fields_structural_contract():
    o = ontology.load_ontology()
    assert ontology.ref_fields(o, "Claim") == {"scope_ref": "Scope"}
    assert ontology.ref_fields(o, "MetricResult") == {"protocol_ref": "ValidationProtocol"}
    assert ontology.ref_fields(o, "Submission") == {
        "competition_ref": "Competition", "run_ref": "ExperimentRun",
        "prediction_artifact_ref": "EvidenceArtifact"}
    assert ontology.ref_fields(o, "Scope") == {}


def test_endpoint_matrix_pairs_known():
    o = ontology.load_ontology()
    for rel, pairs in ontology.endpoint_matrix(o).items():
        for frm, to in pairs:
            assert frm in EXPECTED_TYPES and to in EXPECTED_TYPES


def test_cycle_prone_relations_flagged():
    o = ontology.load_ontology()
    assert o["relations"]["SUPERSEDES"]["same_type_only"] is True
    assert o["relations"]["EVOLVED_INTO"]["same_type_only"] is True
```

- [ ] **Step 2: Run to verify failure** — FAIL（文件不存在）

- [ ] **Step 3: Write ontology.json + ontology.py**

`scripts/kb/ontology.py`：

```python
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
```

`kb/ontology/ontology.json`（22 类型全量；每类型含 `ref_fields`——结构性引用合同，GPT B02）：

```json
{
  "version": "1.0.0",
  "frozen_at": "2026-12-26",
  "id_pattern": "^[A-Z]{2,6}:[a-z0-9][a-z0-9._-]*:[a-z0-9][a-z0-9._-]*$",
  "format": {
    "identity": "manifest-v1",
    "encoding": "utf-8",
    "newline": "\n",
    "canonical_json": {"sort_keys": true, "separators": [",", ":"], "ensure_ascii": false},
    "file_order": ["assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations"],
    "identity_formula": "sha256(canonical_json([{path,bytes,sha256} x7 in file_order]))"
  },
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
    "Competition": {"prefix": "COMP", "required": ["platform", "namespace", "official_url"], "vocab_fields": {}, "ref_fields": {}},
    "MLTask": {"prefix": "TASK", "required": ["task_family", "objective"], "vocab_fields": {}, "ref_fields": {}},
    "DatasetSnapshot": {"prefix": "DATA", "required": ["data_ref", "fingerprint", "freeze_at"], "vocab_fields": {}, "ref_fields": {}},
    "FeatureSet": {"prefix": "FEAT", "required": ["construction_ref", "columns_digest"], "vocab_fields": {}, "ref_fields": {}},
    "ValidationProtocol": {"prefix": "VAL", "required": ["split_strategy", "folds", "leakage_guard"], "vocab_fields": {}, "ref_fields": {}},
    "MetricDefinition": {"prefix": "MET", "required": ["name", "direction", "aggregation", "failure_policy"], "vocab_fields": {}, "ref_fields": {}},
    "ExperimentPlan": {"prefix": "PLAN", "required": ["ir_ref", "content_hash"], "vocab_fields": {}, "ref_fields": {}},
    "ExperimentRun": {"prefix": "RUN", "required": ["plan_ref", "run_kind"], "vocab_fields": {"run_kind": "run_kind"}, "ref_fields": {"plan_ref": "ExperimentPlan"}},
    "EvidenceArtifact": {"prefix": "ART", "required": ["path", "sha256", "role"], "vocab_fields": {}, "ref_fields": {}},
    "MetricResult": {"prefix": "RES", "required": ["value", "protocol_ref", "pool_id", "direction", "evidence_state"], "vocab_fields": {"evidence_state": "evidence_state"}, "ref_fields": {"protocol_ref": "ValidationProtocol"}},
    "Submission": {"prefix": "SUB", "required": ["competition_ref", "run_ref", "prediction_artifact_ref", "submission_purpose", "submitted_at"], "vocab_fields": {"submission_purpose": "submission_purpose"}, "ref_fields": {"competition_ref": "Competition", "run_ref": "ExperimentRun", "prediction_artifact_ref": "EvidenceArtifact"}},
    "LeaderboardSnapshot": {"prefix": "LB", "required": ["competition_ref", "captured_at", "public_or_private", "metric_ref", "score", "evidence_artifact_ref"], "vocab_fields": {}, "ref_fields": {"competition_ref": "Competition", "metric_ref": "MetricDefinition", "evidence_artifact_ref": "EvidenceArtifact"}},
    "ModelAsset": {"prefix": "MOD", "required": ["format", "weight_ref"], "vocab_fields": {}, "ref_fields": {}},
    "Claim": {"prefix": "CLM", "required": ["statement", "claim_type", "scope_ref", "limitations", "support_state", "lifecycle_status"], "vocab_fields": {"claim_type": "claim_type", "support_state": "support_state", "lifecycle_status": "lifecycle_status", "epistemic_status": "epistemic_status"}, "ref_fields": {"scope_ref": "Scope"}},
    "Scope": {"prefix": "SCP", "required": ["applicability", "exclusions"], "vocab_fields": {}, "ref_fields": {}},
    "Hypothesis": {"prefix": "HYP", "required": ["prediction", "plan_ref"], "vocab_fields": {}, "ref_fields": {"plan_ref": "ExperimentPlan"}},
    "Decision": {"prefix": "DEC", "required": ["trace_ref", "options_considered"], "vocab_fields": {}, "ref_fields": {}},
    "Skill": {"prefix": "SKL", "required": ["skill_path", "sha256", "governance_status"], "vocab_fields": {"governance_status": "governance_status", "derivation_type": "derivation_type"}, "ref_fields": {}},
    "LiteratureSource": {"prefix": "LIT", "required": ["identifier", "title", "verify_state", "independence_group"], "vocab_fields": {"verify_state": "verify_state"}, "ref_fields": {}},
    "LearningResource": {"prefix": "LRN", "required": ["source_kind", "verbatim_path", "origin", "independence_group"], "vocab_fields": {}, "ref_fields": {}},
    "PolicyAsset": {"prefix": "POL", "required": ["policy_ref", "sha256", "locked_at"], "vocab_fields": {}, "ref_fields": {}},
    "Authority": {"prefix": "AUT", "required": ["identity", "role"], "vocab_fields": {}, "ref_fields": {}}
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

- [ ] **Step 4: Run to green** — 6 passed
- [ ] **Step 5: Commit** — `feat(kb): freeze ontology v1.0.0 (types/relations/ref_fields/format)`

---

### Task 3: kernel-contracts.json + belief-weights.json + f2r-protocol.json（P−1 收尾）

**Files:**
- Create: `kb/ontology/kernel-contracts.json`、`kb/ontology/belief-weights.json`、`kb/ontology/f2r-protocol.json`
- Test: `tests/test_kb_contracts.py`

**Interfaces:**
- Produces: 内核三合同（格式/事务/查询——GPT I02 的轻量合同，单文件单权威）；belief 权威配置（P4 只读消费）；F2-R 编码标准（P6 只读消费）。

- [ ] **Step 1: Write the failing test**

```python
"""tests/test_kb_contracts.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import path  # noqa: E402


def test_kernel_contracts_sections():
    kc = json.loads(path.kernel_contracts_path().read_text(encoding="utf-8"))
    lf = kc["ledger_format"]
    assert lf["identity"] == "manifest-v1"
    assert lf["strict_parse"] == {"reject_duplicate_keys": True, "reject_nan_infinity": True, "root_must_be_object": True}
    tx = kc["transaction"]
    assert set(tx["states"]) == {"REJECTED_PRE_COMMIT", "INTERRUPTED_PENDING_RECOVERY", "COMMITTED", "COMMITTED_IDEMPOTENT"}
    assert "RECOVER" in tx["recovery_policy"] or "recover" in tx["recovery_policy"]
    adm = tx["admission"]
    assert "SUPPORTS" in adm["to_SUPPORTED"] and adm["to_VERIFIED"] == "VERIFIED_LOCKED_P1"
    assert "REFUTES" in adm["to_REFUTED"] and "reinstate_basis" in adm["REFUTED_to_SUPPORTED"]
    q = kc["query"]
    assert set(q["views"]) == {"active_claim_ids", "default_visible_claim_ids", "actionable_claim_ids"}
    assert set(q["support_chain_statuses"]) == {"CHAIN_COMPLETE", "CHAIN_INCOMPLETE", "UNSUPPORTED"}
    assert "结构完整" in q["chain_complete_disclaimer"] and "不代表" in q["chain_complete_disclaimer"]
    assert adm["applies_to"] == ["support_updates", "add_entities", "final_staged_graph"]
    assert adm["qualifying_evidence"]["MetricResult"]["equals"] == "AVAILABLE"
    rec = tx["recovery"]
    assert rec["corrupt_marker"] == "FAIL_CLOSED"
    assert "per_file_target_sha256" in rec["verify"]
    assert tx["lock"]["path"] == "kb/data/.lock"
    assert "stale" in tx["lock"] and "NEVER force-delete" in tx["lock"]["stale"]
    assert tx["durability_scope"]["process_crash"].startswith("GUARANTEED")
    assert "NOT_GUARANTEED" in tx["durability_scope"]["power_loss"]
    assert tx["marker_fields"] == ["transaction_id", "plan_digest", "previous_sha", "new_sha", "staging", "files"]
    assert tx["same_txid_digest_binding"] == "TXID_REUSE_CONFLICT"
    assert tx["tx_log_statuses"]["committed"] == ["COMMITTED", "COMMITTED_RECOVERED"]
    assert adm["qualifying_evidence"]["EvidenceArtifact"]["and"].startswith("OBTAINABLE")
    assert kc["artifact_integrity"]["validate_checks"] == [
        "ART_UNOBTAINABLE", "ART_SHA_MISMATCH", "ART_REVISION_MISSING", "ART_REVISION_MISMATCH"]


def test_belief_weights_uncalibrated():
    w = json.loads(path.belief_weights_path().read_text(encoding="utf-8"))
    assert w["profile"] == "ML_BELIEF_V0_UNCALIBRATED" and w["status"] == "UNCALIBRATED"
    assert w["w_max"] == 4.0 and w["humility_floor_u"] == 0.2
    assert w["independence_group_dedup"] is True
    assert "不得解释为校准概率" in w["note"]


def test_f2r_protocol():
    p = json.loads(path.f2r_protocol_path().read_text(encoding="utf-8"))
    assert p["nature"] == "RETROSPECTIVE_DIAGNOSTIC"
    assert set(p["coding_categories"]) == {"USEFUL", "NON_USEFUL", "INDETERMINATE"}
    assert len(p["prohibits"]) >= 3
```

- [ ] **Step 2: Run to verify failure**

- [ ] **Step 3: Write the three contracts**

`kb/ontology/kernel-contracts.json`：

```json
{
  "version": "1.0.0",
  "frozen_at": "2026-12-26",
  "ledger_format": {
    "identity": "manifest-v1",
    "encoding": "utf-8",
    "newline": "\n",
    "one_json_object_per_line": true,
    "blank_lines_ignored": true,
    "file_order": ["assets", "domain", "evaluations", "experiments", "knowledge", "learning", "relations"],
    "canonical_json": {"sort_keys": true, "separators": [",", ":"], "ensure_ascii": false},
    "identity_formula": "sha256(canonical_json([{path,bytes,sha256} x7 in file_order]))",
    "strict_parse": {"reject_duplicate_keys": true, "reject_nan_infinity": true, "root_must_be_object": true}
  },
  "transaction": {
    "entry": "scripts/kb/kb_commit.py",
    "states": ["REJECTED_PRE_COMMIT", "INTERRUPTED_PENDING_RECOVERY", "COMMITTED", "COMMITTED_IDEMPOTENT"],
    "staging_dir": "kb/data/.staging-<txid>/",
    "commit_marker": "kb/data/.commit-<txid>.json",
    "marker_fields": ["transaction_id", "plan_digest", "previous_sha", "new_sha", "staging", "files"],
    "tx_log": "kb/data/.transactions.jsonl",
    "tx_log_statuses": {"committed": ["COMMITTED", "COMMITTED_RECOVERED"], "rolled_back": ["ROLLED_BACK_INCOMPLETE_STAGING"], "committed_prefix": "COMMITTED"},
    "lock": {
      "path": "kb/data/.lock",
      "acquire": "O_CREAT|O_EXCL; write JSON {pid, started}; timeout KB_LOCK_TIMEOUT (default 5s) -> LOCK_TIMEOUT",
      "stale": "owner pid not alive OR start-token mismatch (same host); reclaim by atomic rename to .lock.stale-<pid> then unlink then retry; NEVER force-delete a live or unidentified lock",
      "corrupt_lock": "FAIL_CLOSED (CORRUPT_LOCK; manual clear after confirming no writer)"
    },
    "durability_scope": {
      "process_crash": "GUARANTEED via atomic file ops + marker recovery",
      "power_loss": "NOT_GUARANTEED in P1: no fsync contract; after power loss check ledger_identity_sha + validate"
    },
    "same_txid_digest_binding": "TXID_REUSE_CONFLICT",
    "persistence_order": ["write staging files", "write commit marker", "os.replace per file in file_order", "append tx log", "unlink marker", "remove staging"],
    "recovery": {
      "runs": "under lock, before every read/write (load_ledger/apply_plan)",
      "verify": "per_file_target_sha256: skip target already == new manifest; replace only staged file verified == new manifest; then decide by content identity: identity==new_sha -> COMMITTED_RECOVERED (if not logged) or CLEANUP_AFTER_LOGGED_COMMIT; identity==previous_sha -> ROLLED_BACK_INCOMPLETE_STAGING; else fail-closed",
      "corrupt_marker": "FAIL_CLOSED",
      "unknown_state": "FAIL_CLOSED (LedgerError UNRECOVERABLE_MIXED_STATE; marker+staging kept; no read/write until resolved)",
      "abandoned_staging": "discard without marker"
    },
    "interruption_contract": "swap failure leaves marker+staging for recovery; caller gets INTERRUPTED_PENDING_RECOVERY; log-append crash is resolved by content identity on next recovery; next load decides by content identity",
    "idempotency": "same transaction_id + same plan_digest already COMMITTED* in tx_log -> return logged new_sha, no writes; different plan_digest -> TXID_REUSE_CONFLICT",
    "art_immutability": "EvidenceArtifact id re-registered with different sha256/path -> ART_IDENTITY_CONFLICT",
    "admission": {
      "applies_to": ["support_updates", "add_entities", "final_staged_graph"],
      "qualifying_evidence": {
        "MetricResult": {"field": "evidence_state", "equals": "AVAILABLE"},
        "EvidenceArtifact": {"field": "sha256", "regex": "^[0-9a-f]{64}$", "and": "OBTAINABLE: file at path (relative to kb_root) exists and contains exactly the recorded sha256 bytes"},
        "LiteratureSource": {"field": "verify_state", "equals": "VERIFIED"},
        "LeaderboardSnapshot": {"field": "score", "nonempty": true},
        "Submission": {"field": "prediction_artifact_ref", "resolvable": true}
      },
      "to_SUPPORTED": "staged graph must contain >=1 ontology-legal SUPPORTS edge to the claim whose source satisfies qualifying_evidence",
      "to_VERIFIED": "VERIFIED_LOCKED_P1 (verification mechanism not implemented)",
      "to_REFUTED": "staged graph must contain >=1 ontology-legal REFUTES edge to the claim whose source satisfies qualifying_evidence",
      "REFUTED_to_SUPPORTED": "update must carry reinstate_basis; REFUTES edges are append-only, never removed",
      "entity_creation": "claims created via add_entities with SUPPORTED/REFUTED/VERIFIED go through the same admission on the final staged graph"
    }
  },
  "artifact_integrity": {
    "validate_checks": ["ART_UNOBTAINABLE", "ART_SHA_MISMATCH", "ART_REVISION_MISSING", "ART_REVISION_MISMATCH"],
    "git_revision": "recoverable_from=git requires a 40-hex revision (immutable git object id); validate verifies sha256(git show revision:path) == recorded sha256; git unavailable -> WARN ART_GIT_UNCHECKED"
  },
  "query": {
    "views": {
      "active_claim_ids": "lifecycle==ACTIVE 的全部 Claim",
      "default_visible_claim_ids": "ACTIVE 且 support_state!=REFUTED",
      "actionable_claim_ids": "Phase 3+（治理规则+belief 接入后实现）"
    },
    "support_chain_statuses": ["CHAIN_COMPLETE", "CHAIN_INCOMPLETE", "UNSUPPORTED"],
    "chain_semantics": "受控遍历到 EvidenceArtifact=COMPLETE；只有非工件证据=INCOMPLETE；无 SUPPORTS 入边=UNSUPPORTED；环用 visited 截断并标注 CYCLE_CUT",
    "chain_complete_disclaimer": "CHAIN_COMPLETE 仅表示证据链结构完整（到达 EvidenceArtifact 且经 sha256 引用），不代表工件内容已获得独立核验"
  }
}
```

`kb/ontology/belief-weights.json`：

```json
{
  "profile": "ML_BELIEF_V0_UNCALIBRATED",
  "status": "UNCALIBRATED",
  "frozen_at": "2026-12-26",
  "type_weights": {"MetricResult": 1.0, "LeaderboardSnapshot": 0.75, "Submission": 0.75, "EvidenceArtifact": 0.5, "ExperimentRun": 0.5, "LiteratureSource": 0.5, "LearningResource": 0.25},
  "verified_source_discount": 0.5,
  "prior_pseudo_count": 1.0,
  "w_max": 4.0,
  "humility_floor_u": 0.2,
  "base_rate_a": 0.5,
  "independence_group_dedup": true,
  "note": "权重为工程判断而非本域标定值；标定五步完成前 belief 分数不得解释为校准概率。u>=0.2 是模型保留的最低不确定性质量，不是真实错误概率下界。"
}
```

`kb/ontology/f2r-protocol.json`：

```json
{
  "id": "F2-R",
  "version": "1.0.0",
  "frozen_at": "2026-12-26",
  "nature": "RETROSPECTIVE_DIAGNOSTIC",
  "purpose": "对存量实验时间线得到可信基线估计，不是因果证明",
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

- [ ] **Step 4: Run to green** — 3 passed
- [ ] **Step 5: Commit** — `feat(kb): freeze kernel contracts + belief weights + F2-R protocol`

---

### Task 4（T4a）: ledger.py 严格装载 + manifest 身份摘要

**Files:**
- Create: `scripts/kb/ledger.py`
- Create: `tests/kb_fixtures.py`（共享正向 fixture，真数据 store-sales ffill 链）
- Test: `tests/test_kb_ledger.py`

**Interfaces:**
- Produces:
  - `ledger.Ledger`：`entities: dict[id, dict]`、`relations: list[dict]`、`entity_file: dict[id, stem]`、`missing_files: list[stem]`；`add_entity(ent, stem)`（ID 正则+重复）、`add_relation(rel)`（三字段非空）、`entities_by_file() -> dict[stem, sorted list]`；
  - `ledger.LedgerError`；`ledger.FILES`；`ledger.ID_RE`；`ledger.dumps(obj)`（canonical JSON 行）；
  - `ledger.load_ledger(kb_root=None) -> Ledger`（**先 recover 再读**；严格解析）；
  - `ledger.recover(kb_root=None) -> list[str]`（返回动作记录）；
  - `ledger.ledger_identity_sha(kb_root=None) -> str`（manifest-v1）；
  - `ledger.serialize(ldg) -> dict[stem, str]`（7 文件最终字节内容）。

- [ ] **Step 1: Write fixtures + failing tests**

`tests/kb_fixtures.py`（共享正向 fixture——注意：**仅 T4a/T4b/T5/T6/T7 单元测试使用**；T10 真实种子独立构造，不复用本文件）：

```python
"""tests/kb_fixtures.py — 合法最小链（真数据：store-sales ffill 教训，2024-08-15）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))


def claim_ffill():
    return {"id": "CLM:store-sales:ffill-fix", "type": "Claim", "created_at": "2024-08-15",
            "statement": "v1→v3 ffill 修复使 Public LB 从 2.67192 改善至 1.90248（-0.77）",
            "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
            "limitations": "单一竞赛单一提交时刻的公开榜分数；未含 Private 复核",
            "lifecycle_status": "ACTIVE", "support_state": "SUPPORTED",
            "epistemic_status": "SELF_REVIEWED"}


def claim_zero_fill():
    return {"id": "CLM:store-sales:zero-fill", "type": "Claim", "created_at": "2024-08-15",
            "statement": "用 sales=0 填充 lag 特征可改善 LB",
            "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
            "limitations": "仅 v2 单次对照", "lifecycle_status": "RETRACTED",
            "support_state": "REFUTED", "epistemic_status": "SELF_REVIEWED"}


def scope_entity():
    return {"id": "SCP:store-sales:ffill-fix", "type": "Scope",
            "applicability": "Kaggle 时序竞赛的 lag 特征管线",
            "exclusions": "非时序表格任务；test 集无滞后真值的场景"}


def metric_def():
    return {"id": "MET:store-sales:rmsle", "type": "MetricDefinition", "name": "RMSLE",
            "direction": "minimize", "aggregation": "mean", "failure_policy": "error"}


def val_protocol():
    return {"id": "VAL:store-sales:public-lb", "type": "ValidationProtocol",
            "split_strategy": "official_public_lb", "folds": "1",
            "leakage_guard": "Kaggle LB 为唯一真值来源"}


def res(value, rid):
    return {"id": f"RES:store-sales:{rid}", "type": "MetricResult", "value": str(value),
            "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
            "direction": "minimize", "evidence_state": "AVAILABLE"}


def plan_entity():
    return {"id": "PLAN:store-sales:v3", "type": "ExperimentPlan",
            "ir_ref": "unrecorded-pre-v0.11", "content_hash": "unrecorded"}


def run_entity():
    return {"id": "RUN:store-sales:v3", "type": "ExperimentRun",
            "plan_ref": "PLAN:store-sales:v3", "run_kind": "RECONSTRUCTED"}


def seed_entities():
    return [claim_ffill(), claim_zero_fill(), scope_entity(), metric_def(),
            val_protocol(), res(2.67192, "v1"), res(2.83107, "v2"), res(1.90248, "v3"),
            plan_entity(), run_entity()]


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

`tests/test_kb_ledger.py`：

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
    assert ledger.ledger_identity_sha(tmp_path / "a") == ledger.ledger_identity_sha(tmp_path / "b")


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
        assert False
    except ledger.LedgerError:
        pass
    (d / "knowledge.jsonl").write_text('"just a string"\n', encoding="utf-8")
    try:
        ledger.load_ledger(tmp_path)
        assert False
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
               "collections", "path", "ledger", "kb_commit", "ontology", "validate", "query", "build"}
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


def test_corrupt_lock_fails_closed(tmp_path):
    d = scaffold(tmp_path)
    (d / ".lock").write_text("not-json", encoding="utf-8")
    try:
        ledger.lock(tmp_path)
        assert False, "expected CORRUPT_LOCK"
    except ledger.LedgerError as e:
        assert "CORRUPT_LOCK" in str(e)
    assert (d / ".lock").exists()
```

- [ ] **Step 2: Run to verify failure** — FAIL（`ModuleNotFoundError: ledger`）

- [ ] **Step 3: Implement ledger.py**

```python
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


class _Lock:
    def __init__(self, lf):
        self._lf = lf

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self._lf.unlink()
        except FileNotFoundError:
            pass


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


def _lock_is_stale(lf):
    try:
        info = json.loads(lf.read_bytes().decode("utf-8"))
        pid = int(info["pid"])
    except (ValueError, KeyError, TypeError):
        raise LedgerError("CORRUPT_LOCK")  # fail-closed: never steal an unidentified lock
    if not _pid_alive(pid):
        return True
    tok, cur = info.get("started") or "", _proc_start_token(pid)
    return bool(tok) and bool(cur) and tok != cur  # pid reused by another process


def lock(kb_root=None):
    """Exclusive ledger lock with safe stale reclaim (R3-01). Never force-deletes a
    live or unidentified lock. KB_LOCK_TIMEOUT (default 5s) -> LOCK_TIMEOUT."""
    d = _data(kb_root)
    d.mkdir(parents=True, exist_ok=True)
    lf = d / LOCK_NAME
    timeout = float(os.environ.get("KB_LOCK_TIMEOUT", "5"))
    deadline = time.time() + timeout
    while True:
        try:
            fd = os.open(str(lf), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            payload = {"pid": os.getpid(), "started": _proc_start_token(os.getpid())}
            os.write(fd, json.dumps(payload).encode("utf-8"))
            os.close(fd)
            return _Lock(lf)
        except FileExistsError:
            try:
                stale = _lock_is_stale(lf)
            except FileNotFoundError:
                continue  # released meanwhile
            if stale:
                stale_path = str(lf) + ".stale-" + str(os.getpid())
                try:
                    os.rename(str(lf), stale_path)
                except FileNotFoundError:
                    continue  # another reclaimer won
                try:
                    os.unlink(stale_path)
                except FileNotFoundError:
                    pass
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
```

- [ ] **Step 4: Run to green** — `python -m pytest tests/test_kb_ledger.py -v` → 12 passed
- [ ] **Step 5: Commit** — `feat(kb): strict ledger loader + manifest identity + recovery hook`

---

### Task 5（T4b）: validate.py 全图校验（含引用完整性/前缀/环）

**Files:**
- Create: `scripts/kb/validate.py`
- Test: `tests/test_kb_validate.py`

**Interfaces:**
- Consumes: ledger/ontology + fixtures。
- Produces: `validate.Finding(severity, code, message)`、`validate.fmt(f)`、`validate.validate_ledger(ldg, onto, vocab) -> list[Finding]`、`validate.has_hard(findings)`、`validate.main(argv=None) -> int`（HARD → 打印全部并返回 1；否则 `OK <n> entities <m> relations`）。
- **检查清单（HARD）**：MISSING_FILE、BAD_ID、DUP_ID、UNKNOWN_TYPE、WRONG_FILE、BAD_PREFIX（ID 前缀≠类型 prefix）、MISSING_FIELD、BAD_VOCAB、REF_EMPTY（ref 字段空）、REF_MISSING_TARGET、REF_BAD_TYPE、UNKNOWN_REL、REL_MISSING_ENDPOINT、REL_BAD_ENDPOINT、REL_SELF_LOOP、DUP_REL、REL_CYCLE（SUPERSEDES/EVOLVED_INTO 环）。

- [ ] **Step 1: Write failing tests**

```python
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
    (tmp_path / "lesson.md").write_text("hello\n", encoding="utf-8")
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
    doc.write_text("lesson v1\n", encoding="utf-8")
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
    doc.write_text("lesson v2\n", encoding="utf-8")  # working tree changes, git blob stays v1
    L.write_rows(d, {"assets": [dict(good, id="ART:t:drift",
                                     sha256=hashlib.sha256(b"lesson v2\n").hexdigest())]})
    c = codes(val.validate_ledger(ledger.load_ledger(tmp_path), ONTO, VOCAB, kb_root=tmp_path))
    assert "ART_REVISION_MISMATCH" in c
```

- [ ] **Step 2: Run to verify failure** — FAIL（`ModuleNotFoundError: validate`）

- [ ] **Step 3: Implement validate.py**

```python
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
            graph.setdefault(rel["from"], []).append(rel["to"])
    for start in sorted(graph):
        seen, stack = set(), [start]
        while stack:
            node = stack.pop()
            if node in seen:
                out.append(Finding(HARD, "REL_CYCLE", f"{CYCLE_RELS[0]} cycle at {node}"))
                return
            seen.add(node)
            stack.extend(graph.get(node, []))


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
        elif hashlib.sha256(apath.read_bytes()).hexdigest() != ent.get("sha256"):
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
                out.append(Finding(HARD, "ART_REVISION_MISMATCH", f"{eid} {rev}:{rel} not in git"))
            elif hashlib.sha256(blob.stdout).hexdigest() != ent.get("sha256"):
                out.append(Finding(HARD, "ART_REVISION_MISMATCH", f"{eid} git blob != recorded sha256"))


def validate_ledger(ldg, onto, vocab, kb_root=None):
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
```

- [ ] **Step 4: Run all kb tests to green**
- [ ] **Step 5: Commit** — `feat(kb): full-graph validator (refs, prefix, cycles, vocab)`

---

### Task 6（T5a）: kb_commit 内存事务语义（转移+准入+ART 不可变）

**Files:**
- Create: `scripts/kb/kb_commit.py`（本任务只实现 `_build_staged` 纯函数与 `CommitRefused`；持久化在 Task 7）
- Test: `tests/test_kb_commit_semantics.py`

**Interfaces:**
- Produces: `kb_commit.CommitRefused(reason, findings)`、`kb_commit._build_staged(ldg, plan, onto, vocab) -> Ledger`（内存暂存副本；拒绝时抛 CommitRefused）。plan 字段：`transaction_id`、`add_entities`、`add_relations`、`lifecycle_updates`、`support_updates`（每项 `{id, field, from, to}`，`to=SUPPORTED` 且 `from=REFUTED` 时须带 `reinstate_basis`）。

- [ ] **Step 1: Write failing tests**

```python
"""tests/test_kb_commit_semantics.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import kb_commit  # noqa: E402
import ontology as onto_mod  # noqa: E402
import kb_fixtures as fx  # noqa: E402
import test_kb_validate as V  # noqa: E402  # 复用 seeded()

ONTO = onto_mod.load_ontology(ROOT)
VOCAB = onto_mod.load_state_vocab(ROOT)


def test_supported_requires_support_edge(tmp_path):
    ldg = V.seeded(tmp_path)
    lone = dict(fx.claim_zero_fill(), id="CLM:t:lone", lifecycle_status="ACTIVE", support_state="UNSUPPORTED")
    plan = {"add_entities": [lone], "add_relations": [],
            "support_updates": [{"id": "CLM:t:lone", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False, "expected CommitRefused"
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_supported_ok_with_edge(tmp_path):
    ldg = V.seeded(tmp_path)
    lone = dict(fx.claim_zero_fill(), id="CLM:t:lone", lifecycle_status="ACTIVE", support_state="UNSUPPORTED")
    plan = {"add_entities": [lone],
            "add_relations": [{"from": "RES:store-sales:v1", "to": "CLM:t:lone", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:lone", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    staged = kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
    assert staged.entities["CLM:t:lone"]["support_state"] == "SUPPORTED"


def test_verified_locked(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [], "add_relations": [],
            "support_updates": [{"id": "CLM:store-sales:ffill-fix", "field": "support_state", "from": "SUPPORTED", "to": "VERIFIED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "VERIFIED_LOCKED_P1"


def test_refuted_to_supported_needs_reinstate_basis(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [], "add_relations": [],
            "support_updates": [{"id": "CLM:store-sales:zero-fill", "field": "support_state",
                                 "from": "REFUTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "REINSTATE_BASIS_REQUIRED"


def test_art_identity_conflict(tmp_path):
    ldg = V.seeded(tmp_path)
    art = {"id": "ART:store-sales:lesson", "type": "EvidenceArtifact",
           "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md", "sha256": "aa", "role": "LESSON_DOC"}
    ldg.add_entity(art, "assets")
    conflict = dict(art, sha256="bb")
    plan = {"add_entities": [conflict], "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ART_IDENTITY_CONFLICT"


def test_illegal_transition_refused(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [], "add_relations": [],
            "support_updates": [{"id": "CLM:store-sales:ffill-fix", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "VERIFIED"}]}  # current 实为 SUPPORTED
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ILLEGAL_TRANSITION"


def test_entity_without_edge_cannot_be_created_supported(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [dict(fx.claim_zero_fill(), id="CLM:t:direct",
                                 lifecycle_status="ACTIVE", support_state="SUPPORTED")],
            "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_entity_created_refuted_needs_edge(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [dict(fx.claim_zero_fill(), id="CLM:t:r",
                                 lifecycle_status="ACTIVE", support_state="REFUTED")],
            "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_entity_created_verified_locked(tmp_path):
    ldg = V.seeded(tmp_path)
    plan = {"add_entities": [dict(fx.claim_zero_fill(), id="CLM:t:v",
                                 lifecycle_status="ACTIVE", support_state="VERIFIED")],
            "add_relations": [], "support_updates": []}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "VERIFIED_LOCKED_P1"


def test_non_qualifying_evidence_source_refused(tmp_path):
    ldg = V.seeded(tmp_path)
    weak = dict(fx.res(1.0, "weak"), id="RES:t:weak", evidence_state="UNKNOWN")
    lone = dict(fx.claim_zero_fill(), id="CLM:t:lone2", lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED")
    plan = {"add_entities": [weak, lone],
            "add_relations": [{"from": "RES:t:weak", "to": "CLM:t:lone2", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:lone2", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_valid_format_but_unobtainable_artifact_refused(tmp_path):
    """R3-02 负对照：64 位合法 sha 但工件文件不存在 → 不是合格证据。"""
    ldg = V.seeded(tmp_path)
    ghost = {"id": "ART:t:ghost", "type": "EvidenceArtifact",
             "path": "does/not/exist.md", "sha256": "a" * 64, "role": "LESSON_DOC"}
    lone = dict(fx.claim_zero_fill(), id="CLM:t:ghost", lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED")
    plan = {"add_entities": [ghost, lone],
            "add_relations": [{"from": "ART:t:ghost", "to": "CLM:t:ghost", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:ghost", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    try:
        kb_commit._build_staged(ldg, plan, ONTO, VOCAB, kb_root=tmp_path)
        assert False
    except kb_commit.CommitRefused as e:
        assert e.reason == "ADMISSION_FAILED"


def test_obtainable_artifact_passes_admission(tmp_path):
    import hashlib
    ldg = V.seeded(tmp_path)
    doc = tmp_path / "lesson.md"
    doc.write_text("real lesson content\n", encoding="utf-8")
    art = {"id": "ART:t:real", "type": "EvidenceArtifact", "path": "lesson.md",
           "sha256": hashlib.sha256(doc.read_bytes()).hexdigest(), "role": "LESSON_DOC"}
    lone = dict(fx.claim_zero_fill(), id="CLM:t:real", lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED")
    plan = {"add_entities": [art, lone],
            "add_relations": [{"from": "ART:t:real", "to": "CLM:t:real", "type": "SUPPORTS"}],
            "support_updates": [{"id": "CLM:t:real", "field": "support_state",
                                 "from": "UNSUPPORTED", "to": "SUPPORTED"}]}
    staged = kb_commit._build_staged(ldg, plan, ONTO, VOCAB, kb_root=tmp_path)
    assert staged.entities["CLM:t:real"]["support_state"] == "SUPPORTED"
```

- [ ] **Step 2: Run to verify failure**

- [ ] **Step 3: Implement kb_commit.py（内存部分）**

```python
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
```

- [ ] **Step 4: Run to green** — 12 passed
- [ ] **Step 5: Commit** — `feat(kb): commit semantics (transitions, evidence admission, ART immutability)`

---

### Task 7（T5b）: 持久化 + 恢复 + 幂等（世代暂存 + 标记 + 事务日志）

**Files:**
- Modify: `scripts/kb/kb_commit.py`（追加 `apply_plan` / `main`）
- Test: `tests/test_kb_commit_persistence.py`

**Interfaces:**
- Produces: `kb_commit.apply_plan(plan, kb_root=None) -> dict`，返回 `{"committed": bool, "state": "COMMITTED"|"COMMITTED_IDEMPOTENT"|"REJECTED_PRE_COMMIT"|"INTERRUPTED_PENDING_RECOVERY", "reason": str|None, "previous_sha": str, "new_sha": str|None, "findings": [str]}`；CLI `--plan <file> --expected-sha <sha> [--kb-root]`。

- [ ] **Step 1: Write failing tests**

```python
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
                     "evaluations": [fx.res(1.90248, "v3")],
                     "experiments": [fx.plan_entity(), fx.run_entity()],
                     "relations": [r for r in fx.seed_relations() if r["to"] == "CLM:store-sales:ffill-fix"
                                   and r["type"] in ("SUPPORTS", "APPLIES_TO")]})
    return tmp_path


def bare_claim(cid="CLM:t:added"):
    """中性新增主张：UNSUPPORTED 创建（命中准入前不触发证据要求）。"""
    return dict(fx.claim_zero_fill(), id=cid, lifecycle_status="ACTIVE",
                support_state="UNSUPPORTED", statement="测试用新增主张")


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
    try:
        kb_commit.apply_plan(plan, root)
        assert False, "expected OSError"
    except OSError:
        pass
    monkeypatch.undo()
    ldg = ledger.load_ledger(root)  # 按内容 identity 判定 → COMMITTED_RECOVERED（补回执）
    assert "CLM:t:added" in ldg.entities
    log = (root / "kb" / "data" / ".transactions.jsonl").read_text(encoding="utf-8")
    assert "COMMITTED_RECOVERED" in log and "ROLLED_BACK" not in log
    r = kb_commit.apply_plan(plan, root)  # 同 txid 同内容重放幂等
    assert r["state"] == "COMMITTED_IDEMPOTENT"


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
```

- [ ] **Step 2: Run to verify failure**（`apply_plan` 不存在 → AttributeError）

- [ ] **Step 3: Implement persistence（追加到 kb_commit.py）**

```python
# —— 追加到 kb_commit.py（Task 6 代码之后）——
def plan_digest(plan):
    """同 transaction_id 必须绑定相同事务内容摘要（plan 去 expected_base_sha）。"""
    body = {k: v for k, v in plan.items() if k != "expected_base_sha"}
    return hashlib.sha256(ledger_mod.dumps(body).encode("utf-8")).hexdigest()


def apply_plan(plan, kb_root=None):
    txid = plan.get("transaction_id")
    if not txid:
        return _result(None, None, "REJECTED_PRE_COMMIT", "TXID_REQUIRED")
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
```

（`lock` / `_recover_locked` / `_load_unlocked` / `_tx_entry` / `os_replace` / `_log_tx` 均来自 T4a 的 ledger.py；apply_plan 在持锁内完成恢复→读取→校验→写入，期间无中间态可被其他读者观察。）

- [ ] **Step 4: Run to green** — 9 passed；再跑全部 kb 测试
- [ ] **Step 5: Commit** — `feat(kb): transactional commit with staging marker recovery + idempotent replay`

---

### Task 8（T6）: query.py（三视图 + 三态证据链 + 环截断）

**Files:**
- Create: `scripts/kb/query.py`
- Test: `tests/test_kb_query.py`

**Interfaces:**
- Produces: `query.active_claim_ids(ldg)`（lifecycle==ACTIVE）、`query.default_visible_claim_ids(ldg)`（ACTIVE 且 support_state≠REFUTED）、`query.support_chain(ldg, claim_id) -> list[str]`（首行 `CHAIN_STATUS: CHAIN_COMPLETE|CHAIN_INCOMPLETE|UNSUPPORTED`；CHAIN_COMPLETE 时末尾附 `CHAIN_NOTE:` 声明"结构完整≠内容已核验"；受控遍历；环标注 CYCLE_CUT）、`query.claim_block(ldg, id, history=False)`、`query.main(argv)`（`support <id>` / `claim <id> [--history]` / `claims [--all|--unsupported]`；`--unsupported` = support_state==UNSUPPORTED 或链状态非 COMPLETE 的 visible claims）。
- 遍历规则表 `REV_FOLLOW`（受控、只走端点矩阵里存在的边，测试钉死）：Claim←SUPPORTS/REFUTES；MetricResult←PRODUCES；ExperimentRun←PRODUCES、→DEPENDS_ON；LeaderboardSnapshot←PRODUCES；Submission→（叶子）；EvidenceArtifact/LiteratureSource/LearningResource=叶子。

- [ ] **Step 1: Write failing tests**

```python
"""tests/test_kb_query.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import ledger  # noqa: E402
import ontology as onto_mod  # noqa: E402
import query  # noqa: E402
import kb_fixtures as fx  # noqa: E402

ONTO = onto_mod.load_ontology(ROOT)


def seeded(tmp_path):
    import test_kb_ledger as L
    d = L.scaffold(tmp_path)
    L.write_rows(d, {"knowledge": [fx.claim_ffill(), fx.claim_zero_fill()],
                     "domain": [fx.scope_entity(), fx.metric_def(), fx.val_protocol()],
                     "evaluations": [fx.res(2.67192, "v1"), fx.res(2.83107, "v2"), fx.res(1.90248, "v3")],
                     "experiments": [fx.plan_entity(), fx.run_entity()],
                     "relations": fx.seed_relations()})
    return ledger.load_ledger(tmp_path)


def test_three_views(tmp_path):
    ldg = seeded(tmp_path)
    assert query.active_claim_ids(ldg) == ["CLM:store-sales:ffill-fix", "CLM:store-sales:zero-fill"]
    assert query.default_visible_claim_ids(ldg) == ["CLM:store-sales:ffill-fix"]


def test_chain_status_and_walk(tmp_path):
    ldg = seeded(tmp_path)
    lines = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert lines[0] == "CHAIN_STATUS: CHAIN_INCOMPLETE"  # 到 RUN/PLAN 为止，无 ART —— 诚实报告
    text = "\n".join(lines)
    assert "<-SUPPORTS-- RES:store-sales:v1" in text
    assert "value=1.90248" in text
    assert "<-PRODUCES-- RUN:store-sales:v3" in text
    assert "<-DEPENDS_ON-- PLAN:store-sales:v3" in text


def test_chain_complete_with_artifact(tmp_path):
    ldg = seeded(tmp_path)
    art = {"id": "ART:store-sales:lesson", "type": "EvidenceArtifact",
           "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md",
           "sha256": "f" * 64, "role": "LESSON_DOC"}
    ldg.add_entity(art, "assets")
    ldg.add_relation({"from": "ART:store-sales:lesson", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    lines = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert lines[0] == "CHAIN_STATUS: CHAIN_COMPLETE"
    assert any("sha256=" + "f" * 64 in l for l in lines)


def test_chain_complete_carries_disclaimer(tmp_path):
    ldg = seeded(tmp_path)
    art = {"id": "ART:store-sales:lesson", "type": "EvidenceArtifact",
           "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md",
           "sha256": "f" * 64, "role": "LESSON_DOC"}
    ldg.add_entity(art, "assets")
    ldg.add_relation({"from": "ART:store-sales:lesson", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"})
    lines = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert lines[0] == "CHAIN_STATUS: CHAIN_COMPLETE"
    assert any(l.startswith("CHAIN_NOTE:") and "不代表" in l for l in lines)


def test_unsupported_claim_status(tmp_path):
    ldg = seeded(tmp_path)
    bare = dict(fx.claim_zero_fill(), id="CLM:t:bare", lifecycle_status="ACTIVE", support_state="UNSUPPORTED")
    ldg.add_entity(bare, "knowledge")
    assert query.support_chain(ldg, "CLM:t:bare")[0] == "CHAIN_STATUS: UNSUPPORTED"


def test_cycle_terminated(tmp_path):
    ldg = seeded(tmp_path)
    a = {"id": "CLM:c:a", "type": "Claim", "statement": "a", "claim_type": "MECHANISM_CLAIM",
         "scope_ref": "SCP:store-sales:ffill-fix", "limitations": "t",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED"}
    b = dict(a, id="CLM:c:b", statement="b")
    ldg.add_entity(a, "knowledge"); ldg.add_entity(b, "knowledge")
    ldg.add_relation({"from": "CLM:c:b", "to": "CLM:c:a", "type": "SUPPORTS"})
    ldg.add_relation({"from": "CLM:c:b", "to": "CLM:c:a", "type": "SUPERSEDES"})
    lines = query.support_chain(ldg, "CLM:c:a")
    assert lines[0] == "CHAIN_STATUS: CHAIN_INCOMPLETE"  # 不崩、有界


def test_history_vs_default(tmp_path):
    ldg = seeded(tmp_path)
    assert "REFUTES" not in "\n".join(query.claim_block(ldg, "CLM:store-sales:zero-fill"))
    hist = "\n".join(query.claim_block(ldg, "CLM:store-sales:zero-fill", history=True))
    assert "RETRACTED" in hist and "<-REFUTES-- RES:store-sales:v2" in hist


def test_rev_follow_pairs_are_ontology_legal():
    pairs = {(src, rel) for src, rels in query.REV_FOLLOW.items() for rel, _ in rels}
    matrix = onto_mod.endpoint_matrix(ONTO)
    for src, rel in pairs:
        assert rel in matrix, (src, rel)  # 关系存在；方向细则由 chain 测试覆盖
```

- [ ] **Step 2: Run to verify failure**

- [ ] **Step 3: Implement query.py**

```python
"""Query: evidence chains with honest status, claim views. Byte-deterministic."""
import sys

import ledger as ledger_mod

_SUMMARY = ("statement", "value", "sha256", "path", "protocol_ref", "plan_ref",
            "run_kind", "evidence_state", "verify_state", "governance_status",
            "identifier", "verify", "role")
# 受控遍历表：(节点类型) -> [(关系, 方向 in|out)]；只允许端点矩阵里存在的关系
REV_FOLLOW = {
    "Claim": [("SUPPORTS", "in"), ("REFUTES", "in")],
    "MetricResult": [("PRODUCES", "in")],
    "ExperimentRun": [("PRODUCES", "in"), ("DEPENDS_ON", "out")],
    "LeaderboardSnapshot": [("PRODUCES", "in")],
    "Submission": [],
}
LEAF_TYPES = {"EvidenceArtifact", "LiteratureSource", "LearningResource"}
MAX_DEPTH = 6


def _kv(ent):
    inner = " ".join(f"{k}={ent[k]}" for k in sorted(_SUMMARY) if k in ent)
    return f" [{inner}]" if inner else ""


def active_claim_ids(ldg):
    return sorted(eid for eid, e in ldg.entities.items()
                  if e.get("type") == "Claim" and e.get("lifecycle_status") == "ACTIVE")


def default_visible_claim_ids(ldg):
    return sorted(eid for eid in active_claim_ids(ldg)
                  if ldg.entities[eid].get("support_state") != "REFUTED")


def support_chain(ldg, claim_id):
    ent = ldg.entities.get(claim_id)
    if ent is None:
        return [f"NOT_FOUND {claim_id}"]
    lines = [f"CHAIN_SOURCE {claim_id}{_kv(ent)}"]
    status = "UNSUPPORTED"
    seen = {claim_id}
    stack = [(claim_id, 0)]
    while stack:
        node_id, depth = stack.pop()
        if depth >= MAX_DEPTH:
            lines.append(f"  (DEPTH_CUT {node_id})")
            continue
        node = ldg.entities.get(node_id)
        if node is None:
            continue
        if node["type"] in LEAF_TYPES:
            status = "CHAIN_COMPLETE" if node["type"] == "EvidenceArtifact" else (
                status if status == "CHAIN_COMPLETE" else "CHAIN_INCOMPLETE")
            lines.append(f"  ARTIFACT {node_id}{_kv(node)}")
            continue
        rels = REV_FOLLOW.get(node["type"], [])
        for rel, direction in sorted(rels):
            if direction == "in":
                edges = [r for r in ldg.relations if r["to"] == node_id and r["type"] == rel]
                others = [r["from"] for r in edges]
            else:
                edges = [r for r in ldg.relations if r["from"] == node_id and r["type"] == rel]
                others = [r["to"] for r in edges]
            for other in sorted(set(others)):
                arrow = f"  <-{rel}-- " if direction == "in" else f"  --{rel}-> "
                target = ldg.entities.get(other)
                if other in seen:
                    lines.append(f"{arrow}{other} (CYCLE_CUT)")
                    continue
                seen.add(other)
                if target is None:
                    lines.append(f"{arrow}{other} (MISSING)")
                    continue
                if target["type"] in LEAF_TYPES:
                    status = "CHAIN_COMPLETE" if target["type"] == "EvidenceArtifact" else (
                        status if status == "CHAIN_COMPLETE" else "CHAIN_INCOMPLETE")
                lines.append(f"{arrow}{other}{_kv(target)}")
                stack.append((other, depth + 1))
    # SUPPORTS 入边存在但从未到工件 → INCOMPLETE；完全没有 → UNSUPPORTED
    if not any(l.startswith("  <-SUPPORTS--") for l in lines):
        status = "UNSUPPORTED"
    out = [f"CHAIN_STATUS: {status}"] + lines
    if status == "CHAIN_COMPLETE":  # PLAN-R2 B03-R2：结构完整≠内容已核验
        out.append("CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验")
    return out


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
        for rel in sorted((r for r in ldg.relations
                           if r["to"] == claim_id and r["type"] == "REFUTES"), key=lambda r: r["from"]):
            lines.append(f"  <-REFUTES-- {rel['from']}")
    return lines


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["support", "claim", "claims"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--unsupported", action="store_true")
    ap.add_argument("--kb-root", default=None)
    args = ap.parse_args(argv)
    ldg = ledger_mod.load_ledger(args.kb_root)
    if args.cmd == "support" and args.target:
        lines = support_chain(ldg, args.target)
    elif args.cmd == "claim" and args.target:
        lines = claim_block(ldg, args.target, history=args.history)
    elif args.cmd == "claims":
        if args.unsupported:
            ids = [i for i in default_visible_claim_ids(ldg)
                   if support_chain(ldg, i)[0] != "CHAIN_STATUS: CHAIN_COMPLETE"]
        else:
            ids = active_claim_ids(ldg) if args.all else default_visible_claim_ids(ldg)
        lines = ids
    else:
        ap.error("target required")
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run to green**（`test_chain_status_and_walk` 断言 INCOMPLETE：种子链顶到 PLAN，无 ART——这正是 GPT R06 的诚实要求；ART 完整链在 `test_chain_complete_with_artifact`。）
- [ ] **Step 5: Commit** — `feat(kb): evidence-chain query with honest CHAIN_STATUS + three views`

---

### Task 9（T7）: build.py 生成视图（截断披露 + contract bundle）

**Files:**
- Create: `scripts/kb/build.py`
- Test: `tests/test_kb_build.py`

**Interfaces:**
- Produces: `build.render_graph_md(ldg, onto) -> str`（计数表 + **截断披露** `Showing first 3 of N default-visible claims` + contract_bundle_sha256 段）、`build.render_growth_md(ldg)`、`build.main(argv)`（`--write` 写 kb/generated/）。

- [ ] **Step 1: Write failing tests**

```python
"""tests/test_kb_build.py"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
sys.path.insert(0, str(ROOT / "tests"))

import build  # noqa: E402
import ontology as onto_mod  # noqa: E402
import test_kb_query as Q  # noqa: E402

ONTO = onto_mod.load_ontology(ROOT)


def test_render_stable_and_counts_exact(tmp_path):
    ldg = Q.seeded(tmp_path)
    a, b = build.render_graph_md(ldg, ONTO), build.render_graph_md(ldg, ONTO)
    assert a == b
    assert "| Claim | 2 |" in a and "| MetricResult | 3 |" in a
    assert "| SUPPORTS | 2 |" in a


def test_truncation_disclosed(tmp_path):
    ldg = Q.seeded(tmp_path)
    for i in range(5):
        c = dict(Q.fx.claim_ffill(), id=f"CLM:t:many{i}", statement=f"c{i}")
        ldg.add_entity(c, "knowledge")
        ldg.add_relation({"from": "RES:store-sales:v1", "to": f"CLM:t:many{i}", "type": "SUPPORTS"})
    md = build.render_graph_md(ldg, ONTO)
    assert "Showing first 3 of 6 default-visible claims" in md


def test_empty_ledger_safe(tmp_path):
    import test_kb_ledger as L
    L.scaffold(tmp_path)
    import ledger
    md = build.render_graph_md(ledger.load_ledger(tmp_path), ONTO)
    assert "| Claim | 0 |" in md and md == build.render_graph_md(ledger.load_ledger(tmp_path), ONTO)


def test_contract_bundle_recorded(tmp_path):
    ldg = Q.seeded(tmp_path)
    md = build.render_graph_md(ldg, ONTO)
    expected = hashlib.sha256("".join(
        (ROOT / "kb" / "ontology" / f).read_bytes() for f in
        ("ontology.json", "state-vocab.json", "kernel-contracts.json",
         "belief-weights.json", "f2r-protocol.json")).encode()).hexdigest()
    assert expected in md
```

（测试引用 `Q.fx`——在 `tests/test_kb_query.py` 顶部补 `import kb_fixtures as fx` 并赋 `fx = kb_fixtures`；或直接 `import kb_fixtures` 于本文件。取后者：`import kb_fixtures as fx`，并把 `Q.fx.claim_ffill()` 改为 `fx.claim_ffill()`。）

- [ ] **Step 2: Run to verify failure**

- [ ] **Step 3: Implement build.py**

```python
"""Generated views: GRAPH.md (counts, truncated chains, contract bundle), GROWTH.md."""
import hashlib
import sys
from collections import Counter
from pathlib import Path

import ledger as ledger_mod
import ontology as onto_mod
import path
import query

CONTRACT_FILES = ("ontology.json", "state-vocab.json", "kernel-contracts.json",
                  "belief-weights.json", "f2r-protocol.json")
SAMPLE_N = 3


def _contract_bundle_sha(kb_root=None):
    base = (path.ontology_dir() if kb_root is None else Path(kb_root) / "kb" / "ontology")
    blob = b"".join((base / f).read_bytes() for f in CONTRACT_FILES)
    return hashlib.sha256(blob).hexdigest()


def render_graph_md(ldg, onto):
    lines = ["# KB Graph", ""]
    tc = Counter(e["type"] for e in ldg.entities.values())
    lines += ["## Entities", "", "| type | count |", "|---|---|"]
    for t in sorted(onto["types"]):
        lines.append(f"| {t} | {tc.get(t, 0)} |")
    rc = Counter(r["type"] for r in ldg.relations)
    lines += ["", "## Relations", "", "| type | count |", "|---|---|"]
    for r in sorted(onto["relations"]):
        lines.append(f"| {r} | {rc.get(r, 0)} |")
    visible = query.default_visible_claim_ids(ldg)
    lines += ["", f"## Sample evidence chains", "",
              f"Showing first {SAMPLE_N} of {len(visible)} default-visible claims", ""]
    for cid in visible[:SAMPLE_N]:
        lines += ["```text"] + query.support_chain(ldg, cid) + ["```", ""]
    lines += ["## Contracts", "", f"contract_bundle_sha256: {_contract_bundle_sha()}",
              "", f"ledger_identity_sha256: {ledger_mod.ledger_identity_sha()}", ""]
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
        gen = path.generated_dir() if args.kb_root is None else Path(args.kb_root) / "kb" / "generated"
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

- [ ] **Step 4: Run to green** — 4 passed
- [ ] **Step 5: Commit** — `feat(kb): generated views with truncation disclosure + contract bundle`

---

### Task 10（T8）: 真实种子入库（独立构造）+ README + 端到端验收

**Files:**
- Create: `scripts/kb/seed_store_sales.py`（独立验收脚本，**不 import kb_fixtures**——GPT I06 第三类输入）
- Create: `kb/seed/seed-plan.json`（由脚本生成）
- Create: `kb/README.md`
- Test: `tests/test_kb_seed_real.py`

**Interfaces:**
- Consumes: Task 4–9 全部。
- Produces: 真实证据链账本（ART 挂真实 lesson 文档 sha256；CLM SUPPORTED 有 ART SUPPORTS 边，满足证据准入）；端到端 CHAIN_COMPLETE。

- [ ] **Step 1: Write the independent seed script**

```python
"""scripts/kb/seed_store_sales.py — 真实数据种子（独立构造，不复用测试夹具）。

证据身份：ART 的 sha256 在生成时对 lesson 文档实算；claim 的 SUPPORTED 由
ART→CLM 的 SUPPORTS 边满足准入（kernel-contracts.transaction.admission）。
主张边界（PLAN-R2 B03-R2）：ART 的 authority_scope 显式声明该文档只能支撑
"lesson 记录的 LB 回执数字"，不支撑机制因果或未来任务适用性。版本身份（R3-02）：
recoverable_from=git + revision=lesson 文档最后修改 commit 的 40 位对象 id（不可变）；
validate 校验 sha256(git show revision:path) == 记录 sha256。seed 运行前提：该文档
工作树与 revision 内容一致（git status 对该路径干净）。
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger  # noqa: E402

LESSON = ROOT / "docs" / "ml-agent-memory" / "lessons" / "store-sales-ffill-fix.md"
LESSON_REL = "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md"


def _git_revision(rel):
    out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", rel],
                         capture_output=True, text=True)
    rev = out.stdout.strip()
    if out.returncode != 0 or len(rev) != 40:
        raise SystemExit("cannot resolve git revision for %s: %s" % (rel, out.stderr.strip()))
    return rev


def build_plan():
    lesson_sha = hashlib.sha256(LESSON.read_bytes()).hexdigest()
    entities = [
        {"id": "SCP:store-sales:ffill-fix", "type": "Scope",
         "applicability": "Kaggle 时序竞赛的 lag 特征管线",
         "exclusions": "非时序表格任务；test 集无滞后真值的场景"},
        {"id": "MET:store-sales:rmsle", "type": "MetricDefinition", "name": "RMSLE",
         "direction": "minimize", "aggregation": "mean", "failure_policy": "error"},
        {"id": "VAL:store-sales:public-lb", "type": "ValidationProtocol",
         "split_strategy": "official_public_lb", "folds": "1",
         "leakage_guard": "Kaggle LB 为唯一真值来源"},
        {"id": "ART:store-sales:lesson-doc", "type": "EvidenceArtifact",
         "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md",
         "sha256": lesson_sha, "role": "LESSON_DOC",
         "recoverable_from": "git", "revision": _git_revision(LESSON_REL),
         "authority_scope": "记录 2024-08-15 当天 LB 提交回执数字（v1 2.67192 / v2 2.83107 / v3 1.90248）；不支撑机制因果或未来任务适用性"},
        {"id": "PLAN:store-sales:v3", "type": "ExperimentPlan",
         "ir_ref": "unrecorded-pre-v0.11", "content_hash": "unrecorded"},
        {"id": "RUN:store-sales:v3", "type": "ExperimentRun",
         "plan_ref": "PLAN:store-sales:v3", "run_kind": "RECONSTRUCTED"},
        {"id": "RES:store-sales:v1", "type": "MetricResult", "value": "2.67192",
         "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
         "direction": "minimize", "evidence_state": "AVAILABLE"},
        {"id": "RES:store-sales:v2", "type": "MetricResult", "value": "2.83107",
         "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
         "direction": "minimize", "evidence_state": "AVAILABLE"},
        {"id": "RES:store-sales:v3", "type": "MetricResult", "value": "1.90248",
         "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
         "direction": "minimize", "evidence_state": "AVAILABLE"},
        {"id": "CLM:store-sales:ffill-fix", "type": "Claim", "created_at": "2024-08-15",
         "statement": "v1→v3 ffill 修复使 Public LB 从 2.67192 改善至 1.90248（-0.77）",
         "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
         "limitations": "单一竞赛单一提交时刻的公开榜分数；证据为 lesson 文档记录的 LB 回执，未含 Private 复核",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED"},
        {"id": "CLM:store-sales:zero-fill", "type": "Claim", "created_at": "2024-08-15",
         "statement": "用 sales=0 填充 lag 特征可改善 LB",
         "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
         "limitations": "仅 v2 单次对照", "lifecycle_status": "RETRACTED",
         "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED"},
    ]
    relations = [
        {"from": "RES:store-sales:v3", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v1", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "ART:store-sales:lesson-doc", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v2", "to": "CLM:store-sales:zero-fill", "type": "REFUTES"},
        {"from": "RUN:store-sales:v3", "to": "RES:store-sales:v3", "type": "PRODUCES"},
        {"from": "RUN:store-sales:v3", "to": "PLAN:store-sales:v3", "type": "DEPENDS_ON"},
        {"from": "CLM:store-sales:ffill-fix", "to": "SCP:store-sales:ffill-fix", "type": "APPLIES_TO"},
    ]
    plan = {"transaction_id": "tx-seed-2026-12-26",
            "add_entities": entities, "add_relations": relations,
            # 真实链有 3 条 SUPPORTS 边 → UNSUPPORTED→SUPPORTED 准入通过；
            # zero-fill 有 RES:v2 的合格 REFUTES 边 → UNSUPPORTED→REFUTED 准入通过
            "support_updates": [
                {"id": "CLM:store-sales:ffill-fix", "field": "support_state",
                 "from": "UNSUPPORTED", "to": "SUPPORTED"},
                {"id": "CLM:store-sales:zero-fill", "field": "support_state",
                 "from": "UNSUPPORTED", "to": "REFUTED"}]}
    return plan


def main():
    out = ROOT / "kb" / "seed" / "seed-plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    plan["expected_base_sha"] = ledger.ledger_identity_sha()
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(plan, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
    result = kb_commit.apply_plan(plan)
    print(ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Write acceptance test（冻结样本）**

```python
"""tests/test_kb_seed_real.py — 真实冻结样本验收（独立于单元夹具）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import ledger  # noqa: E402
import query  # noqa: E402
import validate as val  # noqa: E402
import ontology as onto_mod  # noqa: E402


def test_real_seed_chain_complete_and_clean():
    """前提：T10 已运行 seed_store_sales.py 入库。断言真实账本（KB_ROOT 缺省=仓库）。"""
    ldg = ledger.load_ledger()
    onto = onto_mod.load_ontology()
    vocab = onto_mod.load_state_vocab()
    assert val.validate_ledger(ldg, onto, vocab) == [] or not val.has_hard(
        val.validate_ledger(ldg, onto, vocab))
    assert "ART:store-sales:lesson-doc" in ldg.entities
    plan = json.loads((ROOT / "kb" / "seed" / "seed-plan.json").read_text(encoding="utf-8"))
    art = next(e for e in plan["add_entities"] if e["id"] == "ART:store-sales:lesson-doc")
    assert ldg.entities["ART:store-sales:lesson-doc"]["sha256"] == art["sha256"]
    assert ldg.entities["ART:store-sales:lesson-doc"]["recoverable_from"] == "git"
    assert "不支撑" in ldg.entities["ART:store-sales:lesson-doc"]["authority_scope"]
    rev = ldg.entities["ART:store-sales:lesson-doc"]["revision"]
    assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)
    chain = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert chain[0] == "CHAIN_STATUS: CHAIN_COMPLETE"
    assert query.default_visible_claim_ids(ldg) == ["CLM:store-sales:ffill-fix"]
```

- [ ] **Step 3: 执行入库 + 端到端**

> 前置：lesson 文档工作树干净（`git status --porcelain docs/ml-agent-memory/lessons/store-sales-ffill-fix.md` 为空）；否则 git revision blob 与工作树哈希不一致会被 validate HARD 拒绝（ART 不可变性的设计行为）。

```bash
python scripts/kb/seed_store_sales.py     # 期望 {"committed": true, "state": "COMMITTED", ...}
python scripts/kb/validate.py             # OK 11 entities 7 relations
python scripts/kb/query.py support CLM:store-sales:ffill-fix   # CHAIN_STATUS: CHAIN_COMPLETE
python scripts/kb/query.py claim CLM:store-sales:zero-fill --history
python scripts/kb/build.py --write
python -m pytest tests/ -q                # 全仓绿（含既有套件）
```

- [ ] **Step 4: 写 kb/README.md**（内容同 v1 计划：查询命令、纪律、not_established 指针、spec/plan 链接；补一行事务说明：写入只走 kb_commit，中断后 load 自动恢复。）

- [ ] **Step 5: Commit** — `feat(kb): real store-sales seed with ART evidence identity (CHAIN_COMPLETE)`

---

## Phase 1 Release Gate（执行完 T10 后逐项勾，GPT PLAN-R1 I07）

- [x] P−1 五合同冻结且互引一致（ontology/state-vocab/kernel-contracts/belief-weights/f2r-protocol）— tests/test_kb_{state_vocab,ontology,contracts}.py
- [x] validate 对真实账本 HARD = 0 — `python scripts/kb/validate.py` → OK 11 entities 7 relations
- [x] 事务故障注入测试全过（中断恢复/丢弃/幂等）— tests/test_kb_commit_persistence.py 9 passed
- [x] ART 不可变约束生效（ART_IDENTITY_CONFLICT 测试过）— tests/test_kb_commit_semantics.py
- [x] 结构性引用全闭合（REF_* 测试过）— tests/test_kb_validate.py
- [x] 状态转换与证据准入一致（admission 测试过）— tests/test_kb_commit_semantics.py 12 passed
- [x] 历史状态变更可追溯（--history 测试过）— tests/test_kb_query.py
- [x] 端到端证据链到达 ART（CHAIN_COMPLETE）— `python scripts/kb/query.py support CLM:store-sales:ffill-fix` + CHAIN_NOTE
- [x] 独立构造同序账本 identity SHA 一致（order-independence 测试过）— test_kb_ledger.py（serialize 规范化身份）
- [x] 真实种子来源独立可复核（seed 脚本独立于夹具）— scripts/kb/seed_store_sales.py
- [x] **R3-01**：失效锁安全回收（死进程锁回收/活锁不抢占/损坏锁 fail-closed）+ 独立子进程崩溃恢复（锁遗留、swap 中途 os._exit）测试通过 — test_kb_ledger.py（3 测）+ test_kb_commit_persistence.py::test_subprocess_crash_mid_swap_recovers
- [x] **R3-02**：ART 可取得性（合法格式但文件缺失的负对照被拒）+ git revision 不可变对象与 sha256 一致性校验测试通过 — test_kb_commit_semantics.py（2 测）+ test_kb_validate.py（2 测）+ test_kb_seed_real.py
- [x] 现有 ExperimentIR / DecisionTrace / governance 测试无回归（`python -m pytest tests/ -q` 全绿）— 289 passed, 7 skipped（与基线同）

## 后续计划（不变，逐期另文）

Plan 2（P2 治理：13 规则映射+变异体+引文闸含 refresh_refs --check/--register-version）· Plan 3（P3 审计 D1–D6+语义层）· Plan 4（P4 belief+known_unknowns/actionable 视图）· Plan 5（P5 迁移 L0/L1/L2）· Plan 6（P6 AGENTS.md/MCP/F2-R）· Plan 7（P7 F2-P）。

## Self-Review 记录（v3.1）

1. **Spec 覆盖**：P−1 五合同→T1/T2/T3；P0（校验器先行、kb_commit 事务+恢复+引用完整性+准入+ART 不可变）→T4a/T4b/T5a/T5b；P1（query/build 确定性+截断披露+contract bundle）→T8/T9；真实种子→T10。GPT PLAN-R1 B01→T7（staging/marker/recovery/idempotency/中断测试）；B02→ontology.ref_fields+T5b REF_* 检查；B03→kernel-contracts.admission+T6 测试；B04→T10 独立脚本+ART 实哈希+SUPPORTED 准入路径。I01 拆检查点→任务重排为 10 个；I02→kernel-contracts.json+manifest-v1+contract_bundle；I03 负例电池→分散进 T4a/T4b/T6/T7/T8 测试（严格解析/重复键/NaN/前缀/环/顺序无关/ART 冲突/准入/中断/重放/环截断/空账本/截断披露）；I04→三视图+CHAIN_STATUS；I05→字段引用提前到 P0，known_unknowns→P4（claims --unsupported 作为 P1 替代已含）；I06→三类输入；I07→Release Gate。
2. **占位符**：无 TBD；所有代码步全文给出。
3. **一致性**：`ledger_identity_sha`/`identity_from_bytes`/`serialize`/`recover`/`os_replace`/`_log_tx` 命名在 T4a/T5a/T5b/T7/T9 一致；`CommitRefused.reason` 词汇与 kernel-contracts.transaction 一致；`apply_plan` 返回 `state` 词表 = 契约 states。
4. **Review Focus**：各项落测（T4 严格解析三测+损坏标记 fail-closed+不可恢复混合态 fail-closed+stdlib 守护；T6 准入 7 测含新建实体与不合格证据源；T7 中断恢复/满替换后日志前崩溃补记/同 txid 不同内容拒绝/幂等重放/损坏标记；T8 三态+CHAIN_NOTE 声明+环截断）。
5. **v3 关闭（GPT PLAN-R2 + advisor）**：B01-R2→`_recover_locked` 内容 identity 判定+双 manifest（previous_sha/new manifest）逐文件 sha 校验+fail-closed+LOCK 串行化+同 txid plan_digest 绑定+持久化顺序；B03-R2→`_check_admission` 覆盖 add_entities 新建 Claim+`_qualifies` 谓词+CHAIN_NOTE+ART authority_scope/recoverable_from；advisor 回执窗口→`test_crash_after_full_swap_before_log_recovers_committed`；tx-log 状态词表、marker 字段、恢复规则全部冻进 kernel-contracts.transaction。
6. **v3.1 关闭（GPT PLAN-R3 AUTHORIZED）**：R3-01→lock 记录 {pid, started}、死进程/start-token 不匹配才可回收（原子 rename）、活锁与损坏锁 fail-closed、`KB_LOCK_TIMEOUT`、持久化保证范围（进程崩溃=保证/断电=不保证）冻进 kernel-contracts；独立子进程崩溃测试两处（T4a 锁遗留、T7 swap 中途 os._exit）。R3-02→`_art_obtainable` 进入 `_qualifies(EvidenceArtifact)`；validate HARD ART_UNOBTAINABLE/ART_SHA_MISMATCH/ART_REVISION_MISSING/ART_REVISION_MISMATCH + git blob sha 一致性；种子 ART 绑定 lesson 最后修改 commit `revision`；负对照测试（合法 sha 但文件缺失）两处。
