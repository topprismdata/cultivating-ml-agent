# 可审计知识账本升级设计（v0.11.0 → v1.0.0）

- **日期**：2026-12-26
- **状态**：设计已批准（八节逐节批准）；GPT 外审 R1 裁决 **approve-with-changes**（CMA-KB-DESIGN-R1），四项 BLOCKER 已在本修订版逐项关闭，待所有者复审
- **参考架构**：`topprismdata/duckbench-rir`（main @ a314785，2026-12-26）
- **GPT 评审证据**：`docs/superpowers/gpt-reviews/2026-12-26-kb-upgrade-design-question.md`（请求）· `…-design-reply.md`（回复全文）· `…-conversation-url.txt`（会话 https://chatgpt.com/c/6b2fb590-1c8c-83e8-9220-59f4870dbeec）
- **交付分支**：`upgrade/auditable-kb`
- **后续 SPEC 拆分预告**：实施时按仓库惯例拆 SPEC-008+（本体/校验器/规则包/审计/信念层/提交证据链）

---

## 1. 背景与动机

本仓库（cultivating-ml-agent）v0.11.0 已有扎实的**工件级**治理：ExperimentIR 六硬门（G1）、确定性复演（G2）、DecisionTrace 状态机+四眼（G3）、晋级门禁（G4）、跨域估计交换（G5）。但**知识本身**仍是无纪律的 markdown：

- 63 份 SKILL.md、16 条 lessons、9 份竞赛文档全部没有认知状态（无法回答"这条结论是否已被推翻"）；
- 没有从结论到证据的机器可走路径（Claim → 量测 → 实验 → 工件 sha256）；
- 外部知识（论文/论坛/他人建议）可以不经核验直接写进 SKILL.md；
- 成绩类主张与方法论有效性主张只在 README 里口头区分，无机器强制；
- 框架"是否真的有用"没有预注册的证伪协议。

duckbench-rir 在 2026-11 至 2026-12 的工程实践中验证了一整套机制（账本 515 实体/449 关系/0 校验错误、变异体全拦、审计协议两代迭代、信念层、OpenAlex 在线文献核验）。本设计将其移植并适配到 ML 竞赛域——**机制等价移植，参数与词表本域重标定**（GPT R1 核心修正）。

## 2. 决策记录

| # | 决策点 | 选定方案 | 来源 |
|---|---|---|---|
| D1 | 架构定位 | 账本核心化：markdown 降级为人类视图，账本以路径+sha256 引用 | 所有者 2026-12-26 |
| D2 | 存量迁移 | 分层回填（lessons/竞赛结论→Claim RECONSTRUCTED；skills 按 L0/L1/L2 三级登记） | 所有者 + GPT I04 修订 |
| D3 | 本体治理 | 仓库自治 ontology.json + mappings.yaml 声明式桥接 prism-core | 所有者 |
| D4 | 证伪协议 | F1–F5 全预注册；**F2 拆分 F2-R（回顾诊断，随升级执行）/ F2-P（前瞻验证，P7）** | 所有者 + GPT B03 修订 |
| D5 | GPT R1 四项 BLOCKER | 全部接受并关闭（见 §2.1），无豁免 | 本设计修订版 |

### 2.1 GPT R1 BLOCKER 关闭记录

| BLOCKER | 内容 | 关闭方式 | 落点 |
|---|---|---|---|
| B01 | 状态与规则合同未闭合（R-CLAIM-SEPARATION 引用了 epistemic_status 里不存在的 SUPPORTED/VERIFIED；claim_type 二值不够；evidence_state 未给枚举转换；lit_audit 六判定→三态映射缺失） | 拆出独立 `support_state` 词表并给全量状态转换表；claim_type 扩为五值；evidence_state 全枚举+判定条件；lit_audit 判定→核验状态映射表 | §5.3、§5.4、§5.5 |
| B02 | 历史证据不可变性无保证（refresh_refs 重算哈希会静默覆盖历史证据身份） | ART 内容身份不可变；内容变化=新 ART ID；完整性检查与新版登记命令分离；git blob 可恢复；统一写入入口 kb_commit 带事务边界 | §6.4、§6.5 |
| B03 | F2 回顾性评估冒充前瞻性证伪 | F2 拆 F2-R/F2-P；F2-R 只作基线估计，禁止据此宣称机制改善；编码标准事前冻结 | §9.1 |
| B04 | 成绩统计规则跨域照搬（median/p90/未完赛率对固定测试集任务无意义；CV 未过一刀切禁提交） | 报告义务由 MetricDefinition×ValidationProtocol×SubmissionPurpose 共同决定；提交目的区分 OFFICIAL/TECHNICAL_VERIFICATION（可审计、不入正式晋级） | §7.1 R-FULL-DISTRIBUTION、R-CV-BEFORE-LB |

## 3. 目标与非目标

**目标**：

1. 知识可反驳：每条 Claim 带 scope/limitations/状态/信念度，推翻而非删除；
2. 证据可走通：`query.py support <CLM>` 从结论走到被测工件（sha256）；
3. 入库有闸：外部建议原文先行；文献实抓核验；成绩禁止支撑方法论主张；论文变技能走转化链；
4. 规则非空转：每条规则 ≥1 个被变异测试证明"真会拦"的反例；
5. 审计可复用：K58 等价协议定期可跑，HARD=0 为绿线；
6. 诚实可核查：not_established 与证伪协议进 manifest，与规则同文件；
7. Agent 纪律：AGENTS.md 重写为"先查账本再行动"+ 四类内容区分 + 拒答条件。

**非目标**：

- 不改 `framework/` 运行时行为（ExperimentIR/DecisionTrace/runner 接口不动）；
- 不动 `ml-agent-code-template/`（后续独立 PR）；
- 不实现 prism-ontology 命名空间授予（桥接声明即可）；
- 不做多 agent 并发写账本仲裁（单写者 + git 为并发边界，升级触发器见 §12）;
- 不做 embedding 检索/LLM reranker（与账本正交）；
- 不新增 Fold/Hyperparameter/Feature 级细粒度实体（ExperimentIR 已承载，GPT I01 裁决）。

## 4. §1 范围与布局

新建三大件（仓库自治、零外部服务依赖；lit_audit 的 OpenAlex 在线腿是唯一网络依赖，可离线 replay）：

```
kb/
├── ontology/
│   ├── ontology.json             # 本体 v1.0.0（类型/关系/必填/端点矩阵）
│   ├── state-vocab.yaml          # 状态词表+转换表（B01 合同冻结载体，机器可读唯一来源）
│   └── belief-weights.json       # 信念权重权威配置（ML_BELIEF_V0_UNCALIBRATED）
├── data/                          # 账本（JSONL，按记录类型分文件）
│   ├── assets.jsonl domain.jsonl evaluations.jsonl experiments.jsonl
│   ├── knowledge.jsonl learning.jsonl relations.jsonl
├── external/                      # 外部建议/文献原文存档（未改一字）+ 核验记录
├── generated/                     # GRAPH.md/GROWTH.md/graph.sqlite/audit-report.json/audit-history.jsonl
└── README.md                      # 索引（计数由 D6 审计门守）
sop-package/
├── manifest.yaml                  # 机器规范唯一来源声明 + not_established
└── rules/R-*.yaml                 # 每规则一文件（拦截时机/检查器/适用范围/反例指针）
scripts/kb/
├── validate.py query.py build.py belief.py audit.py lit_audit.py
├── verify_citations.py refresh_refs.py kb_commit.py
└── test_gates.py test_audit_gates.py
```

现有 `framework/`、`docs/ml-agent-memory/`、`skills/examples/` 位置不动；账本以"路径+sha256"引用。重写只发生在根 `AGENTS.md`。

**运行时铁律**：`scripts/kb/` 运行时模块 stdlib-only（禁 mlflow/sklearn/pandas import，回归测试守护）；jsonschema 可选、缺失回退内置最小检查；Python ≥ 3.10；进现有 pytest+CI。

**规范单一来源**（GPT R07/R01）：状态词表、信念权重等一切机器判定依据存 `kb/ontology/` 机器可读文件，代码消费该文件；本 spec 与 AGENTS.md 只展示内容+哈希，**不得复制词表本体**——任何脚本不得各自解释规范。

## 5. §2 本体 v1

### 5.1 实体类型（22 类）

前缀即 ID 前缀；ID 规则 `<PREFIX>:<来源文档缩写>:<slug>`，全库唯一，无 uuid4/墙钟。required 草案如下，P0 冻结进 ontology.json 并锁测试。

| 类型 | 前缀 | 对齐 | required（草案） |
|---|---|---|---|
| Competition | COMP | competitions/*.md | platform, namespace, official_url |
| MLTask | TASK | ExperimentIR.task | task_family, objective, metric_ref |
| DatasetSnapshot | DATA | ExperimentIR.data | data_ref, fingerprint, freeze_at |
| FeatureSet | FEAT | ExperimentIR.features | construction_ref, columns_digest |
| ValidationProtocol | VAL | pipeline/splits.py | split_strategy, folds, leakage_guard |
| MetricDefinition | MET | utils/metrics.py | name, direction, aggregation, failure_policy |
| ExperimentPlan | PLAN | ExperimentIR 文档 | ir_ref, content_hash, hypotheses |
| ExperimentRun | RUN | ir/runner.py 实例 | plan_ref, run_kind, budget_min |
| EvidenceArtifact | ART | outputs/ 文件 | path, sha256, role |
| MetricResult | RES | log.metric 产物 | value, protocol_ref, pool_id, direction |
| **Submission** | SUB | **新增（GPT I01）** | competition_ref, run_ref, prediction_artifact_ref, submission_purpose(OFFICIAL/TECHNICAL_VERIFICATION), external_submission_id, submitted_at, receipt_ref |
| **LeaderboardSnapshot** | LB | **新增（GPT I01）** | competition_ref, captured_at, public_or_private, metric_ref, score, rank(可空), evidence_artifact_ref |
| ModelAsset | MOD | models/ | format, weight_ref |
| Claim | CLM | lessons/竞赛结论 | statement, claim_type, scope_ref, limitations |
| Scope | SCP | 新增 | applicability, exclusions |
| Hypothesis | HYP | Rule 2 | prediction, plan_ref |
| Decision | DEC | DecisionTrace | trace_ref, options_considered |
| Skill | SKL | skills/examples/ | skill_path, sha256, governance_status, knowledge_index_ref |
| LiteratureSource | LIT | knowledge/ 检索 | identifier, title, verify_state, independence_group |
| LearningResource | LRN | kb/external/ | source_kind, verbatim_path, origin |
| PolicyAsset | POL | governance/policies/ | policy_ref, sha256, locked_at |
| Authority | AUT | 四眼 A2 | identity, role |

Submission 使提交成为一等事件（预测工件、目的、回执分离）；LeaderboardSnapshot 是**随时间变化的外部评估状态的时点快照**，不是恒久事实——名次主张必须指向特定快照。

### 5.2 关系类型（10 类）

`SUPPORTS`（证据→Claim）、`REFUTES`、`SUPERSEDES`、`PRODUCES`、`DEPENDS_ON`、`YIELDS_KNOWLEDGE`、`DERIVED_FROM`、`APPLIES_TO`、`MEASURED_UNDER`、`EVOLVED_INTO`。Submission 相关：Submission `PRODUCED_FROM` Run？不新增关系——Submission 经 prediction_artifact_ref（ART）与 run_ref 挂回；LB 经 evidence_artifact_ref 挂回。端点合法性矩阵随本体冻结（D1/D2 审计直接消费）。

### 5.3 状态词表（B01 合同，全文唯一来源 = `kb/ontology/state-vocab.yaml`）

**生命周期**（人动，接口只建议）：`ACTIVE / SUPERSEDED / RETRACTED / ARCHIVED`

**认知状态 epistemic_status**（证据边机器推导）：`NOT_ESTABLISHED / SELF_REVIEWED / CROSS_MODEL_CHALLENGED / INDEPENDENTLY_VERIFIED`——描述"这个结论被谁检验过"。

**支撑状态 support_state**（独立词表，R-CLAIM-SEPARATION 消费）：`UNSUPPORTED / SUPPORTED / VERIFIED / REFUTED`

- `SUPPORTED`：存在 ≥1 条未失效 SUPPORTS 边指向可用量测（RES/ART 可达）；
- `VERIFIED`：SUPPORTED 且证据含 controlled_comparison + blinded_review（方法论主张）或独立复核（性能主张）；
- `REFUTED`：存在未失效 REFUTES 边；
- 转换规则机器可判（有向：UNSUPPORTED→SUPPORTED→VERIFIED；任意→REFUTED；REFUTES 失效可回退）。
- **R-CLAIM-SEPARATION 改述**：`claim_type=METHODOLOGY_EFFECTIVENESS` 的 Claim 的 support_state 标 SUPPORTED/VERIFIED 必须以 controlled_comparison + blinded_review 证据为前提，禁止榜位/LB/Submission 单独支撑。该判定只消费 support_state 与证据边类型，与 epistemic_status 解耦。

**claim_type（五值，GPT I01）**：`PERFORMANCE_CLAIM / METHODOLOGY_EFFECTIVENESS_CLAIM / DATA_PROPERTY_CLAIM（数据分布/偏移/规模类）/ MECHANISM_CLAIM（某机制在指定条件下影响某量）/ APPLICABILITY_CLAIM（某方法仅在指定条件下适用）`

**evidence_state（RES 层，全枚举+判定）**：`AVAILABLE`（工件存在且哈希匹配）/ `UNSUPPORTED`（无工件可挂，如实登记）/ `UNAVAILABLE`（曾有证据、现在拿不到）/ `STALE`（工件在但其协议/环境已失效）/ `INVALID`（工件校验失败或被判伪）/ `UNKNOWN`（无法判定）。

**提交目的**：`OFFICIAL`（计成绩、受全部门禁约束）/ `TECHNICAL_VERIFICATION`（技术性验证提交；可审计登记、不得用于正式成绩晋级——B04 例外通道）。

**纪律**：推翻而非删除——REFUTES/SUPERSEDES + 历史保留；query 默认只回 ACTIVE，`--history` 展开；ACTIVE≠VERIFIED，未推翻但证据不足的返回时必须带 support_state 与信念标记。

### 5.4 lit_audit 判定 → 核验状态映射（B01）

| lit_audit 判定 | LIT.verify_state | 语义 |
|---|---|---|
| FOUND | `VERIFIED` | 标识符可解析且元数据匹配 |
| MISMATCH | `IDENTIFIER_MISMATCH` | 作品存在但标识符错位——按真身登记，保留"它给的"字段 |
| NOT_FOUND | `NOT_FOUND` | 实抓无此作品（区别于下面三态） |
| BLOCKED / BAD_KEY / NO_INDEX | `UNVERIFIED_BLOCKED` | **取不到≠伪造**（第三态强制） |

"作品存在"与"标识符正确"是两个断言，分别记录。

### 5.5 证据独立组（GPT R04）

LIT/LRN/RES 带 `independence_group`：同一预测文件派生的本地评估、公开榜分、竞赛总结属同一组，信念层按组去重计证据权重，不得当三份独立证据。

## 6. §3 校验器 + 查询 + 信念 + 证据身份

### 6.1 validate.py
ontology 驱动：类型合法、required、端点矩阵、自环/重复边、ID 唯一、状态词表合法性（消费 state-vocab.yaml）；发现即非零退出。**先于第一次账本写入存在**。

### 6.2 query.py
`support <CLM>`（Claim←RES←RUN→ART 完整链含 sha256）、`claim <id>`（状态+信念+scope）、`known_unknowns`（按 u 排序）、`--history`。输出 byte-deterministic。

### 6.3 belief.py（GPT I02：本域标定，不继承权重）
数学形式移植（ω=(b,d,u,a)，伪计数先验，W_MAX 谦卑地板）；**权重从 `kb/ontology/belief-weights.json` 单一权威配置加载，初始档名 `ML_BELIEF_V0_UNCALIBRATED`**——未完成标定前，belief 分数不得解释为经验校准概率（输出带此声明）。标定五步（P4 内）：选 30–50 条异质主张 → 人工盲评证据等级（不看分数）→ 比较排序一致性 → 权重/折扣敏感性分析 → 标定结论回写配置新档并留 dated note。u≥0.2 是模型保留的最低不确定性质量，**不是**真实错误概率下界。证据按 independence_group 去重（§5.5）。

### 6.4 证据身份不可变（GPT B02）
- ART 一经登记内容身份不可变；**内容变化必须产生新 ART ID**（新版本），旧 ART 保留并可经 git blob 恢复；
- `refresh_refs` 拆分为两个命令：`--check`（完整性审计：报告哈希失配/缺失，**只读不改**）与 `--register-version`（显式登记新 ART 版本）——禁止静默重算覆盖历史身份；
- 派生视图（graph.sqlite/GRAPH.md）可随时重建，与账本事务边界分离。

### 6.5 kb_commit.py 统一写入入口（GPT I06）
写账本的唯一路径，要求：`expected_base_sha`（乐观锁）+ `transaction_id` + 新增实体/关系清单 + 生命周期变更清单 + **提交前全图 validate**；任一失败账本原样不变。git merge 无文本冲突≠语义合法（重复 ID/互斥生命周期/矛盾证据边由全图校验拦截）。升级触发器（何时单写者不够用）记入 manifest。

## 7. §4 规则包与闸门（sop-package，13 条）

manifest 头部：**机器包是规范唯一来源；与其他文档冲突以机器包为准，冲突本身是要报告的缺陷**。每条规则 ≥1 个变异测试反例（test_gates.py），无反例=无规则。**既有机制以引用映射入包，不建第二套判定引擎**（GPT I03）：ExperimentIR 六硬门映射为 `R-IR-GATES`（引用 SPEC-001 实现），G4 policy 映射为 `R-PROMOTION-POLICY`（引用 framework/src/governance）。

**P0（提交/实验合同）**：

| 规则 | 内容 | 拦截时机 |
|---|---|---|
| R-IR-GATES | 引用 ExperimentIR 六硬门（时序可用性/切分分离/度量定义/预算边界/基线同协议/运行授权） | 执行前 |
| R-DATA-LEAKAGE | 标签泄漏/测试集污染/跨 fold 泄漏检查不通过不得训练正式 run | 训练前 |
| R-EVALUATION-FREEZE | split、指标、选择标准冻结；变更=新 ValidationProtocol 版本，禁止原地改 | 实验前 |
| R-HOLDOUT-ISOLATION | 训练/选择/最终评估数据隔离声明；test 用于最终评估即冻结 | 实验前 |
| R-CV-BEFORE-LB | OFFICIAL 提交须 CV 佐证（CV 过基线/阈值）；TECHNICAL_VERIFICATION 提交豁免但必须登记目的且不得入正式晋级（B04） | 提交前 |
| R-ONE-PROTOCOL | 一个量测池一个协议；跨池比较须显式协议映射 | 入账时 |

**P1（证据与报告合同）**：

| 规则 | 内容 | 拦截时机 |
|---|---|---|
| R-FULL-DISTRIBUTION | 报告义务由 MetricDefinition×ValidationProtocol×SubmissionPurpose 决定（B04）：有种子/折分布的报 median/p90/失败率；单点指标报单值+协议；**禁止在无分布处填充伪统计** | 入账时 |
| R-CLAIM-SEPARATION | METHODOLOGY 主张标 SUPPORTED/VERIFIED 须 controlled_comparison+blinded_review；禁榜位/LB/Submission 单独支撑 | 入账时 |
| R-EXTERNAL-ADVICE | EXTERNAL_ADVICE 来源 CLM 须挂 kb/external/ 原文 + YIELDS_KNOWLEDGE 边 | 入账时 |
| R-CITATION-GATE | LIT 入库前过 lit_audit（§5.4 映射表） | 入库前 |
| R-CV-LB-DIVERGENCE | 提交后监控 CV-LB 分歧：阈值按指标方向/协议差异/历史波动定制（非全竞赛统一绝对差），触发即登记诊断 CLM | 提交后 |
| R-SUBMISSION-BUDGET | 提交预算与目的登记；基于榜反馈的调参须回写 SUB.receipt_ref | 提交时 |
| R-BASELINE-COMPARABILITY | 方法优劣比较须可比基线（同数据/协议/预算），否则降为观察不入 Claim | 入账时 |
| R-SKILL-PROMOTION | LIT→SKL 走 BIB_VERIFIED→内容审查→DERIVED→PILOT_TESTED→PROJECT_VALIDATED 链，derivation_type 四值防引用洗白；晋级接 G4 policy | 晋级时 |

manifest `not_established` 内联（与规则同文件）：

```yaml
not_established:
  - claim: "知识账本+闸门机制提升 ML Agent 的任务成绩"
    status: NOT_ESTABLISHED
    falsification: 本 spec §9 F 协议（F2-P 为正式检验；F2-R 仅为回顾基线）
  - claim: "F2-R 的有用实验率证明机制提高实验效率"
    status: NOT_ESTABLISHED
    falsification: B03——回顾性分析因果证明能力不成立
  - claim: "文献注入改善决策质量"
    status: NOT_ESTABLISHED
    falsification: F1 / F3
  - claim: "belief 分数是校准概率"
    status: NOT_ESTABLISHED
    falsification: ML_BELIEF_V0_UNCALIBRATED 未完成本域标定
```

## 8. §5 审计协议（audit.py，K58 等价）

| 维 | 查什么 | 级 |
|---|---|---|
| D1 | 关系类型 ∈ 本体、端点存在且合法（端点矩阵）、自环、重复边、ID 唯一 | HARD |
| D2 | 关系目标类型范围表（按观测冻结；未覆盖对→INFO） | WARN/INFO |
| D3 | required/空 label/sha256 占位/词表三方一致（本体↔validate↔audit 元检查） | HARD/WARN |
| D4 | LIT 核验状态（孤儿 LIT/重复；在线重核 D7） | WARN/INFO |
| D5 | 覆盖缺口：competency questions 以 scope/任务簇为分母 | INFO |
| D6 | README/kb 索引计数与 loader 实数一致（计数撒谎=HARD） | HARD |
| D7 | 全 LIT 重核 OpenAlex | WARN/INFO |
| D8 | 引文雪球探测漏文献 | INFO |

- 退出码只看 HARD；`--record` 审计历史；`--online` 走 lit_audit 子进程，`LIT_AUDIT_REPLAY` 强制离线回放。
- **确定性口径（GPT I08）**：字节稳定只对**冻结后的输入证据快照**成立；不同时间发起的 OpenAlex 实时查询不要求逐字节一致。
- **D8 裁决（GPT I07）**：雪球探测只作覆盖诊断，**不得作为本体完备性指标**——ML 文献空间过大，"发现了新候选"≠"此前不完备"。
- D7/D8 设独立 CI job（weekly cron + 手动 dispatch），不阻塞 PR 门。
- 审计门负例进 test_audit_gates.py（KB_ROOT 副本上变异注入：坏引用、计数谎言、孤儿实体、假回执）。

## 9. §8 证伪协议 + 分期 + 验收

### 9.1 F 协议（预注册；状态如实）

| 编号 | 证伪信号 | 方法 | 状态 |
|---|---|---|---|
| F1 | 隐藏 skills 后决策不变 | 5 个完整记录决策，隐藏 skills 由独立审查者重评 | 协议已定，未执行 |
| **F2-R** | 流程增加但决策质量不变（**回顾性诊断，B03**） | 存量 28+ 实验：编码标准事前冻结——`USEFUL`（有可追溯证据表明解决了事前问题/缩小不确定性/支撑决策）/ `NON_USEFUL`（证据足以判定未提供新知识）/ `INDETERMINATE`（记录不完整）；四指标：确认有用率、可判定样本有用率、不可判定率、最保守–最乐观识别区间；统计单位=ExperimentPlan/独立研究问题（防按 run 拆分抬高有用率）；冻结连续实验清单（不只挑有总结的）；尽可能以实验当时的 commit 为证据截点；区分 contemporaneous/retrospective 证据来源 | **随本升级执行**，结果作为 CLM 入账本，claim_type=METHODOLOGY_EFFECTIVENESS 但 **support_state 封顶 SUPPORTED（无受控对照，不得 VERIFIED），且禁止据此宣称机制改善** |
| F2-P | 同 F2-R，前瞻版 | 未来连续实验：评估规则先于结果冻结，实验发生时即时登记 | P7 执行 |
| F3 | 错误知识仍能晋升 | 注入变异体（真 DOI 曲解/指标结论不匹配/语义相反双 Claim/版本不一致/PILOT 冒充 PROJECT_VALIDATED），统计检出率与误报率 | 协议已定，未执行（规则变异测试先覆盖结构层） |
| F4 | 其他 agent 无法复刻 | 盲复刻：固定材料+未见竞赛+时限+盲评评分表 | 协议已定，未执行 |
| F5 | 开销超过收益 | 净工程价值核算 | 协议已定，未执行 |

### 9.2 分期（GPT I08：插入 P−1；每期结束都是绿的）

- **P−1 合同冻结**：关闭 B01–B04——冻结 ontology.json、state-vocab.yaml（状态转换表/端点矩阵/正反例）、 belief-weights.json、F2-R 编码标准；四文档互相引用、单一来源
- **P0 账本内核**：validate.py + 七个 schema 化空 jsonl + kb_commit + test_gates 骨架 + CI（校验器先于写入存在）
- **P1 查询与视图**：query.py + build.py + 字节稳定测试
- **P2 治理规则**：sop-package manifest + 13 条规则映射 + 每规则 ≥1 变异体 + verify_citations/lit_audit（含 replay fixture）
- **P3 审计**：audit.py D1–D6 + test_audit_gates 负例 + --record
- **P4 信念层**：belief.py（消费权威配置）+ 独立性去重 + 敏感性分析与初步标定
- **P5 存量迁移**：分层回填 + Skill L0/L1 三级登记（63/63 L0+L1；10–15 个高频/高危 skill 到 L2 原子 Claim）+ 迁移报告 + refresh_refs --check 收尾
- **P6 运行时接入**：AGENTS.md 重写 + MCP 4 工具 + F2-R 执行与 CLM 登记 + spec/manifest 同步复核
- **P7 前瞻验证**：F2-P 启动（后续独立计划）
- GPT 外审节点：P−1 合同冻结后、P5 迁移报告后、最终交付前。

### 9.3 验收硬线

1. validate.py 0 errors；
2. 无反例规则数=0（13 条全部有变异体被拦）；
3. audit.py 离线全维 HARD=0，D6 计数一致；
4. query/validate/belief/build 输出字节稳定（冻结输入口径，§8）；
5. scripts/kb/ stdlib-only 守护通过；
6. 迁移报告/not_established/F 状态表如实落盘；
7. F2-R 报告四指标齐备且 CLM 的 support_state 封顶 SUPPORTED；
8. Skill L0/L1 覆盖 63/63；
9. 现有测试全绿（ExperimentIR/DecisionTrace/governance 不回归）。

## 10. §6 存量迁移（分层回填，GPT I04 三级修订）

一次性脚本（scripts/kb/backfill/，跑完归档留证）+ 迁移报告。

| 来源 | 量 | 目标 | 处理 |
|---|---|---|---|
| lessons/*.md | 16 | CLM（RECONSTRUCTED） | 能追到实验的挂 RUN/RES 边；追不到 `evidence_state: UNSUPPORTED` 不伪装 |
| competitions/*.md | 9 | COMP + CLM(PERFORMANCE) + RES + LB 快照 | 有官方提交回执的登记 SUB（external_submission_id）；榜位挂 LeaderboardSnapshot（时点事实） |
| experiments.md | 28+ | PLAN/RUN 骨架 + HYP | run_kind=RECONSTRUCTED，hindsight 污染显式声明 |
| 16-principles.md | 16 | CLM+SCP 或降 Interpretation | 无 scope 限定的通用断言不得入 Claim |
| skills/examples/ | 63 | **SKL 三级登记（I04）** | L0=身份（哈希/版本/域/治理状态，全部 63）；L1=关键建议摘要+适用条件+证据可用性+来源位置（不作正式 Claim，63/63）；L2=原子 Claim 完整证据链（高频/高危/进入晋升流程的 10–15 个，P5 优先）。**Skill 的可信状态不得自动继承给其内部建议**；kb_query 能区分已验证/未评估/适用范围外建议 |
| ML Profile 0.1.0 | — | mappings.yaml 桥接增补 | MS-PROP 照走不阻塞 |

收尾：refresh_refs --check 哈希审计 → validate 0 errors → 视图重建。迁移报告如实记录升不了级的部分。

## 11. §7 AGENTS.md 重写 + MCP

- AGENTS.md 重写：第一原则"**不得仅因一条规则出现在本仓库就采用它——先查账本 scope/证据状态/验证范围**"；四类内容区分（Observation/Interpretation/Hypothesis/NormativeRule 附 rule_type/applicability/evidence_status）；决策点触发表从读文件改查账本（query 命令清单+输出解读）；拒答条件与禁止事项；现有 ML 操作知识保留但逐段降格标注；not_established 内联（只展示 manifest 摘要+哈希，不复制词表）。
- MCP 扩展 4 工具（现有 8 不动）：kb_query / kb_support / kb_known_unknowns / kb_graph_summary。
- ml-agent-code-template 不在范围。

## 12. 风险与边界（本升级不保证什么）

- **不保证**账本机制提升 Kaggle 名次或任何任务成绩——F 层主张，只有 F2-P/F4 通过才能建立；F2-R 是基线不是证明（B03）；
- belief 分数是**未标定**的排序工具，不是校准概率；权重变更走配置新档+dated note；
- RECONSTRUCTED 证据带 hindsight 污染，只能当线索；
- 单写者+git 边界的**升级触发器**（GPT I06）：多 agent 同时修改账本 → 引入 proposal queue（单写者审核）；跨机器实时写入 → 评估 SQLite/集中账本服务；触发器记入 manifest；
- Goodhart 风险（GPT R10）：为账本指标拆分/包装无价值实验——F2-R 以 ExperimentPlan 为统计单位 + audit D5 监测，不设"有用率阈值"类激励；
- lit_audit 依赖 OpenAlex 可用性；离线 replay 保证 CI 不依赖网络；
- 中文记录对非中文 agent 可复用性打折（沿既有声明）。

## 13. 与现有工件的关系

- PLAN/RUN/DEC/SUB 经 ir_ref/trace_ref/receipt_ref 引用 ExperimentIR/DecisionTrace/官方回执，不复制不重建；
- R-IR-GATES / R-PROMOTION-POLICY 以引用映射进规则包，判定引擎只有一套；
- 检索（发现）与核验（入库）从本升级起分开；
- ML Profile concepts.yaml 不动，mappings.yaml 增"prism-ml 概念 ↔ 账本本体类型"桥接段。
