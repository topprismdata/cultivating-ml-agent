# 可审计知识账本升级设计（v0.11.0 → v1.0.0）

- **日期**：2026-12-26
- **状态**：已批准设计（八节逐节批准），待写实施计划
- **参考架构**：`topprismdata/duckbench-rir`（main @ a314785，2026-12-26）：可审计知识账本、K58 审计协议（D1–D8）、belief.py 信念层、lit_audit 引文闸、sop-package 机器规范包、R9–R12 治理规则、F1–F5 证伪协议
- **交付分支**：`upgrade/auditable-kb`
- **后续 SPEC 拆分预告**：实施阶段将按仓库惯例拆为 SPEC-008+（本体、校验器、规则包、审计协议、信念层各自成 SPEC）

---

## 1. 背景与动机

本仓库（cultivating-ml-agent）v0.11.0 已有扎实的**工件级**治理：ExperimentIR 六硬门（G1）、确定性复演（G2）、DecisionTrace 状态机+四眼（G3）、晋级门禁（G4）、跨域估计交换（G5）。但**知识本身**仍是无纪律的 markdown：

- 63 份 SKILL.md、16 条 lessons、9 份竞赛文档全部没有认知状态（无法回答"这条结论是否已被推翻"）；
- 没有从结论到证据的机器可走路径（Claim → 量测 → 实验 → 工件 sha256）；
- 外部知识（论文/论坛/他人建议）可以不经核验直接写进 SKILL.md；
- 成绩类主张与方法论有效性主张只在 README 里口头区分，无机器强制；
- 框架"是否真的有用"没有预注册的证伪协议。

duckbench-rir 在 2026-11 至 2026-12 的工程实践中验证了一整套机制（账本 515 实体/449 关系/0 校验错误、8+ 变异体全拦、审计协议两代迭代、信念层、OpenAlex 在线文献核验）。本设计将其移植并适配到 ML 竞赛域。

## 2. 决策记录（2026-12-26，与所有者确认）

| # | 决策点 | 选定方案 | 否决的备选 |
|---|---|---|---|
| D1 | 架构定位 | **A. 账本核心化**：新建 kb/ 子系统，可反驳知识全部登记，markdown 降级为人类视图 | B. 双轨增量；C. 只移植闸门 |
| D2 | 存量迁移 | **A. 分层回填**：lessons/竞赛结论回填 Claim（RECONSTRUCTED），skills 以 SOPCandidate 实体登记（晋升时才拆），实验记录建 Run 骨架 | B. 全量拆 Claim；C. 只建索引 |
| D3 | 本体治理 | **A. 自治本体 + 声明式桥接**：kb/ontology/ontology.json 仓库内版本化直接驱动校验器；ML Profile mappings.yaml 保留为 prism-core 晋升桥接，治理照走但不阻塞运行 | B. 等 prism 治理；C. 双本体并行 |
| D4 | 证伪协议 | **A. 五条全预注册 + 立即执行 F2**（存量 28+ 实验的 Useful Experiment Rate 离线分析） | B. 只预注册；C. 执行两条以上 |

设计八节（§4–§11）经逐节批准（2026-12-26 booldeck，全部通过）。

## 3. 目标与非目标

**目标**：

1. 知识可反驳：每条 Claim 带 scope/limitations/认知状态/信念度，推翻而非删除。
2. 证据可走通：`query.py support <CLM>` 从任意结论走到被测工件（sha256）。
3. 入库有闸：外部建议须原文先行；文献须实抓核验；成绩禁止支撑方法论主张；论文变技能须走转化链。
4. 规则非空转：每条 sop-package 规则配至少一个被变异测试证明"真会拦"的反例。
5. 审计可复用：K58 等价协议定期可跑，HARD=0 为绿线。
6. 诚实可核查：not_established 清单与证伪协议进 manifest，与规则同文件。
7. Agent 纪律：AGENTS.md 重写为"先查账本再行动"+ 四类内容区分 + 拒答条件。

**非目标**（本升级不做）：

- 不改 `framework/` 运行时代码的行为（ExperimentIR/DecisionTrace/runner 不动接口）；
- 不动 `ml-agent-code-template/`（后续独立 PR）；
- 不实现 prism-ontology 命名空间授予（桥接文档声明即可，不阻塞）；
- 不做多 agent 并发写账本的冲突仲裁（duckbench 同样只做过 union 合并；单写者假设 + git 为并发边界）；
- 不做 embedding 检索/LLM reranker（`memory-knowledge-architecture.md` 的既有路线，与账本正交）。

## 4. §1 范围与布局

新建三大件（全部仓库自治、零外部服务依赖；lit_audit 的 OpenAlex 在线腿是唯一网络依赖，可离线 replay）：

```
kb/
├── ontology/ontology.json        # 本体 v1.0.0（类型/关系/必填字段/前缀）
├── data/                          # 账本（JSONL，按记录类型分文件）
│   ├── assets.jsonl              #   ART/ModelAsset/PolicyAsset 等
│   ├── domain.jsonl              #   MLTask/DatasetSnapshot/FeatureSet/ValidationProtocol/MetricDefinition/Scope
│   ├── evaluations.jsonl         #   ExperimentRun/MetricResult
│   ├── experiments.jsonl         #   ExperimentPlan/Hypothesis
│   ├── knowledge.jsonl           #   Claim/Skill/LiteratureSource
│   ├── learning.jsonl            #   LearningResource（外部建议原文登记）
│   └── relations.jsonl           #   全部关系边
├── external/                      # 外部建议/文献原文存档（未改一字）+ 核验记录
├── generated/                     # 生成视图（GRAPH.md/GROWTH.md/graph.sqlite/audit-report.json/audit-history.jsonl）
└── README.md                      # 账本索引与查询指引（计数由 D6 审计门守）
sop-package/
├── manifest.yaml                  # 机器规范唯一来源声明 + not_established 清单
└── rules/R-*.yaml                 # 每条规则一个文件（拦截时机/检查器路径/适用范围）
scripts/kb/
├── validate.py query.py build.py belief.py audit.py lit_audit.py
├── verify_citations.py refresh_refs.py
└── test_gates.py test_audit_gates.py   # 变异测试（规则反例 + 审计门负例）
```

现有 `framework/`、`docs/ml-agent-memory/`、`skills/examples/` 位置不动：账本通过"路径 + sha256"引用它们（EvidenceArtifact / LearningResource 实体）。重写只发生在根 `AGENTS.md`。

**运行时铁律**（沿用本仓既有纪律，见 `tests/test_experiment_ir.py::test_runtime_module_imports_no_mlflow_or_sklearn`）：`scripts/kb/` 运行时模块 stdlib-only，禁 mlflow/sklearn/pandas import，回归测试守护；jsonschema 可选、缺失时回退内置最小检查。Python ≥ 3.10，纯标准库工具链进现有 pytest + CI（`.github/workflows/ci.yml`）。

## 5. §2 本体 v1

### 5.1 实体类型（20 类）

前缀即 ID 前缀；ID 规则 `<PREFIX>:<来源文档缩写>:<slug>`（如 `CLM:s6e5:ffill-fix`），全库唯一，不使用 uuid4/墙钟（与 ledger.py 同纪律）。required 字段为本体层强制（validate.py 执行）；下表为设计层清单，**实现时在 P0 冻结为 ontology.json 并锁定测试**。

| 类型 | 前缀 | 对齐现有工件 | required（草案） |
|---|---|---|---|
| Competition | COMP | competitions/*.md | platform, namespace, official_url |
| MLTask | TASK | ExperimentIR.task | task_family, objective, metric_ref |
| DatasetSnapshot | DATA | ExperimentIR.data | data_ref, fingerprint(sha256), freeze_at |
| FeatureSet | FEAT | ExperimentIR.features | construction_ref, columns_digest |
| ValidationProtocol | VAL | pipeline/splits.py | split_strategy, folds, leakage_guard |
| MetricDefinition | MET | utils/metrics.py | name, direction, aggregation, failure_policy |
| ExperimentPlan | PLAN | ExperimentIR 文档本体 | ir_ref, content_hash, hypotheses |
| ExperimentRun | RUN | ir/runner.py 执行实例 | plan_ref, run_kind, budget_min |
| EvidenceArtifact | ART | outputs/ 下文件 | path, sha256, role |
| MetricResult | RES | log.metric 产物 | value, protocol_ref, pool_id, direction |
| ModelAsset | MOD | models/ 工件 | format, weight_ref |
| Claim | CLM | lessons/竞赛结论 | statement, claim_type, scope_ref, limitations |
| Scope | SCP | 新增 | applicability, exclusions |
| Hypothesis | HYP | Rule 2（一实验一假设） | prediction, plan_ref |
| Decision | DEC | DecisionTrace | trace_ref, options_considered |
| Skill | SKL | skills/examples/ | skill_path, sha256, governance_status |
| LiteratureSource | LIT | knowledge/ 检索结果 | identifier(doi/arxiv), title, verify_state |
| LearningResource | LRN | kb/external/ 原文 | source_kind, verbatim_path, origin |
| PolicyAsset | POL | governance/policies/ | policy_ref, sha256, locked_at |
| Authority | AUT | 四眼原则 A2 | identity, role |

### 5.2 关系类型（10 类）

`SUPPORTS`（证据→Claim）、`REFUTES`（证据→Claim，推翻）、`SUPERSEDES`（Claim→Claim，替代）、`PRODUCES`（Run→工件/RES）、`DEPENDS_ON`（Run→Plan/Data）、`YIELDS_KNOWLEDGE`（LRN/LIT→CLM，R9 强制边）、`DERIVED_FROM`（SKL→LIT/LRN，转化链边）、`APPLIES_TO`（CLM/SKL→SCP/Task）、`MEASURED_UNDER`（RES→VAL，协议绑定）、`EVOLVED_INTO`（SKL→SKL，技能演进）。校验器按类型检查端点合法性（D2 范围表）。

### 5.3 状态词表（双层分离）

- `lifecycle_status`: ACTIVE / SUPERSEDED / RETRACTED / ARCHIVED —— 生命周期由人（授权方）动作改变，接口只产出建议（G4 同款约束）。
- `epistemic_status`: UNSUPPORTED / SELF_REVIEWED / CROSS_MODEL_CHALLENGED / INDEPENDENTLY_VERIFIED / NOT_ESTABLISHED —— 认知状态由证据边机器推导（belief 层复核）。
- `claim_type`: PERFORMANCE_CLAIM / METHODOLOGY_EFFECTIVENESS_CLAIM —— R10 主张分离的强制词表，二者不得互相支撑。
- `evidence_state`（RES 层）: AVAILABLE / UNSUPPORTED / UNAVAILABLE / STALE / INVALID / UNKNOWN。
- **纪律**：推翻而非删除——REFUTES/SUPERSEDES 边 + 历史保留；`query.py` 默认只回 ACTIVE，`--history` 展开被推翻历史；ACTIVE ≠ VERIFIED，未推翻但证据不足的照样返回但必须带信念标记。

## 6. §3 校验器 + 查询 + 信念层

- `validate.py`：ontology 驱动——类型合法性、required 字段、关系端点存在性与类型范围、自环/重复边、ID 唯一性；发现即非零退出。**校验器必须在第一次账本写入之前存在**（duckbench 最小复刻路径第 1 条）。
- `query.py`：`support <CLM>` 打印完整证据链（CLM ← RES ← RUN → ART，含 sha256）；`claim <id>` 输出状态+信念+scope；`known_unknowns` 按不确定度排序列出高 u 主张；`--history` 展开被推翻历史。
- `belief.py`：从 SUPPORTS/REFUTES 图确定性计算主观意见 ω=(b,d,u,a)（移植 duckbench 模型：类型权重 × 来源核验折扣，先验伪计数 1+，W_MAX=4 谦卑地板 u≥0.2，p=b+a·u）。**权重冻结点**：实现值冻结于 belief.py 与本 spec 的修订版内，改权重必须同 commit 更新测试并留 dated note。输出字节稳定、无时间戳。
- `build.py`：生成 `generated/GRAPH.md`（实体/关系统计 + 证据链示例）、`GROWTH.md`（增长曲线）、`graph.sqlite`（只读查询加速，可随时重建）。
- 全部命令输出 byte-deterministic（无墙钟字段进输出），有测试锁定。

## 7. §4 规则包与闸门（sop-package）

manifest 头部声明：**机器包是规范唯一来源；与本 spec 或 AGENTS.md 冲突时以机器包为准，冲突本身是要报告的缺陷**。规则文件 `rules/R-*.yaml`（拦截时机 / 检查器 / 适用范围 / 反例指针）。**每条规则必须配 ≥1 个变异测试证明它真会拦（test_gates.py 负例）；没有反例的规则等于没有规则**。

| 规则 ID | 内容（ML 域改写） | 拦截时机 | 对应 duckbench |
|---|---|---|---|
| R-CV-BEFORE-LB | CV 分数未过基线/阈值不得产生提交动作；提交必须记录 CV+LB 双值 | 提交前（evaluation_gate 扩展） | R5 精神 |
| R-FULL-DISTRIBUTION | 任何成绩主张必须报全分布（median/p90/未完赛率），禁止只报 best 单值 | 入账时（RES 校验） | R-tail-full-distribution |
| R-ONE-PROTOCOL | 一个量测池一个验证协议：RES 必须绑 VAL；跨池比较必须显式声明协议映射，否则校验拒绝 | 入账时 | §2.2 纪律 2 |
| R-CLAIM-SEPARATION | METHODOLOGY_EFFECTIVENESS_CLAIM 标 SUPPORTED/VERIFIED 必须有 controlled_comparison + blinded_review 证据；**禁止**榜位/LB 分数单独支撑 | 入账时 | R10 |
| R-EXTERNAL-ADVICE | EXTERNAL_ADVICE 来源的 CLM 必须挂 kb/external/ 原文（未改一字）+ YIELDS_KNOWLEDGE 边 + 来源链接 | 入账时 | R9 |
| R-CITATION-GATE | LIT 入库前必须过 lit_audit 实抓核验：FOUND/MISMATCH/NOT_FOUND/BLOCKED/BAD_KEY/NO_INDEX 分类；**查不到≠伪造**（第三状态强制）；"作品存在"与"标识符正确"是两个断言，分别记录 | 入库前 | 引文闸 + lit_audit |
| R-SKILL-PROMOTION | LIT→SKL 必须走 BIB_VERIFIED→内容审查→DERIVED→PILOT_TESTED→PROJECT_VALIDATED 链，derivation_type 四值（DIRECT_FINDING/AUTHOR_INTERPRETATION/CROSS_DOMAIN_INFERENCE/ENGINEERING_HYPOTHESIS）防"引用洗白"；SKL 晋级接 G4 policy（预注册阈值、四眼、禁止自动晋升） | 晋级时 | §4.1 转化链 + R12 精神 |

manifest `not_established` 内联（与规则同文件，无人能只读规则不读边界）：

```yaml
not_established:
  - claim: "知识账本+闸门机制提升 ML Agent 的任务成绩"
    status: NOT_ESTABLISHED
    falsification: 本 spec §11 F 协议
  - claim: "文献注入改善决策质量"
    status: NOT_ESTABLISHED
    falsification: F1 / F3
```

## 8. §5 审计协议（audit.py，K58 等价）

维度移植（D1–D6 离线，D7/D8 需 `--online`）：

| 维 | 查什么 | 级 |
|---|---|---|
| D1 | 关系类型 ∈ 本体、端点存在、自环、重复边、类型 ∈ 本体 | HARD |
| D2 | 关系目标类型范围表（按观测用法冻结于 audit.py，未覆盖对→INFO） | WARN/INFO |
| D3 | 按类型必填字段、空 label/statement、sha256 TODO 占位、必填三方一致性（本体↔validate↔audit 元检查） | HARD/WARN |
| D4 | LIT 核验状态（离线：无 VERIFIED 引文/大小写重复/孤儿 LIT；在线：D7 重核） | WARN/INFO |
| D5 | 覆盖缺口：以 scope/任务簇为分母的 competency questions（"账本要能回答什么"） | INFO |
| D6 | README/kb 索引计数与 loader 实数一致（计数撒谎=HARD） | HARD |
| D7 | 全部 LIT 重核 OpenAlex（verdict 分类，standing gate 并入） | WARN/INFO |
| D8 | 引文雪球（referenced_works/cited_by）探测漏文献 | INFO |

- 严重级 HARD/WARN/INFO；退出码只看 HARD；输出确定性无时间戳；`--record` 追加审计历史（audit-history.jsonl）；`--online` 走 lit_audit 子进程，`LIT_AUDIT_REPLAY=<fixture>` 强制离线回放（CI 用）。
- **在线腿降级**：本仓文献量远小于 duckbench，D7/D8 设为独立 CI job（weekly cron + 手动 workflow_dispatch），不阻塞 PR 门。
- 审计门负例进 `test_audit_gates.py`（在 KB_ROOT 指向的副本上变异注入：坏引用、计数谎言、孤儿实体——证明门禁非空转）。

## 9. §6 存量迁移（分层回填）

一次性迁移脚本（`scripts/kb/backfill/`，跑完归档留证）+ 迁移报告（`kb/backfill-report-2026-12.md`）。映射：

| 来源 | 量 | 目标 | 证据处理 |
|---|---|---|---|
| lessons/*.md | 16 | CLM（RECONSTRUCTED 标注） | 能追到 experiments.md 条目的挂 RUN/RES 边；追不到的 `evidence_state: UNSUPPORTED`，**不伪装** |
| competitions/*.md | 9 | COMP + CLM(PERFORMANCE) + RES | 有 LB/CV 数字的建 RES；无工件（submission/model 文件）可挂的如实 UNSUPPORTED |
| experiments/experiments.md | 28+ 条 | ExperimentPlan/RUN 骨架 + HYP | run_kind 标 RECONSTRUCTED；hindsight 污染显式声明 |
| 16-principles.md | 16 | CLM + SCP | 通用原则必须带 scope 限定，否则降为 Interpretation 不入 CLM |
| skills/examples/*/SKILL.md | 63 | SKL（governance_status=SOPCandidate） | 不逐条拆 Claim；晋升时按 R-SKILL-PROMOTION 链拆；已有跨项目验证记录的可直接登记 PROJECT_VALIDATED + 证据边 |
| ML Profile 0.1.0 | — | mappings.yaml 桥接更新 | prism-ml 概念 ↔ 本体类型的映射表；MS-PROP 路径照走，不阻塞 |

迁移收尾三件套：refresh_refs 式哈希审计（每个文件引用逐条算哈希）→ validate 0 errors → 生成视图重建。迁移报告如实记录升不了级的部分（预计多数 RES 无原始工件）。

## 10. §7 AGENTS.md 重写 + 视图 + MCP

- **AGENTS.md 重写**（骨架参照 duckbench AGENT_INSTRUCTIONS）：
  - 第一原则改为：**不得仅因一条规则出现在本仓库就采用它——先查账本的 scope、证据状态与验证范围**；
  - 四类内容显式区分：Observation / Interpretation / Hypothesis / NormativeRule，规范性内容附 rule_type / applicability / evidence_status；
  - 决策点触发表：从"读 markdown 文件"改为"查账本"（query 命令清单 + 预期输出解读）；
  - 拒答条件（账本无证据的请求须声明而非编造）与禁止事项（禁止绕过 R-CLAIM-SEPARATION 写"框架有效"类陈述）；
  - 现有 ML 操作知识（五阶段流水线、竞赛指南、框架 gotchas）保留，但降格为 Observation/NormativeRule 混合体并逐段标注；
  - not_established 清单内联。
- **MCP server 扩展 4 工具**（现有 8 工具不动）：`kb_query`（claim 状态+信念）、`kb_support`（证据链）、`kb_known_unknowns`、`kb_graph_summary`。
- **生成视图**：dashboard 类速查由 build.py 产出进 kb/generated/，docs/ml-agent-memory/dashboard.md 保留人工层并加指向账本的索引头。

## 11. §8 证伪协议 + 分期 + 验收

### 11.1 F 协议（全部预注册进本 spec 与 sop-package；状态列如实）

| 编号 | 证伪信号 | 方法 | 状态 |
|---|---|---|---|
| F1 | 隐藏 skills 后决策不变 | 取 5 个有完整记录的决策，隐藏 skills 让独立审查者重评，比较行为差异 | 协议已定，未执行 |
| **F2** | 流程增加但决策质量不变 | 对存量 28+ 实验离线算：Useful Experiment Rate（假设的失败实验也算有用）/ 无效实验率 / 重复失败率 / 决策推翻率 | **随本升级执行**，结果作为 CLM 入账本 |
| F3 | 错误知识仍能晋升 | 注入错误知识变异体（真 DOI 曲解正文/指标与结论不匹配/语义相反双 Claim/版本不一致/PILOT 冒充 PROJECT_VALIDATED），统计检出率与误报率 | 协议已定，未执行（R-CITATION-GATE/R-SKILL-PROMOTION 变异测试先覆盖结构层） |
| F4 | 其他 agent 无法复刻 | 盲复刻：固定材料 + 未见竞赛 + 时限 + 盲评评分表 | 协议已定，未执行 |
| F5 | 开销超过收益 | 净工程价值核算：节省的无效实验 vs 维护分钟 + 每决策开销 | 协议已定，未执行 |

### 11.2 分期交付（每期结束都是绿的）

- **P0**：ontology.json v1.0.0 + validate.py + 七个 schema 化空 jsonl + test_gates 骨架 + CI 接入（账本先于写入存在）
- **P1**：query.py（support/claim/known_unknowns/--history）+ build.py 生成视图 + 字节稳定测试
- **P2**：sop-package manifest + 7 条规则 + 每规则 ≥1 变异体 + verify_citations/lit_audit（含离线 replay fixture）
- **P3**：audit.py D1–D6 + test_audit_gates 负例 + --record
- **P4**：belief.py + 权重冻结测试
- **P5**：存量迁移脚本 + 迁移报告 + refresh_refs 收尾
- **P6**：AGENTS.md 重写 + MCP 4 工具 + F2 执行与 CLM 登记 + spec/manifest 同步复核 + D7/D8 可选 CI job
- GPT 外审节点：spec 定稿后（本文件）、P5 迁移报告后、最终交付前。

### 11.3 验收硬线（全部满足才算完成）

1. `validate.py` 对迁移后账本报 0 errors；
2. sop-package 每条规则 ≥1 个变异体被 test_gates.py 证明拦截（无反例规则数 = 0）；
3. `audit.py`（离线全维）HARD = 0；D6 计数一致；
4. query/validate/belief/build 输出字节稳定（重跑 diff 为空）；
5. `scripts/kb/` 运行时模块 stdlib-only 守护测试通过；
6. 迁移报告 + not_established + F 协议状态表如实落盘（UNUPPORTED/未执行不伪装）；
7. F2 报告作为 CLM 入账本，带协议声明与口径；
8. 现有测试套件全绿（ExperimentIR/DecisionTrace/governance 不回归）。

## 12. 风险与边界（本升级不保证什么）

- **不保证**账本机制提升 Kaggle 名次或任何任务成绩——那是 F 层主张，只有 F1–F5 通过才能建立；
- 迁移的 RECONSTRUCTED 证据带 hindsight 污染，只能当线索不能当独立证据（duckbench 同款限制）；
- 单写者假设：多 agent 并发写账本无仲裁（git 为并发边界，冲突=校验失败人工裁决）；
- belief 层权重是工程判断不是标定结果；u≥0.2 地板意味着本库**永远不存在"确定"**；
- lit_audit 依赖 OpenAlex 可用性；离线 replay 保证 CI 不依赖网络；
- 中文为主的记录对非中文 agent 可复用性打折（沿 README 既有声明）。

## 13. 与现有工件的关系

- **ExperimentIR / runner / DecisionTrace**：PLAN/RUN/DEC 实体通过 `ir_ref` / `trace_ref` 引用它们，**不复制不重建**——账本是索引与认知层，工件与哈希仍在原处；
- **G4 晋级 policy**：R-SKILL-PROMOTION 直接调用 `framework/src/governance/` 的 policy 判定，不另立阈值；
- **memory/knowledge 层（arxiv/S2/Kaggle 检索、3 层记忆）**：保持不变；检索结果要成为 LIT 必须过 R-CITATION-GATE——检索是发现，核验是入库，两件事从本升级起分开；
- **ML Profile 0.1.0**：concepts.yaml 不动，mappings.yaml 增补"prism-ml 概念 ↔ 账本本体类型"桥接段；MS-PROP 提案照走。
