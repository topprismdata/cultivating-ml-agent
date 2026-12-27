# S6E12 项目本体（Ontology）与知识库推理规则

本文件把 S6E12 项目映射到 `kb/ontology/ontology.json`（22 类型 / 10 关系），并规定"先建知识库、再由知识库推导实验假设"的推理规则。

## 1. 实体类型映射（kb ontology → S6E12 实例）

| kb 类型 | 前缀 | S6E12 实例 | 说明 |
|---|---|---|---|
| Competition | COMP | `COMP:s6e12:kaggle` | Playground S6E12 |
| MLTask | TASK | `TASK:s6e12:attrition` | 表格二分类 P(attrition=Yes) |
| Scope | SCP | `SCP:s6e12:attrition-tabular` | 适用范围/排除项 |
| DatasetSnapshot | DATA | `DATA:s6e12:train` / `DATA:s6e12:test` | 数据快照（sha256 指纹） |
| FeatureSet | FEAT | `FEAT:s6e12:raw-68` | R01 原始特征集（21 数值 + 6 类别 one-hot=68） |
| ValidationProtocol | VAL | `VAL:s6e12:cv5-stratified` / `VAL:s6e12:public-lb` | 5 折分层 CV / 官方 public LB |
| MetricDefinition | MET | `MET:s6e12:roc-auc` | roc_auc, maximize |
| ExperimentPlan | PLAN | `PLAN:s6e12:r01-baseline` … | ExperimentIR 契约（content_hash） |
| ExperimentRun | RUN | `RUN:s6e12:r01-baseline` … | 执行记录 |
| MetricResult | RES | `RES:s6e12:r01-cv` / `RES:s6e12:r01-lb` … | 量测值（带协议） |
| EvidenceArtifact | ART | `ART:s6e12:*` | sha256 冻结的事实来源（报告/回执/度量） |
| Claim | CLM | `CLM:s6e12:*` | 主张（性能/数据性质/机制/适用性） |
| Skill | SKL | `SKL:s6e12:*` | `skills/examples/` 的相关技能（SOPCandidate） |
| LearningResource | LRN | `LRN:s6e12:original-dataset` | 外部原始数据集资料 |
| Hypothesis | HYP | `HYP:s6e12:r02-*` … | 待检验假设（必须挂 PLAN） |
| Decision | DEC | DecisionTrace `dt-*`（runs/s6e12-attrition/decisions/） | 决策事件链 |

## 2. 领域概念

- **信号特征（数据性质）**：engagement_score(−0.379)、burnout_score(+0.377)、manager_support_score(−0.291)、work_life_balance_score(−0.250)、overtime_hours_per_week(+0.241)；类别上仅 work_mode 有显著边际差异（Onsite 0.238 / Hybrid 0.171 / Remote 0.113）。
- **数据同分布**：train/test 数值漂移 |z|≤0.004、类别 TV≤0.004；无重复特征行、无 train/test 特征行重叠 → 分层 CV 对 public LB 有代表性（R01 实测 LB−CV = +0.00152）。
- **外部来源**：数据由 `uditjain13/employee-attrition-and-hr-analytics-2026` 合成（特征分布"接近但不完全相同"）→ 外部数据融合是候选假设来源。

## 3. 状态语义

- `lifecycle_status`：ACTIVE / SUPERSEDED / RETRACTED / ARCHIVED
- `support_state`：UNSUPPORTED → SUPPORTED → VERIFIED（P1 锁定）/ REFUTED
- `epistemic_status`：NOT_ESTABLISHED / SELF_REVIEWED / CROSS_MODEL_CHALLENGED / INDEPENDENTLY_VERIFIED
- 查询默认只返回 ACTIVE 且非 REFUTED；被推翻保留 `--history`。

## 4. 推理规则（KB 驱动）

- **R1 假设必须有知识库锚点**：每个待测假设（HYP）至少引用一条 SKL（经 `APPLIES_TO` 挂到 SCP/TASK）、数据性质 Claim 或 LRN；无锚点的想法不进入实验队列。
- **R2 提交门槛**：CV 改进才提交；LB−CV 差 > 0.005 触发排查（SKL `kaggle-oof-lb-validation-protocol` / `cv-lb-gap-acknowledgment`）；连续 3 次 CV 改进未在 LB 复现 → 停止调参转范式。
- **R3 饱和检测**：连续 3 次 FE 实验无 CV 改进 → 判定特征工程饱和，转模型/集成/外部数据（SKL `feature-engineering-saturation-detection`）。
- **R4 集成门槛**：OOF 相关性 > 0.995 或单模型明显更弱（Δ>0.03）时不集成（SKL `ensemble-model-correlation-trap` / `model-ensemble`）；主导族权重更高（SKL `kaggle-optimal-blending`）。
- **R5 外部数据**：外部原始数据集（LRN → `CLM:s6e12:external-origin`）可用，但入账前需核对分布差异并记录局限。
- **R6 结论入账**：每次实验 = PLAN(content_hash) + RUN + RES（CV/LB 分开协议）+ Claim + SUPPORTS（RES/ART 证据边）；推翻用 REFUTES/REFUTED，不删除。
- **R7 先查后跑**：运行 `scripts/kb_reason.py` 读取账本（claims / skills / hypotheses / 链状态）生成假设队列，再写 ExperimentIR 并执行。

## 3. P2 本体积压清单（Gemini 外评 R1 + R05/R10 实践产出，2026-12-27）

来源：docs/superpowers/gemini-reviews/gemini-kb-graph-R1-reply.md（Gemini 外部裁决）+ 本仓泄漏裁决。

### 3.1 不确定度分层硬门（Q1 裁决：分级强制，非一刀切）
- `PERFORMANCE_CLAIM`：admission 必须携带 `uncertainty`（折间 std 或区间上下界 + n_splits）+ 相对同折基线的 `delta_mean`；缺一拒收（fail-closed）。
- 非 PERFORMANCE_CLAIM（取证/配置/数据性质）：`uncertainty=null` 需附 `no_uncertainty_reason`。
- 顺带补 `baseline_run_ref`（同折对照锚点）为 PERFORMANCE_CLAIM 必填——单点 AUC 无净增益语义。

### 3.2 折对齐机器锚点（Q1 漏洞 1）
- VAL 协议实体增加 `folds_file_sha256` / `seed` 必填；跨模型融合前校验行级 id 对齐断言（TE 泄漏主要来源）。

### 3.3 外部工件重放性（Q1 漏洞 2）
- 外部 OOF bank / partner 文件除 sha256 外记录 `collected_at` + 上游 dataset version 号；validate 增加 STALE 提示。

### 3.4 epistemic 词表细化（Q2 裁决：不升 VERIFIED，维持 SUPPORTED）
- 现词表 `CROSS_MODEL_CHALLENGED` 语义偏"存在反例"；value-te-works 实为"同社区双源+自复现"。
- P2 词表新增：`SINGLE_SOURCE_REPRODUCED`（单一独立组+自复现）、`PENDING_INDEPENDENT_REPLICATION`。
- INDEPENDENTLY_VERIFIED 升级条件（冻结为合同）：不同 independence_group 的独立复现（折划分/实现非拷贝），或本仓跨模型族+跨折方案严格对照。

### 3.5 技能适用性一等建模（Q4 裁决）
新实体：`ApplicabilityCondition`（task_family/metric_type/data_regime/compute_budget）、`FailureMode`（反模式：TE 泄漏、public 探测 band、强基线边际稀释 tie）、`TransferContext`（赛题域签名，替代单赛 ID 绑定）。
新关系：`APPLIES_WHEN`（Skill→ApplicabilityCondition）、`FAILS_UNDER`（Skill→FailureMode）、`REQUIRES_PREREQUISITE`（Skill→Skill/ART）、`CONFLICTS_WITH`/`SUPERSEDED_BY`（Skill↔Skill）、`COMPATIBLE_WITH`（TransferContext→ApplicabilityCondition）。
落点：Phase 2 的 sop-package 规则包 + ontology 0.4.0 版本化。

### 3.6 rank-1 作战计划（Q3 裁决采纳，5 天窗口）
- P0（D1）：泄漏防火墙（R10 持续）；选模/权重只看同折 OOF+折间稳定；诚实锚点确认。
- P1（D2-3）：多样化自研族——value-TE 变体（平滑 m∈{10,20,50}）、多 seed、CatBoost/MLP/线性族，追求误差低相关。
- P2（D3-4）：自研族聚合为去相关元预测后与 bank 栈做低自由度嵌套融合；以折外稳定性判有效性。
- P3（D4-5）：提交预算 50 次；最终 2 份按 OOF+稳定性选，不追 public 最高（防 leak-band 反噬）。
- 判据：自研栈+bank 融合须在 OOF 上显著且稳定超 bank 单栈，否则双线保留（纯自研稳健版+审慎融合版）。
