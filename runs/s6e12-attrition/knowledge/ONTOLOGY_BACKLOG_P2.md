# P2 本体积压清单（Gemini 外评 R1 + R05/R10 实践产出，2026-12-27）

来源：docs/superpowers/gemini-reviews/gemini-kb-graph-R1-reply.md（Gemini 外部裁决）+ 本仓泄漏裁决。

## 1. 不确定度分层硬门（Q1 裁决：分级强制，非一刀切）
- `PERFORMANCE_CLAIM`：admission 必须携带 `uncertainty`（折间 std 或区间上下界 + n_splits）+ 相对同折基线的 `delta_mean`；缺一拒收（fail-closed）。
- 非 PERFORMANCE_CLAIM（取证/配置/数据性质）：`uncertainty=null` 需附 `no_uncertainty_reason`。
- 顺带补 `baseline_run_ref`（同折对照锚点）为 PERFORMANCE_CLAIM 必填——单点 AUC 无净增益语义。

## 2. 折对齐机器锚点（Q1 漏洞 1）
- VAL 协议实体增加 `folds_file_sha256` / `seed` 必填；跨模型融合前校验行级 id 对齐断言（TE 泄漏主要来源）。

## 3. 外部工件重放性（Q1 漏洞 2）
- 外部 OOF bank / partner 文件除 sha256 外记录 `collected_at` + 上游 dataset version 号；validate 增加 STALE 提示。

## 4. epistemic 词表细化（Q2 裁决：不升 VERIFIED，维持 SUPPORTED）
- 现词表 `CROSS_MODEL_CHALLENGED` 语义偏"存在反例"；value-te-works 实为"同社区双源+自复现"。
- P2 词表新增：`SINGLE_SOURCE_REPRODUCED`（单一独立组+自复现）、`PENDING_INDEPENDENT_REPLICATION`。
- INDEPENDENTLY_VERIFIED 升级条件（冻结为合同）：不同 independence_group 的独立复现（折划分/实现非拷贝），或本仓跨模型族+跨折方案严格对照。

## 5. 技能适用性一等建模（Q4 裁决）
新实体：`ApplicabilityCondition`（task_family/metric_type/data_regime/compute_budget）、`FailureMode`（反模式：TE 泄漏、public 探测 band、强基线边际稀释 tie）、`TransferContext`（赛题域签名，替代单赛 ID 绑定）。
新关系：`APPLIES_WHEN`（Skill→ApplicabilityCondition）、`FAILS_UNDER`（Skill→FailureMode）、`REQUIRES_PREREQUISITE`（Skill→Skill/ART）、`CONFLICTS_WITH`/`SUPERSEDED_BY`（Skill↔Skill）、`COMPATIBLE_WITH`（TransferContext→ApplicabilityCondition）。
落点：Phase 2 的 sop-package 规则包 + ontology 0.4.0 版本化。

## 6. rank-1 作战计划（Q3 裁决采纳，5 天窗口）
- P0（D1）：泄漏防火墙（R10 持续）；选模/权重只看同折 OOF+折间稳定；诚实锚点确认。
- P1（D2-3）：多样化自研族——value-TE 变体（平滑 m∈{10,20,50}）、多 seed、CatBoost/MLP/线性族，追求误差低相关。
- P2（D3-4）：自研族聚合为去相关元预测后与 bank 栈做低自由度嵌套融合；以折外稳定性判有效性。
- P3（D4-5）：提交预算 50 次；最终 2 份按 OOF+稳定性选，不追 public 最高（防 leak-band 反噬）。
- 判据：自研栈+bank 融合须在 OOF 上显著且稳定超 bank 单栈，否则双线保留（纯自研稳健版+审慎融合版）。

## 7. 补充（R10 审计会话，2026-12-27）

- **query 链遍历合同变更（P2）**：`REV_FOLLOW["ExperimentRun"]` 只跟 `("PRODUCES","in")`，RUN 外向的
  `PRODUCES→ART/RES` 永不可达 ⇒ 仅 RES 证据的主张永远 INCOMPLETE（现有 COMPLETE 全靠直连 ART 边）。
  P2 评估 RUN 外向跟随语义；P1 按既有约定用直连 ART SUPPORTS 边（已用于 value-te-works）。
- **边撤回机制（P2）**：`224cc62b` 冻入两条凑端点边（`RES:s6e12:v1-lb→leak-band`、
  `ART:s6e12:r05-2partner-only→partner-files-leak`）——证据语义稀释，P1 append-only 无法删；
  需要 Claim 级关系 SUPERSEDES/撤回。Gemini 下轮审阅如实声明。
- **审计器**：REFUTES 证据列已补（zero-fill 正确显示 RES:store-sales:v2，flags 2=刻意 R10）。
- **不确定度字段**：RES 实体 schema 已有 `std`/`detail` 位——R06 起新 PERFORMANCE_CLAIM 的 RES 写入
  折间 std + delta_mean + baseline_run_ref（P1 可做，硬门本身是 P2 合同变更）。
- **折锚点**：`ART:s6e12:folds-skf5-seed42` 已注册（folds_skf5_seed42.npy sha256）；R06 装载 bank
  前断言行数 699,689 与 train id 对齐。
