# KB Graph

## Entities

| type | count |
|---|---|
| Authority | 0 |
| Claim | 5 |
| Competition | 1 |
| DatasetSnapshot | 0 |
| Decision | 0 |
| EvidenceArtifact | 7 |
| ExperimentPlan | 2 |
| ExperimentRun | 2 |
| FeatureSet | 0 |
| Hypothesis | 0 |
| LeaderboardSnapshot | 0 |
| LearningResource | 0 |
| LiteratureSource | 0 |
| MLTask | 1 |
| MetricDefinition | 2 |
| MetricResult | 5 |
| ModelAsset | 0 |
| PolicyAsset | 0 |
| Scope | 2 |
| Skill | 0 |
| Submission | 0 |
| ValidationProtocol | 3 |

## Relations

| type | count |
|---|---|
| APPLIES_TO | 6 |
| DEPENDS_ON | 5 |
| DERIVED_FROM | 0 |
| EVOLVED_INTO | 0 |
| MEASURED_UNDER | 4 |
| PRODUCES | 5 |
| REFUTES | 1 |
| SUPERSEDES | 0 |
| SUPPORTS | 8 |
| YIELDS_KNOWLEDGE | 0 |

## Sample evidence chains

Showing first 3 of 4 default-visible claims

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:s6e12:dataset-properties [statement=S6E12 数据性质：target attrition 为 'Yes'/'No' 字符串（正例率 0.1779）；pandas 3 下 6 个类别列为 str dtype（非 object）；无缺失、无重复 id、train/test id 无重叠；21 数值 + 6 类别特征]
  <-SUPPORTS-- ART:s6e12:eda-report [path=runs/s6e12-attrition/outputs/metrics/eda_report.json role=ANALYSIS sha256=8d14187591ab83cbb988df4f7a7404fc31a3232b1a1b9ceac4aa804c0159ed1b]
  ARTIFACT ART:s6e12:eda-report [path=runs/s6e12-attrition/outputs/metrics/eda_report.json role=ANALYSIS sha256=8d14187591ab83cbb988df4f7a7404fc31a3232b1a1b9ceac4aa804c0159ed1b]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

```text
CHAIN_STATUS: UNSUPPORTED
CHAIN_SOURCE CLM:s6e12:framework-gaps [statement=S6E12 验证暴露 4 个框架缺口：metrics.get_metric 缺 roc_auc；pandas 3 下 dtype=='object' 类别判别失效；AGENTS.md 为旧口径（19 skills / Obsidian 路径）；submit_to_kaggle 依赖 PATH 上的 kaggle 可执行文件]
```

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:s6e12:r01-baseline [statement=S6E12 R01 原始特征 HGB baseline：5 折分层 CV ROC AUC 0.835241±0.000456，public LB 0.83676（LB-CV 差 +0.00152）]
  <-SUPPORTS-- ART:s6e12:lb-receipt-r01 [path=runs/s6e12-attrition/outputs/metrics/lb_r01_receipt.json role=LEADERBOARD_RECEIPT sha256=64bcd323da5a33b30409d1b25851ca95f47afff5bfae63d68a81a9f4f5e75038]
  <-SUPPORTS-- ART:s6e12:metrics-r01 [path=runs/s6e12-attrition/outputs/metrics/metrics_R01_baseline.json role=METRICS sha256=f5a265df9d86086c35f8d82a758e642f4de72fe5d7383a6b0ac56208f8c49123]
  <-SUPPORTS-- RES:s6e12:r01-cv [evidence_state=AVAILABLE protocol_ref=VAL:s6e12:cv5-stratified value=0.835241]
  <-SUPPORTS-- RES:s6e12:r01-lb [evidence_state=AVAILABLE protocol_ref=VAL:s6e12:public-lb value=0.83676]
  <-PRODUCES-- RUN:s6e12:r01-baseline [plan_ref=PLAN:s6e12:r01-baseline run_kind=EXECUTED]
  <-DEPENDS_ON-- MET:s6e12:roc-auc
  <-DEPENDS_ON-- PLAN:s6e12:r01-baseline
  <-DEPENDS_ON-- VAL:s6e12:cv5-stratified
  <-DEPENDS_ON-- VAL:s6e12:public-lb
  <-PRODUCES-- RUN:s6e12:r01-baseline (CYCLE_CUT)
  ARTIFACT ART:s6e12:metrics-r01 [path=runs/s6e12-attrition/outputs/metrics/metrics_R01_baseline.json role=METRICS sha256=f5a265df9d86086c35f8d82a758e642f4de72fe5d7383a6b0ac56208f8c49123]
  ARTIFACT ART:s6e12:lb-receipt-r01 [path=runs/s6e12-attrition/outputs/metrics/lb_r01_receipt.json role=LEADERBOARD_RECEIPT sha256=64bcd323da5a33b30409d1b25851ca95f47afff5bfae63d68a81a9f4f5e75038]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

## Contracts

contract_bundle_sha256: 4a46b13ac699b24f41d9dd0f13cbf1d1af0473745d135f959a5cfad99c07a56c

ledger_identity_sha256: 8a7dbb3adff4243db424162fba68aaaadc3ab064a08fa70c846fa702b4f5332b
