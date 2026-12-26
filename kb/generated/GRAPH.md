# KB Graph

## Entities

| type | count |
|---|---|
| Authority | 0 |
| Claim | 7 |
| Competition | 1 |
| DatasetSnapshot | 2 |
| Decision | 0 |
| EvidenceArtifact | 10 |
| ExperimentPlan | 2 |
| ExperimentRun | 2 |
| FeatureSet | 1 |
| Hypothesis | 0 |
| LeaderboardSnapshot | 0 |
| LearningResource | 1 |
| LiteratureSource | 0 |
| MLTask | 1 |
| MetricDefinition | 2 |
| MetricResult | 5 |
| ModelAsset | 0 |
| PolicyAsset | 0 |
| Scope | 2 |
| Skill | 8 |
| Submission | 0 |
| ValidationProtocol | 3 |

## Relations

| type | count |
|---|---|
| APPLIES_TO | 16 |
| DEPENDS_ON | 7 |
| DERIVED_FROM | 0 |
| EVOLVED_INTO | 0 |
| MEASURED_UNDER | 4 |
| PRODUCES | 5 |
| REFUTES | 1 |
| SUPERSEDES | 0 |
| SUPPORTS | 10 |
| YIELDS_KNOWLEDGE | 1 |

## Sample evidence chains

Showing first 3 of 6 default-visible claims

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:s6e12:dataset-properties [statement=S6E12 数据性质：target attrition 为 'Yes'/'No' 字符串（正例率 0.1779）；pandas 3 下 6 个类别列为 str dtype（非 object）；无缺失、无重复 id、train/test id 无重叠；21 数值 + 6 类别特征]
  <-SUPPORTS-- ART:s6e12:eda-report [path=runs/s6e12-attrition/outputs/metrics/eda_report.json role=ANALYSIS sha256=8d14187591ab83cbb988df4f7a7404fc31a3232b1a1b9ceac4aa804c0159ed1b]
  ARTIFACT ART:s6e12:eda-report [path=runs/s6e12-attrition/outputs/metrics/eda_report.json role=ANALYSIS sha256=8d14187591ab83cbb988df4f7a7404fc31a3232b1a1b9ceac4aa804c0159ed1b]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:s6e12:external-origin [statement=S6E12 数据由 uditjain13/employee-attrition-and-hr-analytics-2026 合成（特征分布接近但不完全相同）；原始数据 ~700KB 单 csv，可作为外部样本/先验候选来源，需先核对分布差异]
  <-SUPPORTS-- ART:s6e12:original-dataset-doc [path=runs/s6e12-attrition/knowledge/original_dataset.md role=ANALYSIS sha256=7ed63a11c7adec3a9cafc623fec23829f6fbcc8c0c260d6412d4827c55f4cbac]
  ARTIFACT ART:s6e12:original-dataset-doc [path=runs/s6e12-attrition/knowledge/original_dataset.md role=ANALYSIS sha256=7ed63a11c7adec3a9cafc623fec23829f6fbcc8c0c260d6412d4827c55f4cbac]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

```text
CHAIN_STATUS: UNSUPPORTED
CHAIN_SOURCE CLM:s6e12:framework-gaps [statement=S6E12 验证暴露 4 个框架缺口：metrics.get_metric 缺 roc_auc；pandas 3 下 dtype=='object' 类别判别失效；AGENTS.md 为旧口径（19 skills / Obsidian 路径）；submit_to_kaggle 依赖 PATH 上的 kaggle 可执行文件]
```

## Contracts

contract_bundle_sha256: 4a46b13ac699b24f41d9dd0f13cbf1d1af0473745d135f959a5cfad99c07a56c

ledger_identity_sha256: 35bd2e11bcc95575a103cb0f602501410286ab9d40a1c51bcb7a5e020afd1d31
