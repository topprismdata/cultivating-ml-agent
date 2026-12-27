# KB Graph

## Entities

| type | count |
|---|---|
| Authority | 0 |
| Claim | 14 |
| Competition | 1 |
| DatasetSnapshot | 2 |
| Decision | 0 |
| EvidenceArtifact | 25 |
| ExperimentPlan | 6 |
| ExperimentRun | 6 |
| FeatureSet | 1 |
| Hypothesis | 4 |
| LeaderboardSnapshot | 2 |
| LearningResource | 2 |
| LiteratureSource | 5 |
| MLTask | 1 |
| MetricDefinition | 2 |
| MetricResult | 12 |
| ModelAsset | 0 |
| PolicyAsset | 0 |
| Scope | 2 |
| Skill | 8 |
| Submission | 4 |
| ValidationProtocol | 3 |

## Relations

| type | count |
|---|---|
| APPLIES_TO | 26 |
| DEPENDS_ON | 21 |
| DERIVED_FROM | 3 |
| EVOLVED_INTO | 0 |
| MEASURED_UNDER | 17 |
| PRODUCES | 22 |
| REFUTES | 1 |
| SUPERSEDES | 0 |
| SUPPORTS | 39 |
| YIELDS_KNOWLEDGE | 3 |

## Sample evidence chains

Showing first 3 of 13 default-visible claims

```text
CHAIN_STATUS: CHAIN_INCOMPLETE
CHAIN_SOURCE CLM:s6e12:capacity-no-gain [statement=s6e12 上'加大模型容量（HGB→LGBM 原生类别、更深更多树）'不改变 CV ROC AUC（0.835241→0.835279，+0.00004 < 折间噪声 0.00047）；信号在 ~0.835 饱和，主导杠杆在特征/生成器痕迹侧——与 L1/L2 文献结论一致]
  <-SUPPORTS-- LIT:s6e12:ajuarez93-writeup [identifier=https://www.ajuarez93.com/competitions/playground-s6e12 verify_state=VERIFIED]
  <-SUPPORTS-- LIT:s6e12:lucasbnas435-repo [identifier=https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition verify_state=VERIFIED]
  <-SUPPORTS-- RES:s6e12:r02-cv [evidence_state=AVAILABLE protocol_ref=VAL:s6e12:cv5-stratified value=0.835279]
  <-PRODUCES-- RUN:s6e12:r02-lgbm [plan_ref=PLAN:s6e12:r02-lgbm run_kind=EXECUTED]
  <-DEPENDS_ON-- MET:s6e12:roc-auc
  <-DEPENDS_ON-- PLAN:s6e12:r02-lgbm
  <-DEPENDS_ON-- VAL:s6e12:cv5-stratified
  ARTIFACT LIT:s6e12:lucasbnas435-repo [identifier=https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition verify_state=VERIFIED]
  ARTIFACT LIT:s6e12:ajuarez93-writeup [identifier=https://www.ajuarez93.com/competitions/playground-s6e12 verify_state=VERIFIED]
```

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

## Contracts

contract_bundle_sha256: 4a46b13ac699b24f41d9dd0f13cbf1d1af0473745d135f959a5cfad99c07a56c

ledger_identity_sha256: e7bdd704cf99fb3d93944986723d751c54e8dea09b14f936c510b2175f20f392
