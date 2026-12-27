# KB Graph

## Entities

| type | count |
|---|---|
| Authority | 0 |
| Claim | 15 |
| Competition | 1 |
| DatasetSnapshot | 2 |
| Decision | 0 |
| EvidenceArtifact | 27 |
| ExperimentPlan | 6 |
| ExperimentRun | 6 |
| FeatureSet | 1 |
| Hypothesis | 4 |
| LeaderboardSnapshot | 2 |
| LearningResource | 2 |
| LiteratureSource | 5 |
| MLTask | 1 |
| MetricDefinition | 2 |
| MetricResult | 13 |
| ModelAsset | 0 |
| PolicyAsset | 0 |
| Scope | 2 |
| Skill | 8 |
| Submission | 5 |
| ValidationProtocol | 3 |

## Relations

| type | count |
|---|---|
| APPLIES_TO | 27 |
| DEPENDS_ON | 21 |
| DERIVED_FROM | 4 |
| EVOLVED_INTO | 0 |
| MEASURED_UNDER | 19 |
| PRODUCES | 22 |
| REFUTES | 1 |
| SUPERSEDES | 0 |
| SUPPORTS | 49 |
| YIELDS_KNOWLEDGE | 3 |

## Sample evidence chains

Showing first 3 of 14 default-visible claims

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:playground:public-lb-leak-band [statement=Kaggle Playground 系合成赛的 public LB 顶部分数段常被 '从公开分数反推 public 标签'的泄漏提交占据（NARWHAL 类）；诚实解的 public 上限显著低于顶部显示分数，private 榜大幅重排。排名目标必须以 private 口径设定，验证一律信 OOF（同折协议）不信 public 名次]
  <-SUPPORTS-- ART:s6e12:lb-snapshot-1227 [path=runs/s6e12-attrition/outputs/lb/playground-series-s6e12-publicleaderboard-2026-12-27T03_23_12.csv role=lb_snapshot_csv sha256=e3c49ce308aac2dd61d5f8c0b8ebc7ac80eccd2a4d2b39ca27037e00b0bd9eda]
  <-SUPPORTS-- LB:s6e12:public-2026-12-27
  <-SUPPORTS-- LIT:s6e12:lucasbnas435-repo [identifier=https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition verify_state=VERIFIED]
  <-SUPPORTS-- RES:s6e12:v1-lb [evidence_state=AVAILABLE protocol_ref=VAL:s6e12:public-lb value=0.83717]
  ARTIFACT LIT:s6e12:lucasbnas435-repo [identifier=https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition verify_state=VERIFIED]
  ARTIFACT ART:s6e12:lb-snapshot-1227 [path=runs/s6e12-attrition/outputs/lb/playground-series-s6e12-publicleaderboard-2026-12-27T03_23_12.csv role=lb_snapshot_csv sha256=e3c49ce308aac2dd61d5f8c0b8ebc7ac80eccd2a4d2b39ca27037e00b0bd9eda]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:s6e12:capacity-no-gain [statement=s6e12 上'加大模型容量（HGB→LGBM 原生类别、更深更多树）'不改变 CV ROC AUC（0.835241→0.835279，+0.00004 < 折间噪声 0.00047）；信号在 ~0.835 饱和，主导杠杆在特征/生成器痕迹侧——与 L1/L2 文献结论一致]
  <-SUPPORTS-- ART:s6e12:metrics-r02 [path=runs/s6e12-attrition/outputs/metrics/metrics_R02_lgbm.json role=metric_json sha256=7138d11e178f366fb52e228d1f7cda0fbcd10012345d594898f4f39a38d3fe3a]
  <-SUPPORTS-- LIT:s6e12:ajuarez93-writeup [identifier=https://www.ajuarez93.com/competitions/playground-s6e12 verify_state=VERIFIED]
  <-SUPPORTS-- LIT:s6e12:lucasbnas435-repo [identifier=https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition verify_state=VERIFIED]
  <-SUPPORTS-- RES:s6e12:r02-cv [evidence_state=AVAILABLE protocol_ref=VAL:s6e12:cv5-stratified value=0.835279]
  <-PRODUCES-- RUN:s6e12:r02-lgbm [plan_ref=PLAN:s6e12:r02-lgbm run_kind=EXECUTED]
  <-DEPENDS_ON-- MET:s6e12:roc-auc
  <-DEPENDS_ON-- PLAN:s6e12:r02-lgbm
  <-DEPENDS_ON-- VAL:s6e12:cv5-stratified
  ARTIFACT LIT:s6e12:lucasbnas435-repo [identifier=https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition verify_state=VERIFIED]
  ARTIFACT LIT:s6e12:ajuarez93-writeup [identifier=https://www.ajuarez93.com/competitions/playground-s6e12 verify_state=VERIFIED]
  ARTIFACT ART:s6e12:metrics-r02 [path=runs/s6e12-attrition/outputs/metrics/metrics_R02_lgbm.json role=metric_json sha256=7138d11e178f366fb52e228d1f7cda0fbcd10012345d594898f4f39a38d3fe3a]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:s6e12:dataset-properties [statement=S6E12 数据性质：target attrition 为 'Yes'/'No' 字符串（正例率 0.1779）；pandas 3 下 6 个类别列为 str dtype（非 object）；无缺失、无重复 id、train/test id 无重叠；21 数值 + 6 类别特征]
  <-SUPPORTS-- ART:s6e12:eda-report [path=runs/s6e12-attrition/outputs/metrics/eda_report.json role=ANALYSIS sha256=8d14187591ab83cbb988df4f7a7404fc31a3232b1a1b9ceac4aa804c0159ed1b]
  ARTIFACT ART:s6e12:eda-report [path=runs/s6e12-attrition/outputs/metrics/eda_report.json role=ANALYSIS sha256=8d14187591ab83cbb988df4f7a7404fc31a3232b1a1b9ceac4aa804c0159ed1b]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

## Contracts

contract_bundle_sha256: 0b085204b010fec7654b481dd112a6866722affa059ae53757236b7ebd581b93

ledger_identity_sha256: 3b569aadf21ff29367bae6122c6f963d9d08bea0eae246657e84b074d891c350
