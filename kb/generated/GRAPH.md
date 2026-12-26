# KB Graph

## Entities

| type | count |
|---|---|
| Authority | 0 |
| Claim | 2 |
| Competition | 0 |
| DatasetSnapshot | 0 |
| Decision | 0 |
| EvidenceArtifact | 1 |
| ExperimentPlan | 1 |
| ExperimentRun | 1 |
| FeatureSet | 0 |
| Hypothesis | 0 |
| LeaderboardSnapshot | 0 |
| LearningResource | 0 |
| LiteratureSource | 0 |
| MLTask | 0 |
| MetricDefinition | 1 |
| MetricResult | 3 |
| ModelAsset | 0 |
| PolicyAsset | 0 |
| Scope | 1 |
| Skill | 0 |
| Submission | 0 |
| ValidationProtocol | 1 |

## Relations

| type | count |
|---|---|
| APPLIES_TO | 1 |
| DEPENDS_ON | 1 |
| DERIVED_FROM | 0 |
| EVOLVED_INTO | 0 |
| MEASURED_UNDER | 0 |
| PRODUCES | 1 |
| REFUTES | 1 |
| SUPERSEDES | 0 |
| SUPPORTS | 3 |
| YIELDS_KNOWLEDGE | 0 |

## Sample evidence chains

Showing first 3 of 1 default-visible claims

```text
CHAIN_STATUS: CHAIN_COMPLETE
CHAIN_SOURCE CLM:store-sales:ffill-fix [statement=v1→v3 ffill 修复使 Public LB 从 2.67192 改善至 1.90248（-0.77）]
  <-SUPPORTS-- ART:store-sales:lesson-doc [path=docs/ml-agent-memory/lessons/store-sales-ffill-fix.md role=LESSON_DOC sha256=c123155c09e2c36302204ce0c3c526d4ae8883038d8923abe81b117a982a4815]
  <-SUPPORTS-- RES:store-sales:v1 [evidence_state=AVAILABLE protocol_ref=VAL:store-sales:public-lb value=2.67192]
  <-SUPPORTS-- RES:store-sales:v3 [evidence_state=AVAILABLE protocol_ref=VAL:store-sales:public-lb value=1.90248]
  <-PRODUCES-- RUN:store-sales:v3 [plan_ref=PLAN:store-sales:v3 run_kind=RECONSTRUCTED]
  <-DEPENDS_ON-- PLAN:store-sales:v3
  ARTIFACT ART:store-sales:lesson-doc [path=docs/ml-agent-memory/lessons/store-sales-ffill-fix.md role=LESSON_DOC sha256=c123155c09e2c36302204ce0c3c526d4ae8883038d8923abe81b117a982a4815]
CHAIN_NOTE: 结构完整到达证据工件（sha256 引用）；不代表工件内容已独立核验
```

## Contracts

contract_bundle_sha256: 426b3ed6b26cf1d22ccb42fbdb75a48d0006e270ec2e4e19332b7f5005ece8c3

ledger_identity_sha256: d0154dce0ccdddc0150b2215ffdba5ce141674d83f2eb317966c97d23c972c77
