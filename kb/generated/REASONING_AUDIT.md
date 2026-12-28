# Reasoning Audit (auto-generated)

claims: 20; entities: 139; relations: 194

| claim | lifecycle | support | epistemic | chain | evidence (group) | refuting (group) | flags |
|---|---|---|---|---|---|---|---|
| CLM:playground:falsification-first | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:falsification-protocol[-]; ART:s6e12:metrics-r02[-]; ART:s6e12:metrics-r06b[-]; ART:s6e12:metrics-r07[-]; ART:s6e12:partner-good-kernel-log[-]; ART:s6e12:r06-experiments-log[-]; ART:s6e12:r06-prereg[-]; ART:s6e12:r07-prereg[-]; ART:s6e12:r07r08-experiments-log[-]; RES:s6e12:r02-cv[-]; RES:s6e12:r05-lb[-] | - | ok |
| CLM:playground:public-lb-leak-band | ACTIVE | SUPPORTED | CROSS_MODEL_CHALLENGED | CHAIN_COMPLETE | ART:s6e12:lb-snapshot-1227[-]; LB:s6e12:public-2026-12-27[-]; LIT:s6e12:lucasbnas435-repo[public-s6e12-community]; RES:s6e12:v1-lb[-] | - | ok |
| CLM:s6e12:capacity-no-gain | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:metrics-r02[-]; LIT:s6e12:ajuarez93-writeup[public-s6e12-community]; LIT:s6e12:lucasbnas435-repo[public-s6e12-community]; RES:s6e12:r02-cv[-] | - | ok |
| CLM:s6e12:dataset-properties | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:eda-report[-] | - | ok |
| CLM:s6e12:external-origin | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:original-dataset-doc[-] | - | ok |
| CLM:s6e12:final-select-clean | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:sub-r08-insurance[-] | - | ok |
| CLM:s6e12:framework-gaps | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:framework-gaps[-] | - | ok |
| CLM:s6e12:honest-convergence-wall | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:r08-probe-bank3[-]; ART:s6e12:r08-probe-giraffe[-]; RES:s6e12:r06-self-stack[-]; RES:s6e12:r07-aug-w1[-] | - | ok |
| CLM:s6e12:original-aug-wash | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:metrics-r07[-]; ART:s6e12:r07-oof[-]; RES:s6e12:r07-aug-w1[-] | - | ok |
| CLM:s6e12:partner-files-leak | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:lb-snapshot-1227[-]; ART:s6e12:partner-good-kernel-log[-]; ART:s6e12:r05-2partner-only[-]; LB:s6e12:public-2026-12-27[-]; LIT:s6e12:lucasbnas435-repo[public-s6e12-community] | - | ok |
| CLM:s6e12:r01-baseline | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:lb-receipt-r01[-]; ART:s6e12:metrics-r01[-]; RES:s6e12:r01-cv[-]; RES:s6e12:r01-lb[-] | - | ok |
| CLM:s6e12:r02-lgbm | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:metrics-r02[-]; RES:s6e12:r02-cv[-] | - | ok |
| CLM:s6e12:r03-te-glm | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:lb-receipt-r03[-]; ART:s6e12:metrics-r03[-]; ART:s6e12:sub-r03[-]; RES:s6e12:r03-cv[-]; RES:s6e12:r03-lb[-] | - | ok |
| CLM:s6e12:r04-bank-stack | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:lb-receipt-r04[-]; ART:s6e12:metrics-r04[-]; ART:s6e12:partner-good-final[-]; ART:s6e12:partner-malyshev[-]; ART:s6e12:sub-r04-blend[-]; ART:s6e12:sub-r04-stack[-]; LB:s6e12:public-2026-12-26[-]; RES:s6e12:r04-lb-blend[-]; RES:s6e12:r04-lb-stack[-]; RES:s6e12:r04-stack-cv[-] | - | LB_RANK_EVIDENCE(R10: not model-quality evidence) |
| CLM:s6e12:r05-partner-blend | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:lb-receipt-r05[-]; ART:s6e12:sub-r05-good-w25[-]; LB:s6e12:public-2026-12-27[-]; RES:s6e12:r05-lb[-] | - | LB_RANK_EVIDENCE(R10: not model-quality evidence) |
| CLM:s6e12:self-family-redundant | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:blend-grid-ext-r06[-]; ART:s6e12:metrics-r06b[-]; ART:s6e12:r06-oof[-]; RES:s6e12:r06-self-stack[-] | - | ok |
| CLM:s6e12:signal-features | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:s6e12:eda-signal[-] | - | ok |
| CLM:s6e12:value-te-works | ACTIVE | SUPPORTED | CROSS_MODEL_CHALLENGED | CHAIN_COMPLETE | ART:s6e12:metrics-r03[-]; LIT:s6e12:ajuarez93-writeup[public-s6e12-community]; LIT:s6e12:lucasbnas435-repo[public-s6e12-community]; RES:s6e12:r03-cv[-]; RES:s6e12:r06-self-stack[-] | - | ok |
| CLM:store-sales:ffill-fix | ACTIVE | SUPPORTED | SELF_REVIEWED | CHAIN_COMPLETE | ART:store-sales:lesson-doc[-]; RES:store-sales:v1[-]; RES:store-sales:v3[-] | - | ok |
| CLM:store-sales:zero-fill | RETRACTED | REFUTED | SELF_REVIEWED | UNSUPPORTED | - | RES:store-sales:v2[-] | ok |

## Circular SUPPORTS (claim subgraph)

- none

total flags: 2
