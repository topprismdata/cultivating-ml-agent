# S6E12 五轮自审记录（2026-12-27）

> 本文件按账本纪律**故意不冻结**（运行日志豁免 ART）。每轮：发现 → 处置 → 遗留。

## R1 证据链完整性
- 发现：validate `OK 141 entities 195 relations` HARD=0；audit 20 claims / 2 flags（刻意 R10）；
  4 条 DecisionTrace 哈希链 verify PASS。
- 处置：无需修复。
- 遗留：无。

## R2 提交卫生与 final select
- 发现：7 次提交全量对账（2 泄漏/污染：60533344、60506364）；默认自动选会锁 R05（0.84479）
  + R04-partner（0.83882）——已在浏览器手动锁定干净两席并 reload 验证 + 截图；
  账本增量未提交。
- 处置：final select = 60506350（bank 栈 0.83880）+ 60537550（bank×giraffe 0.83882，新提交）；
  `CLM:s6e12:final-select-clean` 入账；账本已提交（412f918）。
- 遗留：API 不暴露 finalSelected 字段——UI reload 是唯一核验通道（已做）。

## R3 账本完整性
- 发现：RUN×8 全有 PLAN+RES；但 SUB 对账 6/7——R01（60503667）实体缺失；
  5 条早期 SUB 无 `kaggle_ref`/`public_score` 字段（早期 schema）。
- 处置：`SUB:s6e12:r01-baseline` 回填（ART:s6e12:sub-r01 + 全字段，作为回填范式）；
  缺口与 ref 映射记入 `docs/ml-agent-memory/competitions/s6e12.md`（账本不可变，P1 无法补字段）。
- 遗留：旧 SUB 字段缺口留档（P2：考虑 ledger 回填合同）。

## R4 主张诚实性
- 发现：墙定理 CHAIN_COMPLETE（4 证据边齐）；泄漏主张 limitations 如实（"推断…private 将自行验证"）；
  无遗留 UNSUPPORTED。
- 处置：无需修复。
- 遗留：无。

## R5 运营风险
- 发现：**main 领先 origin/main 45 commits（全部战役记录只在本地）——最大数据丢失敞口**；
  final deadline 2026-12-31 23:59 UTC（余 4 天）；final select 已锁定，无需再提交；
  private 结算后需回填墙定理最终裁决。
- 处置：push 决策权在用户（本报告显著列出）；结算动作已写为日历项（s6e12.md）。
- 遗留：push / 备份待用户拍板；P2 积压新增项见 s6e12.md。

## P2 积压补充（自审新发现）
- txid 字符集守卫（已 P1 修复 + 合同冻结）✅
- 旧 SUB 字段回填合同（ledger 不可变性 vs 数据质量）
- logit/proba 学科：npy 值域检查应成为 load_bank/load 工具的标准断言（本次三次踩坑）
- EXPERIMENTS_LOG 类运行日志的 ART 冻结禁令 → 待进 Phase 2 合同（`ART 只钉快照`条款）
