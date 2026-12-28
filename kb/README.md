# KB — 可审计知识账本

机器账本：`kb/data/*.jsonl`（7 文件，ontology 驱动）。合同：`kb/ontology/`（本体/状态词表/内核契约/信念权重/F2-R 协议）。

## 查询

```bash
python scripts/kb/query.py support <CLM_ID>   # 结论 → 证据 → 工件（sha256）；首行 CHAIN_STATUS
python scripts/kb/query.py claim <ID> [--history]
python scripts/kb/query.py claims              # 当前有效主张（默认视图 = ACTIVE 且未被 REFUTED）
python scripts/kb/query.py claims --unsupported  # 证据链未到达工件的主张
python scripts/kb/validate.py                  # 0 HARD 为绿线
python scripts/kb/build.py --write             # 重建 kb/generated/ 视图
```

## 纪律

- 推翻而非删除：REFUTES/SUPERSEDES 边 + 历史保留；query 默认只回 ACTIVE 且非 REFUTED。
- ACTIVE ≠ VERIFIED：support_state 与 belief 标记必须一起看；`CHAIN_COMPLETE` 只表示证据链结构完整到达工件，不代表工件内容已独立核验。
- 写入只走 `scripts/kb/kb_commit.py`（乐观锁 + 证据准入 + 全图校验 + 事务标记/恢复）；禁止手改 jsonl。中断后下一次 `load` 自动恢复（内容 identity 判定）；死进程留下的 `.lock` 会被安全回收。
- 证据准入：→SUPPORTED / →REFUTED 需 ≥1 条合格证据边（MetricResult AVAILABLE / EvidenceArtifact 可取得且 sha256 一致 / LiteratureSource VERIFIED / LeaderboardSnapshot / Submission）；→VERIFIED 在 P1 锁定。
- ART 不可变：内容变化 = 新 ART ID；`recoverable_from=git` 必须绑 40 位 `revision`，validate 校验 `git show revision:path` 的 sha256。
- 持久化保证范围：进程崩溃=保证（原子文件操作+标记恢复）；断电=不保证（P1 无 fsync 合同，事后用 `ledger_identity_sha`+validate 检查）。
- not_established 清单：P2 `sop-package/manifest` 落地前见 spec §7.1。
- 只读视图：`kb/generated/GRAPH.md`（含 `contract_bundle_sha256` 与截断披露）、`kb/generated/GROWTH.md`。

## 计划与进度

- spec：`docs/superpowers/specs/2026-12-26-auditable-kb-upgrade-design.md`
- 计划：`docs/superpowers/plans/2026-12-26-auditable-kb-phase1.md`（P−1/P0/P1）
