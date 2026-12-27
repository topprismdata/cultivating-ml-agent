# S6E12 — Predicting Employee Attrition（框架验证 run）

Kaggle Playground Series S6E12，截止 **2026-12-31 23:59 UTC**；指标 **ROC AUC**；目标 `attrition`（Yes=1，正例率 17.79%）。
本目录是 **cultivating-ml-agent 框架的首次端到端验证**：ExperimentIR → RUN → RES(CV/LB) → Claim（kb 账本）→ DecisionTrace。

## 数据（`data/raw/`，gitignored）

- train.csv 699,689 × 29（21 数值 + 6 类别 + id + attrition）
- test.csv 299,867 × 28；sample_submission.csv 299,867（常数 0.177918）
- 无缺失；无重复 id；train/test id 无重叠；类别基数 3–25
- 下载：`python -m kaggle competitions download -c playground-series-s6e12 -p data/raw`

## 结果

| 运行 | CV ROC AUC (5 折分层 s42) | public LB | LB−CV | 备注 |
|---|---|---|---|---|
| R01_baseline | **0.835241 ± 0.000456**（OOF 0.835234） | **0.83676** | +0.00152 | HGB 原始特征（68 维 one-hot） |

模型：`HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, early_stopping=False, random_state=42)`，5 折 `StratifiedKFold(shuffle=True, random_state=42)`，test 概率为 5 折均值。evaluation_gate 通过（baseline 0.5）。
提交：ref `60503667`（`submission_r01_baseline.csv`）；当日额度剩 3/10。
已知先前提交：`60472702` v1 4model rank-blend CV 0.83597 / LB 0.83717（来源：提交记录，未纳入本次对比）。

## 复现

```bash
# repo root = C:/Users/ghb/cultivating-ml-agent
python runs/s6e12-attrition/scripts/eda.py
python runs/s6e12-attrition/scripts/build_r01_ir.py      # ExperimentIR + 六门校验（内容哈希 750a8220…）
python runs/s6e12-attrition/scripts/run_r01_baseline.py  # ~153s；产出 outputs/{submissions,oof,metrics}
python -m kaggle competitions submit -c playground-series-s6e12 \
  -f runs/s6e12-attrition/outputs/submissions/submission_r01_baseline.csv -m "R01 baseline HGB raw features CV 0.8352"
python runs/s6e12-attrition/scripts/record_kb.py         # kb 账本登记（CLM:s6e12:r01-baseline, CHAIN_COMPLETE）
python runs/s6e12-attrition/scripts/record_decision.py   # DecisionTrace dt-a9510f1fe9b2 (evaluated)
```

## 产物索引

- `config.yaml` — 竞赛配置（框架 CompetitionConfig）
- `scripts/eda.py` → `outputs/metrics/eda_report.json`
- `scripts/build_r01_ir.py` → `ir/exp-r01-baseline.json`（content_hash 750a8220…，六门：G1 n/a，G2–G6 pass）
- `scripts/run_r01_baseline.py` → `outputs/metrics/metrics_R01_baseline.json`、`outputs/oof/oof_R01_baseline.csv`、`outputs/submissions/submission_r01_baseline.csv`
- `outputs/metrics/lb_r01_receipt.json` — Kaggle 提交回执快照（ref 60503667 / publicScore 0.83676）
- `decisions/dt-a9510f1fe9b2.jsonl` — DecisionTrace 事件链（proposed→approved→executed→evaluated）
- kb 账本：`CLM:s6e12:r01-baseline`（SUPPORTED，CHAIN_COMPLETE；`python scripts/kb/query.py support CLM:s6e12:r01-baseline`）
- `scripts/record_kb_gaps.py` → `CLM:s6e12:dataset-properties`（SUPPORTED by eda ART）、`CLM:s6e12:framework-gaps`（UNSUPPORTED，`query claims --unsupported` 可见）
- `FRAMEWORK_GAPS.md` — 验证期发现的框架缺口（G1 metrics 缺 roc_auc / G2 pandas 3 str dtype / G3 AGENTS.md 旧口径 / G4 submit 封装依赖 PATH kaggle）→ Phase 6 输入
  - **处置约定**：该文件已被 `ART:s6e12:framework-gaps` 冻结（sha256 入账），**不要原地修改**（改动会触发 validate HARD `ART_SHA_MISMATCH`；P1 无 ART 的 SUPERSEDES 边，旧 ART 仍按原 sha 校验）。缺口修复状态记录到 `docs/ml-agent-memory/competitions/s6e12.md`；需要新快照时新建文件（如 `FRAMEWORK_GAPS_r2.md`）并用 `kb_commit` 注册**新** ART ID，旧 ART 与其文件保持不动。

## P1 账本已知限制（P2 合同变更时修复）

- `SUB.prediction_artifact_ref` 在 P1 提交后字段冻结，R03/R04 的 SUB 行指向 metrics ART；
  预测文件本体已注册为 `ART:s6e12:sub-r03` / `sub-r04-stack` / `sub-r04-blend`（SUPPORTS 边连到各自 CLM）。
- `LRN:s6e12:oof-super-bank.verbatim_path` 指向摘录文件而非逐字捕获（`data/oof_bank/members.csv`，
  sha 冻结为 `ART:s6e12:bank-manifest`）。
- `CLM:s6e12:value-te-works` 保持 `SUPPORTED`：P1 锁死 `VERIFIED`（须独立复现）；本仓 R03 复现
  已通过 `CLM:s6e12:r03-te-glm DERIVED_FROM CLM:s6e12:value-te-works` 记录。
  `epistemic_status=INDEPENDENTLY_VERIFIED` 升级属 P2 合同变更。
- 时间戳口径：`SUB:s6e12:r03/r04*.submitted_at` 误贴了本地钟（UTC+8）加 Z 后缀
  （如 r03 的 "23:00:50Z" 实为 15:00:50Z；LB CSV 文件名里的 15:31:16Z 才是正确口径）。
  P1 字段冻结无法就地更正；此后所有 receipt/实体时间戳一律由
  `scripts/kbtime.py::utcnow_iso()` 生成，禁止手抄本地钟。

## Partner 文件核验（kernel log，2026-12-26）

- goodpjw2008 part-4：LB 0.83956 属 `submission.csv`（log 原话 "final file -> submission.csv"）；
  `submission_stack_p4.csv` 从未单独提交——R04 blend 误用了它（只 +0.00002）。
- malyshevdanil：`submission.csv`（LB 0.83953，见 LIT:lucas 12_public_blend）。
- 次日计划：partner 为主混合（0.75 partner + 0.25 栈）、双 partner 平均、自研栈差异化
  （R03 家族多种子 + 自建 value-TE 嵌套栈）。

## 下一步（R05+ 候选）

- 与已有 v1 4model rank-blend（CV 0.83597 / LB 0.83717）对齐口径；LB−CV 仅 +0.0015 → 后续改动需超过 ~0.001 才可信
- 特征工程：类别 target/pairwise encoding、数值交互；GBDT 多模型（LightGBM/XGBoost 未安装，需先装）
- 提交额度：今日剩 3/10（playground max 10/day）

## R06 结果摘要（2026-12-27，预注册 ART:s6e12:r06-prereg）

- 训练：3 seeds × (lr-GLM-start / lgb / xgb / cb)，50 分钟，成员 OOF 全部健康（lgb 0.8363 / cb 0.8361 / xgb 0.8359，seed std <0.00002 → H-a 通过）
- 协议战果：H-c kill 在提交前拦截 self_stack 聚合 bug（logit 双重变换，OOF 0.643）；修复后 self_stack OOF 0.8366
- H-b 证伪：ρ(self-stack, bank-stack)=0.9960 > 0.995（logit 空间）——seed/模型抖动不产生去相关；blend 分支按 prereg 不执行，任何 (1-w)·self 混入只降分
- 结论：bank 栈（LB 0.83880）仍为唯一诚实提交候选；下一步去相关杠杆=原始数据增广（R07），非模型抖动
- 修复记录：oof_R04_stack 的 stack 列为 logit（min −8.4 / 636K 负值），下游一律按 logit 处理（repair_r06_aggregation.py 已冻结 ART:s6e12:repair-r06-script）
- 无提交消耗（今日额度 9/10 保留）

## 证伪优先协议（falsification-first，CLM:playground:falsification-first 的操作化）

每轮实验（Rxx）立项时必须预注册三件套，缺一不立项：
1. **预测**：预期方向与机制（哪个假设成立）
2. **幅度**：预期量级（如 +0.005~0.010 OOF）；无幅度则不可证伪
3. **Kill criteria**：实测落在什么区间即假设死亡（如实测 <+0.001 → 假设拒绝，如实入账）

三个 tripwire（越线即停，先查错再前进）：
- **泄漏 tripwire**：blend LB 跳变超过 max(组分量级) 合理范围（rank-blend 对强相关文件通常 ≤ +0.0005）→ 组件含 public-probe 嫌疑，立即核验来源队伍分数漂移与 kernel 更新时间（R05 范本）
- **管线 tripwire**：OOF-LB gap > 0.002 → 疑似预处理泄漏/折不一致，暂停提分
- **立项 tripwire**：无预注册假设的"跑一遍看看"不立项（会产生不可证伪的噪声记录）

负知识一等公民：假设被拒、泄漏检出、gap 越界全部 kb_commit 入账（REFUTES/SUPPORTED + note），拒绝即产出。
