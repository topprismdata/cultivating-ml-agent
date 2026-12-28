# 框架缺口记录（S6E12 首次端到端验证期间实测发现）

> 供 Phase 6（AGENTS.md 重写 / 框架修补）使用。证据：本次 run 的 `scripts/` 与 `outputs/metrics/`。

## G1 — 指标注册表缺少 `roc_auc`

- 位置：`framework/src/utils/metrics.py` `METRIC_REGISTRY`（balanced_accuracy / map@12 / map@k / wmae / rmsle / rmse / mae）
- 现象：`get_metric("roc_auc")` 抛 `KeyError`；S6E12 官方指标正是 ROC AUC（比赛页 Evaluation 页原文）
- 本次绕过：`scripts/run_r01_baseline.py` 直接用 `sklearn.metrics.roc_auc_score`
- 建议修法：注册 `roc_auc`（`y_pred` 为概率、AUC 对排序不敏感），并在 `test_metrics` 中覆盖二分类概率输入

## G2 — pandas 3 字符串 dtype（StringArray）与 `dtype == "object"` 判别

- 现象：pandas 3.1.2 下 6 个类别列（gender/marital_status/education_level/department/job_role/work_mode）是 `str` dtype，`train[c].dtype == "object"` 为 False → EDA 一度把类别列当数值列（`StringArray.mean()` TypeError）
- 本次修法：`pd.api.types.is_numeric_dtype(...)` 判数值列，其余为类别列（`scripts/eda.py`）
- 建议：文档/模板/技能中凡按 `object` 判类别的写法一律改为 `is_numeric_dtype` / `is_string_dtype`（仓库 CI 声明 3.10/3.12，建议把 pandas 3 纳入矩阵或文档说明）

## G3 — AGENTS.md 旧口径（与当前仓库状态不一致）

- `AGENTS.md` 写「19 skills」，`skills/examples/` 实际 63 份；记忆路径为 `~/obsidian/ml-agent-memory/`（Mac 口径），本仓为 `docs/ml-agent-memory/`；仍引用 `/claudeception` 等不存在的命令；无 `kb/` 账本与 ExperimentIR/DecisionTrace 流程
- 本次验证按新链路执行：`ExperimentIR → RUN → RES → Claim(kb_commit) → DecisionTrace`，流程骨架借 AGENTS.md 五段式
- 这些差异即 Phase 6 重写 AGENTS.md 的输入清单

## G4 — 提交封装未用框架函数

- `framework/src/utils/submission.py::submit_to_kaggle` 依赖 `kaggle` 可执行文件在 PATH；本机为 `python -m kaggle`（pip 包、无 `kaggle` script）→ 本次直接用 `python -m kaggle competitions submit`
- 建议：`submit_to_kaggle` 改用 `[sys.executable, "-m", "kaggle", ...]`

## 工作良好、无需改动

- ExperimentIR 契约 0.1.0：六门校验与 `authorize_execution` 顺畅（G1 not_applicable + G2–G6 pass）
- DecisionTrace 链验证与 `save_decision` 追加写入正常；四眼原则（agent 提案 / human 批准）在 `approved` 事件生效
- kb 账本：`kb_commit` 准入（证据边 + ART 可取得性 + sha 校验）、`query support` 的 CHAIN_COMPLETE + CHAIN_NOTE 输出符合设计
