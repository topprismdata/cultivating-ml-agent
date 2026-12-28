# S6E12 外部文献与社区解法笔记（R9 外部建议政策：原文先行入库）

captured: 2026-12-26，web_search + 两个一手来源全文抓取。所有来源 URL 见各条目。本文件为 LiteratureSource 实体的摘录载体（ART 冻结）。

## L1 — ajuarez93 完整解法 writeup（LB 0.83805）

URL: https://www.ajuarez93.com/competitions/playground-s6e12 （全文已抓取，captured 2026-12-26）

关键事实（原文摘录）：
- 划分与本项目完全相同：`StratifiedKFold(5, shuffle=True, random_state=42)`，OOF 数字可直接对齐。
- LB−OOF gap 恒定：v1 +0.0016（0.83511→0.83669），v3 +0.0016（0.83628→0.83791），v4 +0.0017（0.83638→0.83805）。
- v3 四要素：(a) 每列精确值 frequency 特征（train+test 合并计数）；(b) 11 个小数列的整数部分+首位小数、monthly_income 的百位+末两位数字特征；(c) 29 个低基数列 + 3 个组合（job_role×department, job_role×job_level, work_mode×department）的嵌套 OOF target encoding，平滑 m=20：`TE(k) = (sum_y + m*prior)/(count + m)`，外层验证行只用外折训练行编码，训练行用内层 5 折编码；(d) 对 logit(TE) 标准化后拟合 logistic regression，其 logit 作为 LGBM 的 init_score 起点（6 叶、lr 0.03），另有 XGB depth 3；三者 logit 空间网格混合，权重 (0, 0.4, 0.6)。
- v4：更小树（LGBM 4 叶×3 seeds、XGB depth 2×3 seeds）+ per-value GAM（每列值一个 logit 权重的 L2 逻辑回归稀疏 one-hot）+ 嵌套 LR 堆叠（C=0.01）→ nested OOF 0.83638。
- 无效做法：ratio 特征（income/tenure 等 8 个）使 LGBM OOF 0.83425（低于 raw baseline）；深树无效；CatBoost depth 7 每折约 40 分钟被放弃。
- 定性结论："this synthetic, nearly additive dataset, ratio features and deeper trees do not help; features that expose how the data was generated, plus small trees on top of a linear start, do"。数字/频率特征是对合成生成器痕迹的利用，不是关于员工流失的真实规律。
- 生成器痕迹：某些精确数值出现频率异常高；小数字段自带结构。

## L2 — Lucasbnas435 实验账本（含公开 OOF bank 路线，LB 0.83956）

URL: https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition （README 全文已抓取，captured 2026-12-26）

关键事实（原文摘录）：
- 同一 5 折；"training folds also include the original dataset rows with weight 3"（除注明外）。
- 实验表（CV / Public LB）：
  - 02 LGBM raw：0.83511 / 0.83671
  - 03 +original rows（权重 1/3/5 择优，original-data TE）：0.83525 / —（"The original dataset adds little (+0.00014)"）
  - 05 LGBM Optuna lr0.03 3 seeds：0.83634 / 0.83757
  - 06 XGB Optuna lr0.03 2 seeds：0.83627 / 0.83744
  - 07 CatBoost d6 lr0.06：0.83580 / 0.83688
  - 08 Spline LR：0.83214 / 0.83343
  - 09 LR stacking（honest CV）：0.83644 / 0.83753
  - 10 value-level nested TE：LGBM 3 leaves 0.83651；XGB d2 0.83656；GLM-start LGBM **0.83670 / 0.83826**
  - 11 bank stack（393 成员公开 super-bank）：0.83785 / 0.83878；bank+自己 8 模型：0.83783（"Our models add nothing to a stack of the 393 public bank members (−0.00002)"）
  - 12/14/16 与公开 submission 文件 rank blend：**0.83953–0.83956**
  - 13 459 成员栈：0.83797 / 0.83874
- Findings 摘录："The signal is mostly additive: Optuna picked depth-3 trees with strong regularization, and no engineered feature block improved CV"；"Models are highly correlated (rank correlation ≥ 0.985)，so the ensemble gain over the best single model is small (+0.0001)"；"The generator writes numbers as text tokens: attrition jumps at exact values (a staircase at each integer of the 1-10 scores). Nested target encoding of every exact value plus 3-4 leaf trees beats every earlier model"；LR 栈优于 LGBM 栈（−0.00034）；非负权重约束损失 0.00028（负权重成员承载对比信号）。
- 公开资产：
  - OOF super-bank（393 成员）：`kaggle datasets download dariushafshar/s6e12-oof-super-bank`
  - 其它 bank：next2060/s6e12-oof-judge, superduperspacezebra/s6e12-giraffe-pure-oof-bank, lucifer19/golden-signal-s6e12-members, goodpjw2008/s6e12-attrition-series-artifacts, amanatar/s6e12-5fold-canonical-oof-bank, noir1112/s6e12-attrition-oof-and-test-prediction-bank
  - 公开 partner 文件（honest）：goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83956；malyshevdanil/s6e12-risk-conditional-attrition-ensemble（0.83953）
  - 故意不用：NARWHAL（0.84165）等"从数百个公开分数反推 public-split 标签"的泄漏文件，private 不会迁移。
- 环境注：lightgbm 4.6.0（4.7.0 Windows 崩溃）。

## L3 — 公开 OOF bank 数字（noir1112 数据集页）

URL: https://www.kaggle.com/datasets/noir1112/s6e12-attrition-oof-and-test-prediction-bank （搜索摘要，captured 2026-12-26）
- LightGBM OOF 0.83569 / LB 0.83717；CatBoost OOF 0.83584；50/50 rank blend OOF 0.83611 / LB 0.83737。

## L4 — day-one 讨论帖（原始 5k 行数据、往届 AUC 赛、流失研究）

URL: https://www.kaggle.com/competitions/playground-series-s6e12/discussion/763600 （搜索摘要，captured 2026-12-26）
- 指向原始 Employee Attrition & HR Analytics 2026 数据集（约 5k 行）、往届 AUC 比赛、attrition 研究综述。

## L5 — TabPFN day-by-day 讨论帖

URL: https://www.kaggle.com/competitions/playground-series-s6e12/discussion/764737 （搜索摘要，captured 2026-12-26）
- TabPFN-4 baseline（20 万行子样本，3-fold）：CV 0.834162；帖内有逐步提升表。

## 对本项目 top-5% 的推论（供 HYP 引用，待实验证伪）

1. R03 最高优先杠杆 = value-level 嵌套 TE + frequency/digit 特征 + GLM-start 浅树（两源一致，预期 OOF 0.8363–0.8367，LB≈OOF+0.0016）。
2. 集成增益小（模型相关性 ≥0.985），多家族混合只值 +0.0001~0.0002；真正的分层杠杆是 bank stack（+0.0012）与 public partner blend（+0.0008）。
3. original dataset 权重 3 仅 +0.00014，优先级低。
4. ratio/interaction 特征在本数据集无效（两源一致证伪）。
5. top-5% 门槛参考：公开 honest 路线 ~0.8395（Lucas 14/16），纯自研 honest 上限 ~0.8383；top 公开分 0.8416+（含泄漏文件，不采用）。
