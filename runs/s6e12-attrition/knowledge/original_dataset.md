# S6E12 外部原始数据集资料（verbatim notes）

来源：Kaggle Playground S6E12 比赛页 `data-description` 页原文（`kaggle competitions pages -c playground-series-s6e12 --page-name data-description`，captured 2026-12-26）。

> The dataset for this competition (both train and test) was inspired by the
> [Employee Attrition & HR Analytics 2026 Dataset](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026).
> Feature distributions are close to, but not exactly the same, as the original.
>
> ## Files
> * **train.csv** - the training set, with `attrition` as target
> * **test.csv** - the test set, used to predict the probability for `attrition`. The goal is not to predict Yes/No, but continuous values [0-1].
> * **sample_submission.csv** - a sample submission file in the correct format

## 数据集元信息（kaggle datasets files/list，captured 2026-12-26）

- ref: `uditjain13/employee-attrition-and-hr-analytics-2026`
- title: Employee Attrition & HR Analytics 2026
- size: 186,106 bytes（压缩），文件 `employee_attrition_hr_2026.csv`（715,918 bytes），lastUpdated 2026-07-16
- downloads 3,192 / votes 51 / usabilityRating 1.0
- 尚未下载；作为外部数据融合候选假设（`CLM:s6e12:external-origin`）的来源指针。

## 用法约束

- 原始数据集规模远小于竞赛数据（715KB vs train 101MB），仅可作为额外样本/特征先验源；
- 竞赛数据与原始数据分布"接近但不完全相同" → 外部数据直接用全量融合可能引入分布偏移，需先做对立验证/小比例混合实验确认。
