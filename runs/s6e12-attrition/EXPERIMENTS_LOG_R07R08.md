# S6E12 实验日志（续）— R07/R08

> EXPERIMENTS_LOG.md 已冻结为 R06 快照（ART:s6e12:r06-experiments-log）；本文件承接 R07+。
> 教训（第 4 次冻结陷阱）：**运行日志永不冻结**——ART 只冻结快照型文档；日志条目以账本 tx 为准。

## R07 — 原始数据增广（2026-12-27，预注册 ART:s6e12:r07-prereg）

- 数据：Kaggle uditjain13/employee-attrition-and-hr-analytics-2026（5000 行真实分布，
  28 特征列同名同编码，0 nulls，与 train 0 行重复 → ART:s6e12:orig-hr-2026 冻结）
- 结果：**H-a 证伪**——w=1 OOF 0.835300（+0.0000 vs R02）、w=5 0.835175（−0.0001）；
  H-b 同败：rho(self,bank)=0.9918（预测 <0.996）
- 负知识：S6E5 的 +0.007 增广锚点**不迁移**——增广杠杆依赖"合成保真度不足"前提，
  S6E12 合成器（699,689 行）已密集覆盖真实分布，前提不成立杠杆即消失
  （CLM:s6e12:original-aug-wash）
- 无害（未破 kill 下限 0.834279）；无提交消耗

## R08 — 跨 bank 去相关探针 → 收敛墙定理（2026-12-27）

- 探针对象：GIRAFFE 84 项 bank（CC0，zero-leakage nested）+ georgymamarin 16 模型 bank
  （transformer/RealMLP/EBM/XGB）+ stack133（public 0.83884 / CV 0.837435）
- 修正记录：首次探针把 logit npy 当概率再变换 → ρ=0.49 假象（本会话第三次同类错误）；
  修正后 ρ=0.9925–0.9986（GIRAFFE）/ 0.9926–0.9967（bank3 16/16 列）
- **墙定理（CLM:s6e12:honest-convergence-wall）**：四独立来源全部 ρ≥0.9918，
  交叉混合增益 ≤ +0.00001；OOF 墙 ≈0.8378–0.8379；诚实 LB 墙 ≈0.8388–0.8389
  （社区最优 133/136/144 栈 0.83881–0.83886）；墙外 public 全为泄漏带
- georgymamarin 外部一致证据：大栈间 CV↔public 秩相关 0.07，CV 增益不迁移
  （CV +0.0002~0.00037 → board −0.00005~+0.00002）
- 战役结论：bank 栈（LB 0.83880）= 墙上位置；继续诚实优化期望收益 ≈ 0
