# R07 预注册：原始数据增广（original-data augmentation）

预注册时间：2026-12-27。落盘即冻结（ART），此后假设不可改。

## 数据
- 源：Kaggle `uditjain13/employee-attrition-and-hr-analytics-2026`（5000 行，28 特征列与
  S6E12 train 同名同编码，attrition Yes/No，0 nulls，与 train 0 行重复）→ `data/original/`
- S6E12 train 为合成器扩样（699,689 行）；original 5000 行 = 真实分布样本（文献锚点
  LIT:lucas 实验链 + s6e5 先例：融合 original 是单项最大杠杆，S6E5 实测 +0.007）

## 假设与预测

### H-R07-a：original 行加权并入提升 OOF
- 预测：R02 同配置 LGBM + original 行（sample_weight w_orig）OOF 相对 R02 的 0.835279
  提升 **+0.002~+0.007**（s6e5 锚点量级）
- 两臂：w_orig ∈ {1, 5}（original 行数仅 0.7%，权重过大会淹没合成的折内多样性）
- 协议：fold 划分/OOF 仍只在 699,689 train 行上（与 R02 严格可比）；original 行只进
  outer-train 的 fit（sample_weight），不进任何 validation/early-stopping 集
- Kill：任一臂 OOF < 0.834279（R02 − 0.001）→ 判"增广有害"，停止该方向

### H-R07-b：增广改变与 bank 栈的相关性（探索性，不设 kill）
- 预测：真实分布行改变表征 → rho(self, bank) < 0.996（R06 教训：抖动无效，分布改变才算去相关）

## 提交纪律
- OOF 达 +0.002 以上才生成 submission；提交前核对 tripwire（README 协议节）
- 预期 LB ≈ OOF + 0.0012（本赛历史 gap）
