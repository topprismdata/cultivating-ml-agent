# R06 预注册：自研多样化族（证伪优先协议的第一次实战）

预注册时间：2026-12-27。提交本文件后训练启动，之后不得修改假设（只允许追加实测）。

## 假设族与预测（方向 + 幅度 + kill criteria）

### H-R06-a：value-TE 家族多种子方差收敛
- 预测：R03 配方（GLM-start + value-TE 嵌套编码）3 seeds × (lgb/xgb/cb) 的 OOF 均值 ≈ 0.8363 ± 0.0003；种子间 std < 0.0005
- 幅度：单种子提升 ≈ +0.0000~0.0002 vs R03（容量饱和已由 R02 证伪，种子平均只减方差）
- Kill：任一模型单折 OOF < 0.8330 → 该模型管线 bug（回退 R03 配方逐项 diff）

### H-R06-b：自研栈与 bank 栈去相关
- 预测：自研栈（R06 家族嵌套 LR）与 bank 栈 OOF 的 Spearman ρ < 0.98（bank 成员多为单一 LGBM 家族，自研含 TE 结构差异）
- 幅度：自研栈单独 OOF 0.8360~0.8372；ρ ∈ (0.95, 0.98) 时 rank-blend 增益 +0.0003~0.0008
- Kill：ρ > 0.995 → 无去相关价值，R06 结论记"自研栈冗余"，blend 分支不执行

### H-R06-c：低自由度融合
- 预测：最终 blend = w·bank_stack + (1-w)·self_stack，w ∈ {0.85, 0.90} 网格 + goodpjw-free 组合；OOF 选优后 LB ≈ 0.8388~0.8396
- 幅度：vs R04 栈 0.83880，预期 +0.0002~0.0008（不使用任何泄漏文件）
- Kill：OOF 最优 blend 低于单独 bank 栈 − 0.0002 → 采纳 bank 栈原样，R06 记"融合无增量"

## 提交纪律
- 仅提交 OOF 选优后的 1~2 个 blend；每次提交前核对 tripwire（README 证伪优先协议节）
- 若 LB−OOF gap > 0.002 → 管线 tripwire，停止提分先查错
- private 第一策略：final select 保留 {诚实栈, 诚实 blend} 两席；不占用席位于泄漏继承文件

## 与既有证据的关系
- 依托：CLM:s6e12:value-te-works（SUPPORTED）、CLM:s6e12:capacity-no-gain（容量不在瓶颈）、R04 栈语义（bank README）
- 回避：partner 文件（CLM:s6e12:partner-files-leak）、public 泄漏带（CLM:playground:public-lb-leak-band）
