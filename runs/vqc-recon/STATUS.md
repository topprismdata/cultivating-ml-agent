# VQC 提交状态 (2026-12-27)

## ⚠️ 毒件警告
- `sub_v1.zip` 内含 **d12 裁剪 invsqrt — 已被全量验证证伪** (x=284671 phase 超差 1.3%)
  → **绝不可提交!** 重新打 zip 前必须检查 invsqrt 来源。

## 提交件证据状态
| 文件 | 内容 | 证据 |
|---|---|---|
| sub_v1.zip | d12 invsqrt + ref dqi + ref dfthcsos | ❌ 毒, 不可交 |
| sub_inv_v2.kmb | d13 裁剪 (-1.5% toff) | ⏳ 全域验证无结论 (3 次被 deadline 掐死, 0 字节日志) |
| reference 三件套 | sample_submission 原样 | ✅ LB baseline=1.0 必 PASS |

## 提交计划
1. 先交 reference 三件套 (确认提交通道, 必 PASS, score=1.0)
2. v2 全域验证 PASS 后再交 v2 包
3. dfthcsos Λ 优化出更低 λ_eff 后单独交

## 教训 (后台任务模板)
python -u + JSON 结果写文件逐行 flush + deadline ≥ 2× 预估时长 (全 x 域 3.13M shots ≈ 77min @ 678 shots/s)
