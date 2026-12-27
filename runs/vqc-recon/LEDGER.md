# VQC 知识账本 (crescent, 2026-12-27)

## 已验证事实 (CLAIM ledger)
| id | claim | status | 证据 |
|---|---|---|---|
| C1 | kickmix Windows wheel (py3.14) 可用, verifiers 本地可跑 | VERIFIED | 本机安装+采样验证 PASS (80k shots, 118s) |
| C2 | invsqrt 参考: Q=260 C=7966 (7735 toff) score 2.071M | VERIFIED | build+采样 verify score=2071276 |
| C3 | invsqrt 位宽裁剪全域唯一合规点: delta_bits=13 → toff 7621 (-1.5%), Q 不变 | VERIFIED | 全域 relative_error 扫描 90s (1/11 采样会漏 worst-case, x=284671 教训) |
| C4 | kickmix Q 计数=峰值生命周期; alloc 不虚增 (unused 不计); MBUC AND 需清洁 ancilla | VERIFIED | 二分实验: alloc-only Q=22, +1 MBUC → 73 |
| C5 | invsqrt 结构杠杆有限: coefs(68q) 全程活跃 (compute/uncompute 对称), Horner 串行依赖 → 时分复用不可行; 位宽路线饱和 | SUPPORTED | 代码分析+实验 |
| C6 | dfthcsos npz 坐标语义: npz['W']=w(R,B,C), npz['H2_I']=w_B=W+Σb w, native_inputs() 换算; S/beta1 固定为 baseline | VERIFIED | native_inputs+eval 复现 λ_eff=49.301369 与 verifier 一致 |
| C7 | dfthcsos 主杠杆=因子分解 Λ (λ_eff 线性进分数): baseline Λ=308.5 → 减半即 score 减半; error_2=0.01864 贴 0.020 gate (空间 6.8%) | SUPPORTED | score_from_metrics 公式+baseline 解构 |
| C8 | dfthcsos 电路 words 与 npz words 一致 (recover 全等), brot=12 量化已含在 metrics | VERIFIED | recover_words_from_circuits 全等比对 |
| C9 | dqi 参考: Q=1893 toff=5.73M; 失败率 eps→R 惩罚温和 (1e-5→R=1.02) | VERIFIED | 参考电路构建 |
| C10 | 本机验证速度: invsqrt 全域 spx=1 ≈ 26min (12 workers); dfthcsos shots=1 全 recovery+metrics ≈ 30s+22s; 完整 verify(sp=1) 29.7s | VERIFIED | 实测 |

## 活跃假设 (HYP)
- H1: dfthcsos 剪枝+重量化 (w L1 最小化, 量化感知) → Λ 308→~200, score -35%? 待验证
- H2: dfthcsos R/B/C 重配 (65/60/60 → 更优秩) → Λ 更低, 但 QROM 地址空间变 → 电路重生成
- H3: invsqrt 算法替换 (多项式直接 phasing 而非 NR) → 结构性降 toff — 高风险高回报

## 待办
- [ ] v2 (d13) invsqrt 全域验证 (跑中)
- [ ] v2 通过 → 提交 LB (与 baseline dfthcsos/dqi 拼包) 确认 LB 分数链路
- [ ] dfthcsos Λ 优化器 (量化感知剪枝 + angle 电路重生成)
- [ ] dqi 探路 (EEA 电路结构, GF(2^12) 逆域优化)
## 战果 (2026-12-27 下午)
| id | claim | status | 证据 |
|---|---|---|---|
| C11 | ~~λ_eff 地板 49.0~~ **已更正**: 49.0 是原始 Λ 的地板 (baseline Λ=308, 余量大), λ_eff 无地板 — 公开 λ_eff=46.91<49.30 且 PASS (R10 48.03 亦然). 真实杠杆栈 ×2.92 小形状拟合 × ×2.35 量化感知 8bit × ×1.64 布尔合成电路 | VERIFIED-CORRECTED | LAMBDA_FLOOR 源码核对 + R10/mrmeows 反例 |
| C12 | w 剪枝 t=3e-4 剪 63.5% 仍 PASS gates, 但 Λ 只 -0.25 → λ 反升 (负收益), 剪枝路线关闭 | VERIFIED | thc_opt.log 四档阈值实测 |
| C13 | 降秩必须重训+重造 words/电路: 直接截断 baseline 全 FAIL (err 爆 20-24) | VERIFIED | rank_scan2.log 16 组合 |
| C14 | 成本模型三杠杆: brot 8 → x1.53; R8B143 家族 → x2.7; 布尔合成角度电路 → x1.64 (叠乘 ~x6.8) | VERIFIED | costmodel.py 实测 |
| C15 | michaelrustad R10 公开因子分解本地复验: C60=5.599e8 (5.99x), C46=5.325e8 (6.30x) PASS | VERIFIED | build_dft_local.py + 官方 verifier (58s) |
| C16 | Kaggle 提交硬规则: zip 必须命名 submission.zip (否则 400 Bad Request) | VERIFIED | 两次 400 后改名成功 |
| C17 | 首次 LB 提交落地: 60541868 = R10/C46 化学单项 6.30x + 参考 invsqrt/dqi | SUBMITTED | PENDING→等 LB |
| C18 | 公开 SOTA 全景: R10 12.87 LB 化学单项; MaricelPS ×11.24 分析 = 2.92×2.35×1.64; manwithacat 电路包 | VERIFIED | web 检索 |

## 后台任务教训 (第 4 次)
nohup/&/subprocess.Popen 都活不过工具调用生命周期 → 必须用 PowerShell Start-Process -WindowStyle Hidden (detached), 已成功 (pid 10164/29212)

## 下一步
- [ ] LB 出分 (PENDING, 评分 45min+) → 预期 ~1.85 (6.30^(1/3))
- [ ] v2 invsqrt (d13) detached 验证跑中
- [ ] 下一杠杆: 8bit 量化感知重训 (qat) 或布尔合成电路 (mrmeows compiler)

## LB 实证 (2026-12-27 晚)
| 提交 | 内容 | LB 分数 | 状态 |
|---|---|---|---|
| 60541868 | R10/C46 化学 + 参考 invsqrt/dqi | **1.84710** | COMPLETE ✓ (本地预测 1.847 精确命中) |
| 60543159 | mrmeows 21.0 全家桶 | PENDING | 预期 ~21.0 |

## 规则要点 (置顶帖 768065)
- LB/奖牌: 公开 .kmb 复用合法 (我们当前打法)
- 现金奖品: 必须 Apache-2.0 自研生成器程序化重建全部文件 — 公开件直接拼不满足
- Single-Task $10k: 三任务都要过 generator rule (可对非焦点任务用官方参考生成器)

## 战略
短期 (本周): 公开件 LB 21.0 落袋 → 名次约 top 15%
中期: 自研生成管线三杠杆 ①化学 8bit QAT (qat.py 路径) ②布尔合成角度电路 (×1.64) ③invsqrt 架构迁移 (mrmeows compute-then-uncompute + dirty-carry)
长期: 框架本体 × 竞赛 — 每个优化 Claim 入账本, MCTS/验证闭环 = 本比赛天然形态

## 最终榜位 (12-27 深夜)
- 21.0 件出分: **LB 20.50608** ≈ rank 4652-4656 / 5766 (中游)
- LB 奖牌线: gold = rank10 @ 36.2, silver-cut = rank22 @ 35.14
- 差距量化: 20.5 → 35+ 需 geomean 再 ×1.75 — 必须每任务自研突破, 公开拼装已到顶
## 结论与下一步 (需用户战略决策)
公开件拼装天花板 = 20.5 (rank ~4650). 冲奖牌的三条自研线:
  A. 化学 8bit QAT 重训 (R8B143 家族, ×2.35 空间, 需 JAX+GPU 训练管线, Kaggle GPU 40h 量级)
  B. 布尔合成角度电路 (×1.64, mrmeows compiler 已有, 纯 CPU 可做)
  C. invsqrt/dqi 自研 (公开已 20x/53x, 增量空间需新架构洞察)
诚实评估: 线索都在, 但「排名第一」需要数千 GPU 时 + 量子编译深度专长, 不是一晚能到的.

## 12-27 深夜收尾状态
- A2s 三腿包 (62q invsqrt + SomeJoint dqi + prvsiyan chem C44) PENDING, 预期 geomean 23.7
- v2 invsqrt (d13) 正式放弃: -1.5% 被公开 22.1x 支配, 2h+ 未出结果 (Windows spawn workers 低效)
- 今日 LB 军火库: 20.506 (在榜) → 23.7 (评分中)
- 明日配额 (5 发) 首查 A2s 出分, 然后转入自研管线 (B 布尔合成电路最快, 纯 CPU)

## A2s 出分 (12-28 凌晨)
- **LB 23.18062** ≈ rank 4438/5766 (从 20.51/rank~4650 跳升 ~215 名)
- 预期 23.7 vs 实际 23.18: 差值在 salt/shot 口径 (本地 verifier 空salt, 官方带 competition salt)
- 奖牌差距: silver-cut rank22 @35.14 → 还需 ×1.52 geomean
- 公开件拼装天花板逐级逼近: 下一个已知公开强件 = nasir26 笔记提到的 dqi v3 谱系 (gengsr/kirilltym/ozertuu)
