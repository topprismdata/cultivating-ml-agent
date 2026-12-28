# S6E12 实验日志（EXPERIMENTS_LOG）

> README 冻结为证伪优先协议文档（ART:s6e12:falsification-protocol），实验结果摘要从本文件起记录。
> 每条实验的完整证据链（PLAN/HYP/RUN/RES/CLM/ART）以 kb/ 账本为准。

## R06 — 自研多样化族（2026-12-27，预注册 ART:s6e12:r06-prereg）

- 训练：3 seeds × (lr-GLM-start / lgb / xgb / cb)，50 分钟；成员 OOF 全部健康
  （lgb 0.8363 / cb 0.8361 / xgb 0.8359，seed std <2e-5 → H-a 通过）
- 协议战果：H-c kill 在提交前拦截 self_stack 聚合 bug（logit 双重变换，OOF 0.643）；
  修复后 self_stack OOF 0.8366（超 R03 blend 0.83653）
- H-b 证伪：ρ(self-stack, bank-stack)=0.9960 > 0.995（logit 空间）——seed/模型抖动不产生去相关
- blend 网格全范围实测：self 占比 0.02–0.60 全部 ≤ 纯 bank 0.837835，单调下降
  （ART:s6e12:blend-grid-ext-r06；响应外审"bank 主导侧未扫"）
- 结论：bank 栈（LB 0.83880）仍为唯一诚实提交候选；下一步去相关杠杆=原始数据增广（R07），非模型抖动
- 修复记录：oof_R04_stack 的 `stack` 列为 logit（min −8.4 / 636K 负值），下游一律按 logit 处理
  （repair_r06_aggregation.py 已冻结 ART:s6e12:repair-r06-script）
- 提交消耗：0（今日额度 9/10 保留）
- 账本：tx R06-record + R06-grid-ext（120+1 实体，HARD=0）
