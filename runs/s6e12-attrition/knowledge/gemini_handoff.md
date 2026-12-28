【若上一条消息是残片请忽略】你是本仓库知识图谱的外部评审人。以下是 Kaggle Playground S6E12（员工流失预测，ROC AUC，3015 队，12-31 截止）的可审计知识账本摘要与 4 个待裁决问题。

## 图谱概况（kb 账本，事务化提交，validate HARD=0）
105 实体 / 145 关系。实体类型：Competition/MLTask/Scope/ValidationProtocol/MetricDefinition/ExperimentPlan/Hypothesis/ExperimentRun/MetricResult/EvidenceArtifact/Claim/Skill/LiteratureSource/LearningResource/Submission/LeaderboardSnapshot。
状态三轴：lifecycle(ACTIVE/SUPERSEDED/RETRACTED) ⊥ support_state(UNSUPPORTED→SUPPORTED→VERIFIED/REFUTED) ⊥ epistemic_status。VERIFIED 在 P1 锁死（须独立复现）。

## 15 条 Claim 的证据链状态（推理审计输出）
- 12 条 CHAIN_COMPLETE：所有实验结论（R01 baseline 0.8352/R02 LGBM 持平证伪"加容量"/R03 value-TE+GLM-start 0.8365/LB 0.8377、R04 bank 栈 0.8378/LB 0.8388、数据性质、信号特征、框架缺口）均 Claim←MetricResult/Artifact←sha256←git revision 全链可达。
- 刻意保留 2 个 R10 标记：r04/r05 的 PERFORMANCE_CLAIM 用了 LB 名次作证据——规则明文"LB 名次不得支撑模型质量/框架有效性主张"。
- 1 条 RETRACTED+REFUTED（zero-fill，负面知识保留）。
- 无 SUPPORTS 环。

## 关键事件（DecisionTrace 哈希链 dt-a0b14b…/09fd08…/0d21ce…）
1. R02 证伪"加模型容量"（+0.00004<噪声）→ 转向特征/生成器痕迹。
2. R03 value-level 嵌套 TE(m=20,30 列含 3 对交互)+freq/digit 特征+LR-start LGBM(6叶)+XGB(d3)，logit 混合(0/.6/.4)：OOF 0.83653 / LB 0.83771。复现了社区结论 → CLM:value-te-works 升 SUPPORTED（本仓自复现，VERIFIED 需独立复现故未升）。
3. R04 393 成员公开 OOF bank 嵌套 LR 栈：OOF 0.837805 / LB 0.83880；我们自己的 R03 成员加入 stack = tie（±0.00000）——与文献"我们的模型对 bank 无增量"一致。
4. R05 用 partner(0.75)+栈(0.25) 得 LB 0.84479（public top 4.8%）→ 触发泄漏检测：partner 队伍公开分已从 12-23 的 0.83956 涨到 0.84526，kernel log 有 probe-mix/score-units 取证行 → 裁决 CLM:partner-files-leak SUPPORTED，R10 停止提交该族，名次不作数。
5. 跨赛泛化 CLM:playground:public-lb-leak-band SUPPORTED：Playground 系 public 顶部分数段常被"从公开分数反推 public 标签"的提交占据，private 大幅重排；排名目标必须按 private 口径，验证信 OOF 不信 public 名次。

## 待裁决问题
Q1【证据链设计】Claim←MetricResult/EvidenceArtifact(sha256+git rev)←OOF(同折) 的链条还有什么漏洞？特别是"证据准入"只查字段与词表，是否该加"证据必须含不确定度（±std/区间）"的硬门？
Q2【epistemic 状态】value-te-works：两份社区账本（同评论社区，independence_group 相同）+本仓复现。现在 epistemic=CROSS_MODEL_CHALLENGED。同社区双源+自复现，应该升 INDEPENDENTLY_VERIFIED 吗？还是必须等第三个独立来源？
Q3【rank-1 路线】private 口径冲第一（诚实路线）。现有武器：a) 自研 R03 家族多种子×3 模型+自建 value-TE 嵌套栈（纯自研上限约 LB 0.8383）；b) bank 栈 0.8388；c) 5 天窗口、每日 10 次提交。文献诚实上限 0.8396。你怎么排优先级？纯自研栈与 bank 栈去相关后融合，预期 private 增益最大吗？
Q4【本体缺口】要把"S6E12 教训"沉淀成跨赛可复用知识，本体还缺什么实体/关系？（现在有 Skill 候补实体+DERIVED_FROM/YIELDS_KNOWLEDGE，但没有"技能生效条件/失效条件"的一等表示。）
