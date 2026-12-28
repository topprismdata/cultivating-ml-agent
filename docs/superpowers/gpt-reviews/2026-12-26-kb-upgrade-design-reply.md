cultivating-ml-agent · 可审计知识账本升级设计评审

评审编号：CMA-KB-DESIGN-R1｜2026-12-26

本次评审针对设计文本，不代表已经完成代码、仓库工件或 duckbench-rir 实现的独立验证。

总体而言，我认可四项所有者决策。这个升级的核心价值不是增加知识数量，而是让 Agent 能够区分知道什么、凭什么知道、在什么范围内知道，以及还有什么不知道。

但从机器人 RL 研究域迁移到 ML 竞赛域，不能简单地进行机制等价移植。

一、BLOCKER
4 项设计阻塞
B01｜本体状态与规则合同未闭合

§5 与 §7 存在直接的语义不一致：

epistemic_status 枚举中不存在 SUPPORTED 和 VERIFIED，但 R-CLAIM-SEPARATION 使用了这两个状态。

claim_type 只有 PERFORMANCE 和 METHODOLOGY_EFFECTIVENESS，无法充分容纳数据质量、机制观察及方法适用边界等主张。

evidence_state 声明为六值，但没有提供完整枚举与转换条件。

lit_audit 的六种结果如何归并为三态尚未明确。

整改要求： P0 前冻结状态转换表、状态推导规则、合法关系端点矩阵及典型正反例。规范不得由多个脚本分别解释。

B02｜历史证据的不可变性没有得到保证

Markdown 原地保留、账本记录路径和 SHA256，是合理的迁移策略，但哈希只能检验内容身份，不能自动保证历史版本仍可取得。

尤其需要防止 refresh_refs 将已变化的文件重新计算哈希后，静默覆盖历史证据身份。

整改要求：

EvidenceArtifact 一经登记，其内容身份不可变。

内容发生变化必须产生新的 ART ID。

区分检查引用完整性与创建新版引用两个命令。

历史证据必须可以通过 Git blob 或内容寻址存储恢复。

账本、证据引用及派生视图应具有明确的事务边界。

否则无法兑现“推翻而非删除”的设计承诺。

B03｜F2 的回顾性评估不能冒充前瞻性证伪

28+ 条历史实验已经发生，部分结果已被作者知晓。在此基础上预注册 Useful Experiment Rate，只能冻结回顾性分析方案，不能使历史实验变成真正的前瞻性实验。

必须明确区分：

项目

	

F2-R

	

F2-P




数据

	

28+ 存量实验

	

未来连续实验




性质

	

回顾性诊断

	

前瞻性检验




结果知晓

	

可能已知

	

评估规则先于结果冻结




用途

	

基线估计、发现缺口

	

检验实际改善




因果证明能力

	

不成立

	

取决于对照设计

整改要求： 本轮立即执行的 F2 改称 F2-R，保留 F2-P 为后续正式验证。禁止用 F2-R 宣称账本或审计机制提高了实验效率。

B04｜机器人域成绩规则不适用于所有 ML 竞赛任务

R-FULL-DISTRIBUTION 强制报告 median、p90、未完赛率，是具有明显机器人领域特征的合同。

对于固定测试集上的分类准确率、单一 Kaggle leaderboard score、交叉验证结果，强制使用统一统计项可能造成无意义的指标填充。

同样，CV 未通过一律禁止提交，也需要区分正式竞技提交与预先授权的技术性验证提交。

整改要求： 统计报告义务必须由 MetricDefinition、ValidationProtocol 和 SubmissionPurpose 共同决定，而不是全域统一要求。任何例外均应可审计，且不得用于正式成绩晋级。

二、RISKS

编号

	

风险

	

等级




R01

	

duckbench 信念权重跨域使用导致虚假可信度排序

	

高




R02

	

63 个 SOPCandidate 只能查询身份，不能查询具体可信知识

	

高




R03

	

CV、LB、Submission 缺乏独立身份及时间语义

	

高




R04

	

多篇引用或多个模型复核实际上来自同一证据源

	

高




R05

	

独立在线审计发现的问题未反馈至当前知识准入状态

	

中高




R06

	

Git merge 成功但账本语义冲突

	

中高




R07

	

SOP 规范、Python 判定器与 AGENTS.md 发生漂移

	

中高




R08

	

实体、关系和证伪机制的规模产生维护负担

	

中




R09

	

Agent 将外部知识原文误认为具有执行权限的规则

	

中高




R10

	

为满足账本指标而拆分或包装无价值实验

	

中高

三、IMPROVEMENTS
I01｜本体增加 Submission 与 LeaderboardSnapshot

裁决：应当增加，不建议仅用 ART/RES 替代。

ML 竞赛中的提交是独立事件，榜单是随时间变化的外部评估状态，两者之间存在重要区别。

建议的 ML 竞赛核心证据链

ExperimentPlan

预注册设计、假设、预算

ExperimentRun

运行配置、数据版本、执行记录

MetricResult

本地 CV 证据

Submission

预测工件、提交目的、提交回执

ValidationProtocol

LeaderboardSnapshot

Claim

带 Scope、核验状态及证据来源

Submission 最低字段：

competition_id

run_id

prediction_artifact_id

submission_purpose

external_submission_id

submitted_at

receipt_ref

LeaderboardSnapshot 最低字段：

competition_id

captured_at

public_or_private

metric_definition_id

score

rank（可空）

evidence_artifact_id

建议扩展 claim_type：

类型

	

示例




PERFORMANCE

	

模型在特定评估协议下达到 0.85




METHODOLOGY_EFFECTIVENESS

	

某特征工程方法带来稳定增益




DATA_PROPERTY

	

特定数据版本存在分布偏移




MECHANISM

	

某处理机制在指定条件下影响模型行为




APPLICABILITY

	

某方法仅在指定任务和数据条件下适用

暂时不增加独立的 Fold、Hyperparameter、Feature 等细粒度实体。现有 ExperimentIR 足以承载这些信息。

I02｜belief 层采用本域标定，而非直接继承权重

DuckBench 的数学形式可以移植，但权重不能视为跨域已验证参数。

我建议将其初始状态命名为：

ML_BELIEF_V0_UNCALIBRATED

最低限度的本地标定分五步：

从历史数据挑选约 30–50 条具有不同证据质量的主张。

由人工评审在不知道 belief 分数的情况下进行证据等级判断。

比较信念排序与人工证据等级是否一致。

对权重及核验折扣开展敏感性分析。

保留未完成标定的明确声明，不将 belief 分数解释为经验校准概率。

尤其重要的是，应增加 independence_group_id 或等价的证据依赖机制。

同一预测文件产生的本地评估、公开榜单结果、竞赛总结，不能被视为三份完全独立的证据。

信念层应区分的两个维度

证据质量

示意

未经核验的外部建议

历史重建实验

可复演的本地实验

独立控制实验复核

仅示意质量排序，并非建议冻结的数值权重。证据独立性还需要另行判定。

另外，u≥0.2 只能表达模型保留最低不确定性质量，不代表真实世界的错误概率必然至少为 20%。

I03｜补充 ML 竞赛域专属规则

原有七条规则保留，但建议新增以下规则。

规则

	

优先级

	

核心职责




R-DATA-LEAKAGE

	

P0

	

防止标签泄漏、测试集污染、跨 fold 特征泄漏




R-EVALUATION-FREEZE

	

P0

	

冻结 split、指标及选择标准，变更即新协议




R-HOLDOUT-ISOLATION

	

P0

	

区分训练、选择和最终评估数据




R-CV-LB-DIVERGENCE

	

P1

	

监控 CV 与 LB 的不一致及其诊断处置




R-SUBMISSION-BUDGET

	

P1

	

记录提交预算、目的及基于榜单反馈的调参




R-BASELINE-COMPARABILITY

	

P1

	

方法优劣比较必须具有可比基线

其中，CV-LB gap 值得独立成规则。

因为 R-CV-BEFORE-LB 管理的是提交前的准入，R-CV-LB-DIVERGENCE 管理的是提交后产生的新证据。两者属于不同的决策时点。

CV-LB 偏离监控也不应使用全竞赛统一的绝对差值阈值，而应该考虑指标方向、评估协议差异、历史波动及数据分布。

新增规则前，应先盘点 ExperimentIR 六硬门及现有 governance 实现。已有规则通过引用映射纳入规则包，避免建立第二套判定引擎。

I04｜为 63 个 Skill 建立低成本知识索引

不建议立即拆解全部 63 个 Skill，但仅登记 SOPCandidate 同样不够。

采用三级知识登记：

L0

Skill Registry

文档身份、哈希、版本、任务领域、治理状态。覆盖全部 63 个 Skill。

L1

Knowledge Index

每个 Skill 登记关键建议摘要、适用条件、证据可用性及来源位置。此层不视为正式 Claim。

L2

Atomic Claim

对高频、高风险或进入晋升流程的建议拆分原子主张，绑定完整证据链并独立核验。

P5 迁移验收至少要求：

63/63 个 Skill 完成 L0 和 L1。

优先拆解最常使用、最容易导致错误决策的 10–15 个 Skill。

Skill 的可信状态不得自动继承给其内部全部建议。

kb_query 能区分已验证建议、未评估建议、适用范围外的建议。

这比一次性完成所有 Claim 拆分更符合投入产出比。

I05｜重新设计 F2 Useful Experiment Rate

最大的坑不是样本量小，而是结果已知之后重新定义什么叫有价值的实验。

不能把提升成绩定义为 Useful，因为有充分证据的失败实验也可能极具研究价值。

建议冻结以下回顾性编码标准：

分类

	

判定标准




USEFUL

	

有可追溯证据表明实验解决了事前问题、缩小了不确定性或支撑了决策




NON_USEFUL

	

现有证据足以判断其未提供有效的新知识




INDETERMINATE

	

历史记录不完整，无法可靠判断

同时报告四个指标：

确认有用率。

可判定样本中的有用率。

不可判定率。

在最保守及最乐观假设下的识别区间。

F2-R 统计口径演示
以下均为假设数字，可修改，不是现有 28+ 实验的实测结果。
USEFUL
NON_USEFUL
INDETERMINATE
确认有用率
57.1%
可判定样本有用率
72.7%
不可判定率
21.4%
识别区间（非置信区间）
57.1% – 78.6%

此外：

冻结连续历史实验清单，不能只选有完整总结的实验。

尽可能使用实验发生当时的 commit 作为证据截点。

记录 contemporaneous 与 retrospective 证据来源。

冻结评估者之间的分歧处理规则。

以 ExperimentPlan 或事前定义的独立研究问题为基本统计单位，防止通过增加运行次数抬高有用率。

F2-R 的成功标准是得到可信的基线估计，而不是有用率必须超过某个阈值。

I06｜单写者 + Git 目前足够，但必须定义升级触发器

当前不建议立即引入数据库、分布式锁或图数据库。

运行模式

	

建议




单 Agent、单写者

	

JSONL + Git 足够




多 Agent 读取、单 Agent 写入

	

现有架构足够




多 Agent 提案、单写者审核

	

增加 proposal queue




多 Agent 同时修改账本

	

增加事务写入和版本冲突判定




跨机器实时写入、持续自动审计

	

评估 SQLite 或集中账本服务

建议现在就增加一个统一写入入口，例如 kb_commit，要求：

expected_base_sha

transaction_id

新增实体与关系清单

生命周期变更清单

提交前全图校验

失败时原账本不变

Git merge 无文本冲突不代表没有重复 ID、互斥生命周期或相互矛盾的证据关系。

I07｜避免过度移植 duckbench 机制

DuckBench 机制

	

ML 域裁决




本体驱动账本

	

完整移植




Claim→证据 SHA256 链

	

完整移植




生命周期与认知状态分离

	

完整移植




R9 外部建议政策

	

完整移植




R10 主张分离

	

完整移植




变异测试

	

完整移植




贝叶斯信念形式

	

移植，重新标定




固定成绩统计项

	

不直接移植




每条主张一律盲审

	

按主张风险分级




全量引文在线重核

	

保留机制，按需要调度




D8 引文雪球探测

	

保留为研究覆盖诊断




F1–F5

	

保留预注册框架，重新定义本域假设

尤其不建议将 D8 的漏文献数量作为本体完整性指标。ML 文献检索空间过大，雪球探测只能说明发现了新的相关候选文献，不能证明知识已经覆盖完备。

I08｜调整实施顺序并消除规范双源

建议在 P0 前增加 P−1 合同冻结阶段。

P−1

合同冻结

关闭 B01–B04，冻结本体、状态、证据身份及 F2-R 方案

P0–P1

账本内核

本体、校验器、不可变引用、查询、构建

P2–P3

治理与审计

规则包、反例测试、引文闸、审计及 ML 专属规则

P4

信念层

导入机制，完成敏感性分析和初步本域标定

P5

存量迁移

分层回填、Skill Knowledge Index、证据缺口登记

P6

运行时接入

AGENTS.md、MCP、F2-R 执行及验收

P7

前瞻性验证

F2-P，评价账本在新实验中的实际价值

belief 权重不建议同时冻结在 spec 与 belief.py 中。应使用一份机器可读的权威配置，代码消费该配置，生成的人类文档展示其内容及哈希。

同样，在线审计重放的字节确定性只针对冻结后的输入证据快照，不能要求不同时间发起的 OpenAlex 实时查询返回相同字节。

四、总体裁决
APPROVE-WITH-CHANGES

所有者决策

	

裁决




D1 账本核心化

	

APPROVE




D2 分层回填

	

APPROVE-WITH-CHANGES




D3 本体自治及桥接

	

APPROVE




D4 证伪协议

	

APPROVE-WITH-CHANGES




P0 正式实施准入

	

PENDING BLOCKER CLOSURE

总体裁决：approve-with-changes——批准架构方向，待四项 BLOCKER 关闭后进入正式实施；本次批准不构成对 belief 权重有效性、账本提升竞赛成绩或提高实验效率的实证认可。

ChatGPT can make mistakes. Check important info.
Latest response




6.2 Sol High