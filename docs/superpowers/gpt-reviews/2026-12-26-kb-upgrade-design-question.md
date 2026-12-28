# GPT 设计评审请求：cultivating-ml-agent 可审计知识账本升级（2026-12-26）

请以批判性审查者身份评审以下升级设计。输出格式：先给 BLOCKER（有则列，无则明说 none），再给 RISKS，再给 IMPROVEMENTS（具体可执行），最后给一句总体裁决（approve / approve-with-changes / reject）。

## 背景

我维护两个仓库：
1. **cultivating-ml-agent**（被升级对象，v0.11.0）：ML 竞赛 Agent 框架。已有：ExperimentIR 实验契约（六硬门+content_hash 拒载）、确定性复演（双跑同哈希）、DecisionTrace 状态机+四眼+防篡改链、晋级门禁（预注册阈值+禁自动晋升）、跨域估计交换、ML Profile 0.1.0 草案（prism-ontology 治理路径，pending）、63 份 SKILL.md、9 份竞赛文档、16 条 lessons、三层记忆+arxiv/S2/Kaggle 检索+MCP 8 工具。全部知识是 markdown，无认知状态、无证据链、外部知识可不经核验入库。
2. **duckbench-rir**（参考架构，2026-12 最新）：机器人 RL 研究工作区，已验证的机制：本体驱动知识账本（ontology.json 0.3.0，7 个 jsonl，515 实体/449 关系/0 校验错误，Claim→MetricResult→EvaluationRun→EvidenceArtifact(sha256) 证据链，推翻而非删除，lifecycle_status 与 epistemic_status 分离）、K58 审计协议（D1–D6 离线 + D7 OpenAlex 文献重核 + D8 引文雪球漏文献探测，HARD/WARN/INFO，变异测试证门禁非空转）、belief.py 贝叶斯信念层（主观意见 ω=(b,d,u,a)，先验伪计数，W_MAX=4 谦卑地板 u≥0.2，known_unknowns 可查询）、lit_audit 引文闸（FOUND/MISMATCH/NOT_FOUND/BLOCKED/BAD_KEY/NO_INDEX 三态分类——查不到≠伪造）、sop-package 机器规范包（manifest+rules/*.yaml 是规范唯一来源，每条规则有变异测试反例）、R9 外部建议政策（原文先行+强制边）、R10 主张分离（成绩禁止支撑方法论有效性）、F1–F5 证伪协议（预注册，未执行）。

## 所有者已确认的四项决策

- D1 架构：账本核心化（markdown 降级为人类视图，不挪位置，账本用路径+sha256 引用它们）
- D2 迁移：分层回填（16 lessons→Claim(RECONSTRUCTED)；9 竞赛文档→COMP+PERFORMANCE_CLAIM+RES；28+ 实验→Plan/Run 骨架；63 skills→SKL 实体 governance_status=SOPCandidate，晋升时才拆 Claim；16 principles→CLM+SCP，无 scope 限定的降为 Interpretation 不入 Claim）
- D3 本体：仓库自治 ontology.json + mappings.yaml 声明式桥接 prism-core，MS-PROP 提案照走但不阻塞
- D4 证伪：F1–F5 等价协议全预注册，F2（存量实验的 Useful Experiment Rate）随升级立即执行

## 设计要点（逐节）

**§4 布局**：新建 kb/（ontology+data 七个 jsonl+external+generated）、scripts/kb/（validate/query/build/belief/audit/lit_audit/verify_citations/refresh_refs/test_gates/test_audit_gates）、sop-package/（manifest+rules）。运行时模块 stdlib-only（禁 mlflow/sklearn import，回归测试守护，沿用本仓既有纪律）。framework/、docs/、skills/ 位置不动。

**§5 本体 v1（20 实体类型，前缀即 ID 前缀）**：Competition/MLTask/DatasetSnapshot/FeatureSet/ValidationProtocol/MetricDefinition/ExperimentPlan(≈ExperimentIR 文档)/ExperimentRun/EvidenceArtifact/MetricResult/ModelAsset/Claim/Scope/Hypothesis/Decision/Skill(=SOPCandidate 实体)/LiteratureSource/LearningResource/PolicyAsset/Authority。关系 10 类：SUPPORTS/REFUTES/SUPERSEDES/PRODUCES/DEPENDS_ON/YIELDS_KNOWLEDGE/DERIVED_FROM/APPLIES_TO/MEASURED_UNDER/EVOLVED_INTO。ID 规则 <PREFIX>:<来源文档缩写>:<slug>，无 uuid4/墙钟。状态双层分离：lifecycle(ACTIVE/SUPERSEDED/RETRACTED/ARCHIVED，人动接口建议) × epistemic(UNSUPPORTED/SELF_REVIEWED/CROSS_MODEL_CHALLENGED/INDEPENDENTLY_VERIFIED/NOT_ESTABLISHED，证据边机器推导)；claim_type 二值(PERFORMANCE/METHODOLOGY_EFFECTIVENESS)；evidence_state 六值。query 默认只回 ACTIVE，--history 展开；ACTIVE≠VERIFIED 必须带信念标记。

**§6 校验/查询/信念**：validate.py ontology 驱动（required/端点/自环/重复边/ID 唯一），校验器先于第一次写入存在。query.py support <CLM> 打印证据链到工件 sha256。belief.py 移植 duckbench 模型（类型权重×核验折扣 0.5，伪计数 1+，W_MAX=4，u≥0.2 地板），权重冻结点=spec+belief.py 双处，改动须同 commit 更新测试+dated note。全部输出 byte-deterministic。

**§7 规则包（7 条，每条 ≥1 变异测试反例，无反例=无规则）**：R-CV-BEFORE-LB（CV 未过不提交，提交必须记 CV+LB 双值）；R-FULL-DISTRIBUTION（成绩必须报 median/p90/未完赛率，禁 best 单值）；R-ONE-PROTOCOL（RES 必须绑 ValidationProtocol，跨池比较须显式协议映射）；R-CLAIM-SEPARATION（METHODOLOGY_EFFECTIVENESS 标 SUPPORTED/VERIFIED 须 controlled_comparison+blinded_review，禁榜位/LB 单独支撑）；R-EXTERNAL-ADVICE（外部建议原文先行 kb/external/+强制 YIELDS_KNOWLEDGE 边）；R-CITATION-GATE（LIT 入库前 lit_audit 实抓 OpenAlex，三态分类，"作品存在"与"标识符正确"两断言分记）；R-SKILL-PROMOTION（LIT→SKL 走 BIB_VERIFIED→内容审查→DERIVED→PILOT_TESTED→PROJECT_VALIDATED 链，derivation_type 四值防引用洗白，晋级接现有 G4 policy 阈值与四眼）。manifest 内联 not_established（"账本+闸门提升成绩"=NOT_ESTABLISHED）。

**§8 审计（K58 等价）**：D1 结构（HARD）/D2 关系语义范围表（WARN/INFO）/D3 定义完备+三方一致元检查（HARD/WARN）/D4 引文（离线+在线）/D5 覆盖缺口（competency questions，INFO）/D6 README 计数一致（计数撒谎=HARD）/D7 全 LIT 重核/D8 雪球探测。退出码只看 HARD；--record 审计历史；--online 走 lit_audit 子进程可离线 replay。D7/D8 因本仓文献量小设为独立 CI job（weekly cron+手动 dispatch），不阻塞 PR 门。

**§9 迁移**：一次性脚本+迁移报告。追不到证据的如实标 UNSUPPORTED 不伪装；Run 骨架标 RECONSTRUCTED 并显式声明 hindsight 污染。收尾三件套：refresh_refs 式哈希审计→validate 0 errors→生成视图重建。

**§10 AGENTS.md 重写+MCP**：第一原则改为"不得仅因规则在本仓库就采用它——先查账本 scope/证据状态/验证范围"；四类内容区分（Observation/Interpretation/Hypothesis/NormativeRule 附 rule_type/applicability/evidence_status）；决策点触发表从读文件改查账本；拒答条件+禁止事项；现有 ML 操作知识保留但逐段降格标注；not_established 内联。MCP 加 4 工具（kb_query/kb_support/kb_known_unknowns/kb_graph_summary），现有 8 工具不动。ml-agent-code-template 不在范围。

**§11 分期与验收**：P0 本体+校验器+空账本+CI → P1 查询+build → P2 规则包+变异测试+引文闸 → P3 审计 → P4 信念层 → P5 迁移 → P6 AGENTS.md+MCP+F2。每期结束都是绿的。验收硬线：validate 0 errors；无反例规则数=0；audit HARD=0；全部命令字节稳定；stdlib-only 守护；迁移报告/not_established/F 状态表如实落盘；F2 结果作为 CLM 入账本；现有测试全绿（ExperimentIR/DecisionTrace/governance 不回归）。

**§12 风险声明**：不保证账本提升成绩；RECONSTRUCTED 证据带 hindsight 污染只能当线索；单写者假设（多 agent 并发无仲裁，git 为并发边界）；belief 权重是工程判断非标定，u≥0.2 意味着永远不存在"确定"；lit_audit 依赖 OpenAlex 可用性。

**§13 与现有工件关系**：PLAN/RUN/DEC 实体经 ir_ref/trace_ref 引用 ExperimentIR/DecisionTrace，不复制不重建；R-SKILL-PROMOTION 直接调 framework/src/governance 的 policy 判定；检索（发现）与核验（入库）从此分开；ML Profile concepts.yaml 不动，mappings.yaml 增桥接段。

## 请你重点裁决的问题

1. 实体类型集对 ML 竞赛域是否缺/多？（如：要不要 Submission/LeaderboardSnapshot 实体——Kaggle 提交与榜位是本域核心证据，现在只能作为 ART/RES 表达，够不够？）
2. belief 权重直接冻结 duckbench 值换域使用，风险多大？需要什么最低限度的本地标定？
3. 7 条规则有无漏掉本域高价值规则？（例如：CV-LB gap 监控是否值得独立成规则而非 R-CV-BEFORE-LB 的一部分？）
4. 63 个 SOPCandidate 不拆 Claim 的分层回填，会不会让账本在"哪些 skill 可信"这个问题上依然不可答？有没有更便宜的中间态？
5. F2 在 28+ 条 hindsight 记录上执行，方法上最大的坑是什么？如何把 hindsight 偏差显式化？
6. 单写者假设+git 并发边界，在你看来什么时候会不够用？
7. duckbench 最新机制里有没有你认为**不该**移植到 ML 域的（过度工程）？
