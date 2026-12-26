CMA-KB-PLAN-R1｜Phase 1 实施计划评审

评审范围：P−1 合同冻结 + P0 账本内核 + P1 查询视图

本轮基于提交的实施计划进行设计审查，尚未独立检查修订后的 spec 或代码。

一、BLOCKER
4 项阻塞
B01｜七文件提交缺少事务恢复机制

不能接受目前的逐文件 os.replace 作为完整事务实现。

单文件原子替换不等于多文件原子提交。即使只有一个写者，仍可能遇到：

进程意外终止。

磁盘空间不足或写入失败。

替换过程中机器重启。

查询进程读到新旧版本混合的账本。

Git 可以用于版本追溯，但不能代替运行时事务。

建议采用轻量级的世代目录 + 原子 CURRENT 指针，不需要引入数据库。

七个数据文件始终按同一世代读取。只有新世代全部就绪并通过校验后，才切换 CURRENT。

如果必须保持原有七个 JSONL 的固定路径，也可以采用事务日志、备份及启动恢复机制，但必须同时防止读取半提交账本。

关闭条件：

对每个持久化边界实施故障注入测试。

重启后只能得到完整旧状态或完整新状态。

不得将部分提交报告为成功。

明确区分提交前拒绝、提交中断、已经提交但回执丢失三种状态。

查询与校验必须使用同一份一致性快照。

B02｜关键字段引用完整性不能全部推迟到 P3

将 scope_ref、protocol_ref 等悬空引用检查放在后续审计层，意味着 T5 可以正式写入语义残缺的账本。

这是账本内核的问题，不是审计扩展的问题。

建议分层：

校验内容

	

实施阶段




引用目标是否存在

	

P0，HARD




引用目标类型是否正确

	

P0，HARD




必填引用是否缺失

	

P0，HARD




引用范围是否语义匹配

	

P3




证据内容是否充分

	

P3




外部引文是否经过核验

	

P2/P3

原则是：结构性引用完整性属于 validate，知识质量属于 audit。

B03｜support_state 更新缺少证据准入条件

现有计划只明确了状态转换表及 stale current 拒绝，尚未明确合法转换需要满足什么证据条件。

例如，从 UNSUPPORTED 转为 SUPPORTED，即使符合状态转换表，也不能在没有任何证据边的情况下被接受。

需要冻结以下最低语义合同：

目标状态

	

最低准入条件




UNSUPPORTED

	

允许无支持证据




SUPPORTED

	

至少存在合法、可追溯的支持证据链




VERIFIED

	

满足冻结的核验条件；未实现核验机制前不得使用




REFUTED

	

存在合法反驳证据及可追溯裁决

REFUTED → SUPPORTED 还必须保留原反驳记录，并登记重新支持的依据，不得只覆盖当前状态。

此外，上一轮设计中的 ART 不可变身份，需要在 T5 中成为可执行的约束，而不能仅作为规范声明。

B04｜T8 真实种子与测试夹具的证据身份混淆

复用 fixture 作为数据构造的单一来源是合理的，但测试夹具不能成为真实知识的证据来源。

目前 T8 的实体清单没有明确列出 ART、Scope、ValidationProtocol 等核心证据对象。

因此，不能仅凭 fixture 中三个实验分数和关系边，将 CLM:ffill-fix 登记为 SUPPORTED。

整改要求：

真实种子追溯到原始 store-sales 实验文档及实际证据工件。

ART 记录内容哈希及可恢复的版本身份。

明确历史重建状态与适用范围。

生产种子与合成负例隔离。

如原始材料无法形成充分证据链，种子 Claim 必须降为 UNSUPPORTED 或 NOT_ESTABLISHED 对应的合法状态。

二、RISKS

编号

	

风险

	

等级




R01

	

optimistic lock 检查与真正提交之间发生状态变化

	

高




R02

	

七文件直接拼接计算 SHA256，未明确绑定文件边界及身份

	

中高




R03

	

JSON 解析接受重复键、NaN、Infinity 等非规范数据

	

高




R04

	

T4 任务过大，结构校验、解析行为和语义判定混在一起

	

中




R05

	

ACTIVE 与 REFUTED 的查询语义混淆

	

中高




R06

	

T6 支持链停在 PLAN/RUN，未到达原始 ART

	

高




R07

	

T1–T3 规范文件分别演进，产生跨合同不一致

	

中高




R08

	

生成视图仅展示前三条 Claim，可能被读者误解为完整知识覆盖

	

低




R09

	

fixture 被多层测试复用，形成实现与测试的共同盲区

	

中




R10

	

support 更新覆盖历史状态，导致知识演进不可复核

	

高

三、IMPROVEMENTS
I01｜维持八任务主结构，但拆分 T4、T5 的验收检查点

八任务的总体顺序正确，没有必要重新划分整个 Phase 1。

建议细化为：

任务

	

内容

	

独立验收




T1–T3

	

四份合同及基础结构

	

合同一致性、版本冻结




T4a

	

JSONL loader、严格解析、canonical serialization、身份摘要

	

读取边界闭合




T4b

	

实体、关系、引用及全图校验

	

正反例矩阵




T5a

	

transaction plan、状态转换、不可变对象检查

	

内存事务正确性




T5b

	

持久化、并发边界、故障恢复

	

事务完整性




T6

	

查询与证据追溯

	

证据链及历史语义




T7

	

派生视图

	

确定性及计数完整性




T8

	

真实种子入库

	

端到端真实证据验证

T4 合并 loader 与 validator 本身不构成设计缺陷，但分成两个独立测试检查点更利于定位失败原因。

I02｜P−1 除四合同外，再冻结三个轻量级合同

已有四份合同的方向正确，但不足以定义整个账本内核。

合同

	

最低内容




ledger-format.json

	

编码、换行、排序、严格 JSON、文件顺序、哈希边界




transaction-contract.json

	

plan schema、事务身份、base SHA、提交状态、恢复语义




query-contract.json

	

默认过滤规则、历史查询、证据链遍历、排序和输出语义

不一定必须新建三个文件。如果并入 ontology 或现有契约，也应确保只有一个权威定义来源。

特别建议将 ledger SHA 从直接拼接改为基于固定顺序的文件清单计算，例如依次绑定：

相对文件路径。

文件字节长度。

文件内容 SHA256。

同时单独保存 contract_bundle_sha256，覆盖 ontology、词表以及事务合同，用于绑定解释账本数据的规范版本。

I03｜补齐 T4–T7 最低负对照电池

以下测试建议进入 Phase 1 硬门，而不是留给后续审计。

T4：读取与校验

非法 JSON、非 UTF-8、JSON 根类型不是对象。

重复 JSON 键。

NaN、Infinity。

实体 ID 前缀与实际实体类型不一致。

引用存在但目标类型错误。

ontology 中未定义的词表引用。

关系语义方向错误。

非法循环，例如 SUPERSEDES 循环。

同一逻辑账本以不同输入顺序构建，canonical 输出完全一致。

T5：事务及知识状态

stale base SHA。

同一事务内重复新增 ID。

尝试改变既有 ART 的内容身份。

合法状态转换但缺少必要证据。

非法终态转移。

support_state 更新与证据边不一致。

持久化步骤中断后的恢复。

提交完成但调用者未收到回执，重复执行时不得重复登记。

T6：查询

ACTIVE 但 REFUTED。

RETRACTED 但历史上曾被支持。

同时存在 SUPPORTS 和 REFUTES。

合法但不完整的历史证据链。

证据链存在循环时正确终止。

证据工件存在与证据内容已经核验两者必须区分。

T7：生成视图

空账本。

输入顺序变化。

多于三条 active Claim 时正确披露截断。

实体与关系计数同原始账本完全一致。

无关运行环境变化不得改变生成内容。

I04｜修订 T6 查询合同

active_claim_ids = lifecycle ACTIVE 且 support_state ≠ REFUTED 的实现可以作为默认可用知识视图，但命名不准确。

建议分离成三个集合：

接口

	

语义




active_claim_ids

	

lifecycle 为 ACTIVE 的全部 Claim




default_visible_claim_ids

	

ACTIVE 且非 REFUTED




actionable_claim_ids

	

满足特定行动所要求的证据、核验与 Scope 条件

Phase 1 可以只实现前两个，第三个待 belief 和治理规则接入。

另一个必须调整的地方是 support_chain，不能将其限制为固定的 RES→RUN→PLAN 路径。

证据链按照 ontology 允许的关系进行受控遍历，并最终追溯到证据工件；图示为逻辑结构，不代表新增关系类型。

要区分三种输出结果：

完整证据链。

尚未核验的证据链。

不完整证据链。

不得把链路缺失误报为空白或正常结束。

I05｜对延后项逐项裁决

延后项

	

裁决

	

条件




known_unknowns → P4

	

ACCEPT

	

P1 至少能查询 UNSUPPORTED 与未建立主张




refresh_refs --check → P2

	

ACCEPT WITH CONDITIONS

	

P0 已能检查 ART 的登记身份与本地证据完整性




refresh_refs --register-version → P2

	

ACCEPT

	

P0 不允许覆盖旧 ART 身份




字段引用检查 → P3

	

REJECT

	

存在性及类型检查必须进入 P0




完整 belief 推导 → P4

	

ACCEPT

	

Phase 1 不输出未经标定的可信度分数




深层知识语义审计 → P3

	

ACCEPT

	

不削弱 P0 的结构与状态不变量

I06｜区分共享夹具和独立验收样本

tests/kb_fixtures.py 单源复用能够减少漂移，但必须防止所有测试都通过同一套构造代码来证明自身正确。

建议保留三类测试输入：

共享正向 fixture：验证常规工作流。

独立构建的负向 fixture：验证边界拒绝能力。

真实冻结样本：验证实际仓库知识能否进入账本。

T8 不应仅重新执行 T4–T7 已经通过的共享夹具，而应该是独立的现实数据验收。

I07｜Phase 1 增加最终验收矩阵
建议的 Phase 1 Release Gate
以下为待执行的验收条件，不是本次评审的实测结果。

P−1 全合同冻结且一致

PENDING

validate HARD = 0

PENDING

事务故障恢复测试全过

PENDING

ART 不可变性验证通过

PENDING

所有结构性引用闭合

PENDING

状态转换与证据准入一致

PENDING

历史状态变更可追溯

PENDING

端到端证据链到达 ART

PENDING

独立构建结果 SHA256 一致

PENDING

真实种子来源独立可复核

PENDING

现有 ExperimentIR / DecisionTrace / governance 测试无回归

PENDING
四、总体裁决

approve-with-changes——认可八任务切分、TDD 路径及整体实施顺序，须在 P−1 关闭 B01–B04 后放行正式实施；无需引入数据库或扩大 Phase 1 的功能范围，但必须确保第一笔真实知识写入之前，事务、身份、引用和证据状态四个底层合同已经闭合。

ChatGPT can make mistakes. Check important info.
Latest response




6.2 Sol High