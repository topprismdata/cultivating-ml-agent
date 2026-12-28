CMA-KB-PLAN-R3｜v3 最终评审

裁决：approve-with-changes

v3 已实质性解决 R2 指出的事务回执和证据准入绕过问题。Advisor 发现的回执窗口是真实缺陷，采用实际账本 identity 恢复裁决的修复方向正确。

仍有两项定点整改，无须再次重写计划。

1. 剩余整改
R3-01｜排他锁的异常退出恢复

O_CREAT | O_EXCL 创建的锁文件在进程意外退出后可能继续存在，导致下一次启动无法进入 recover()。

目前的 monkeypatch 异常测试不能充分证明真实进程崩溃后的恢复能力。

要求：

定义可安全识别失效锁的机制，禁止仅因超时就强制删除锁。

增加独立子进程异常退出后的恢复测试。

明确持久化保证范围：进程崩溃与断电恢复不能混为一谈；若承诺后者，须补充相应的持久化同步合同。

R3-02｜区分证据格式合法与证据实际可用

EvidenceArtifact.sha256 为合法的 64 位十六进制，只能证明字段格式正确，不能证明工件实际存在或可恢复。

同样，recoverable_from="git" 应当绑定具体的不可变 Git 对象身份，而非仅记录来源类型。

要求：

ART 内容身份校验覆盖实际可取得的工件。

冻结不可变版本引用及其 SHA256 一致性检查。

新增合法格式但无法取得对应工件的负对照。

完整证据内容的独立审核仍可保留至 P2/P3，不必扩大 Phase 1 范围。

2. 整改裁决表

审查项

	

裁决




损坏标记 fail-closed

	

ACCEPT




恢复逐文件身份核验

	

ACCEPT




混合状态拒绝

	

ACCEPT




全部替换后回执丢失

	

ACCEPT




事务 ID 与内容绑定

	

ACCEPT




崩溃后的锁恢复

	

CHANGE REQUIRED




新增实体准入绕过

	

ACCEPT




合格证据源类型约束

	

ACCEPT




ART 实际可恢复性

	

CHANGE REQUIRED




CHAIN_COMPLETE 披露

	

ACCEPT




真实种子证据范围

	

ACCEPT

3. 最终实施授权

Phase 1 实施准入

AUTHORIZED

允许按 v3 十任务计划开始实施。

R3-01、R3-02 纳入对应任务的强制验收条件。

两项测试通过前，不得宣布 Phase 1 完成或放行正式知识写入。

无须提交 v4 完整实施计划重新评审。

本次为计划级授权，实际代码和测试结果尚未经独立验证。

最终裁决：approve-with-changes，批准进入 Phase 1 实施，剩余两项作为执行期强制关闭条件；下一轮直接提交实施证据进行验收。

Latest response




6.2 Sol High