"""scripts/kb/seed_store_sales.py — 真实数据种子（独立构造，不复用测试夹具）。

证据身份：ART 的 sha256 在生成时对 lesson 文档实算；claim 的 SUPPORTED 由
ART→CLM 的 SUPPORTS 边满足准入（kernel-contracts.transaction.admission）。
主张边界（PLAN-R2 B03-R2）：ART 的 authority_scope 显式声明该文档只能支撑
"lesson 记录的 LB 回执数字"，不支撑机制因果或未来任务适用性。版本身份（R3-02）：
recoverable_from=git + revision=lesson 文档最后修改 commit 的 40 位对象 id（不可变）；
validate 校验 sha256(git show revision:path) == 记录 sha256。seed 运行前提：该文档
工作树与 revision 内容一致（git status 对该路径干净）。
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import kb_commit  # noqa: E402
import ledger  # noqa: E402

LESSON = ROOT / "docs" / "ml-agent-memory" / "lessons" / "store-sales-ffill-fix.md"
LESSON_REL = "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md"


def _git_revision(rel):
    out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", rel],
                         capture_output=True, text=True)
    rev = out.stdout.strip()
    if out.returncode != 0 or len(rev) != 40:
        raise SystemExit("cannot resolve git revision for %s: %s" % (rel, out.stderr.strip()))
    return rev


def build_plan():
    lesson_sha = hashlib.sha256(LESSON.read_bytes()).hexdigest()
    entities = [
        {"id": "SCP:store-sales:ffill-fix", "type": "Scope",
         "applicability": "Kaggle 时序竞赛的 lag 特征管线",
         "exclusions": "非时序表格任务；test 集无滞后真值的场景"},
        {"id": "MET:store-sales:rmsle", "type": "MetricDefinition", "name": "RMSLE",
         "direction": "minimize", "aggregation": "mean", "failure_policy": "error"},
        {"id": "VAL:store-sales:public-lb", "type": "ValidationProtocol",
         "split_strategy": "official_public_lb", "folds": "1",
         "leakage_guard": "Kaggle LB 为唯一真值来源"},
        {"id": "ART:store-sales:lesson-doc", "type": "EvidenceArtifact",
         "path": "docs/ml-agent-memory/lessons/store-sales-ffill-fix.md",
         "sha256": lesson_sha, "role": "LESSON_DOC",
         "recoverable_from": "git", "revision": _git_revision(LESSON_REL),
         "authority_scope": "记录 2024-08-15 当天 LB 提交回执数字（v1 2.67192 / v2 2.83107 / v3 1.90248）；不支撑机制因果或未来任务适用性"},
        {"id": "PLAN:store-sales:v3", "type": "ExperimentPlan",
         "ir_ref": "unrecorded-pre-v0.11", "content_hash": "unrecorded"},
        {"id": "RUN:store-sales:v3", "type": "ExperimentRun",
         "plan_ref": "PLAN:store-sales:v3", "run_kind": "RECONSTRUCTED"},
        {"id": "RES:store-sales:v1", "type": "MetricResult", "value": "2.67192",
         "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
         "direction": "minimize", "evidence_state": "AVAILABLE"},
        {"id": "RES:store-sales:v2", "type": "MetricResult", "value": "2.83107",
         "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
         "direction": "minimize", "evidence_state": "AVAILABLE"},
        {"id": "RES:store-sales:v3", "type": "MetricResult", "value": "1.90248",
         "protocol_ref": "VAL:store-sales:public-lb", "pool_id": "public-lb-2024",
         "direction": "minimize", "evidence_state": "AVAILABLE"},
        {"id": "CLM:store-sales:ffill-fix", "type": "Claim", "created_at": "2024-08-15",
         "statement": "v1→v3 ffill 修复使 Public LB 从 2.67192 改善至 1.90248（-0.77）",
         "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
         "limitations": "单一竞赛单一提交时刻的公开榜分数；证据为 lesson 文档记录的 LB 回执，未含 Private 复核",
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED"},
        {"id": "CLM:store-sales:zero-fill", "type": "Claim", "created_at": "2024-08-15",
         "statement": "用 sales=0 填充 lag 特征可改善 LB",
         "claim_type": "PERFORMANCE_CLAIM", "scope_ref": "SCP:store-sales:ffill-fix",
         "limitations": "仅 v2 单次对照", "lifecycle_status": "RETRACTED",
         "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED"},
    ]
    relations = [
        {"from": "RES:store-sales:v3", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v1", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "ART:store-sales:lesson-doc", "to": "CLM:store-sales:ffill-fix", "type": "SUPPORTS"},
        {"from": "RES:store-sales:v2", "to": "CLM:store-sales:zero-fill", "type": "REFUTES"},
        {"from": "RUN:store-sales:v3", "to": "RES:store-sales:v3", "type": "PRODUCES"},
        {"from": "RUN:store-sales:v3", "to": "PLAN:store-sales:v3", "type": "DEPENDS_ON"},
        {"from": "CLM:store-sales:ffill-fix", "to": "SCP:store-sales:ffill-fix", "type": "APPLIES_TO"},
    ]
    plan = {"transaction_id": "tx-seed-2026-12-26",
            "add_entities": entities, "add_relations": relations,
            # 真实链有 3 条 SUPPORTS 边 → UNSUPPORTED→SUPPORTED 准入通过；
            # zero-fill 有 RES:v2 的合格 REFUTES 边 → UNSUPPORTED→REFUTED 准入通过
            "support_updates": [
                {"id": "CLM:store-sales:ffill-fix", "field": "support_state",
                 "from": "UNSUPPORTED", "to": "SUPPORTED"},
                {"id": "CLM:store-sales:zero-fill", "field": "support_state",
                 "from": "UNSUPPORTED", "to": "REFUTED"}]}
    return plan


def main():
    out = ROOT / "kb" / "seed" / "seed-plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    plan["expected_base_sha"] = ledger.ledger_identity_sha()
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(plan, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
    result = kb_commit.apply_plan(plan)
    print(ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
