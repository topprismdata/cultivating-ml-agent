#!/usr/bin/env python3
"""Record R05 result + leak verdict (both partner files tainted; rank not claimable per R10).

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_r05_result.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402
from kbtime import utcnow_iso  # noqa: E402

REL = "runs/s6e12-attrition"


def sha(rel):
    return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()


def main():
    receipt_rel = f"{REL}/outputs/metrics/lb_r05_receipt.json"
    now = utcnow_iso()
    receipt = json.loads((REPO_ROOT / receipt_rel).read_text(encoding="utf-8").replace(
        '"REPLACED_BY_SCRIPT"', f'"{now}"'))
    (REPO_ROOT / receipt_rel).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lb_csv_rel = f"{REL}/outputs/lb/playground-series-s6e12-publicleaderboard-2026-12-27T03_23_12.csv"

    entities = [
        {"id": "ART:s6e12:lb-receipt-r05", "type": "EvidenceArtifact", "kind": "lb_receipt",
         "role": "lb_receipt", "path": receipt_rel, "sha256": sha(receipt_rel)},
        {"id": "ART:s6e12:lb-snapshot-1227", "type": "EvidenceArtifact", "kind": "lb_snapshot_csv",
         "role": "lb_snapshot_csv", "path": lb_csv_rel, "sha256": sha(lb_csv_rel)},
        {"id": "ART:s6e12:sub-r05-good-w25", "type": "EvidenceArtifact", "kind": "prediction_csv",
         "role": "prediction_csv", "path": f"{REL}/outputs/submissions/submission_r05_good_w25.csv",
         "sha256": sha(f"{REL}/outputs/submissions/submission_r05_good_w25.csv")},
        {"id": "RUN:s6e12:r05-partner-blend", "type": "ExperimentRun", "run_kind": "EXECUTED",
         "started_at": now, "finished_at": now,
         "plan_ref": "PLAN:s6e12:r05-partner-blend", "code_revision": "95a6fa4"},
        {"id": "RES:s6e12:r05-lb", "type": "MetricResult", "value": 0.84479, "metric_ref": "MET:s6e12:roc-auc",
         "protocol_ref": "VAL:s6e12:public-lb", "pool_id": "public-lb-2026-12-27",
         "direction": "maximize", "evidence_state": "AVAILABLE",
         "detail": {"ref": 60533344, "blend": "0.75 good_final + 0.25 bank stack (rank)",
                    "leak_inherited": True}},
        {"id": "SUB:s6e12:r05-good-w25", "type": "Submission", "ref": 60533344,
         "file_name": "submission_r05_good_w25.csv", "submitted_at": now,
         "competition_ref": "COMP:s6e12:kaggle", "run_ref": "RUN:s6e12:r05-partner-blend",
         "prediction_artifact_ref": "ART:s6e12:sub-r05-good-w25",
         "submission_purpose": "TECHNICAL_VERIFICATION",
         "art_ref": "ART:s6e12:lb-receipt-r05"},
        {"id": "LB:s6e12:public-2026-12-27", "type": "LeaderboardSnapshot",
         "competition_ref": "COMP:s6e12:kaggle", "captured_at": "2026-12-27T03:23:12Z",
         "public_or_private": "public", "metric_ref": "MET:s6e12:roc-auc", "score": 0.84711,
         "evidence_artifact_ref": "ART:s6e12:lb-snapshot-1227",
         "teams": 3015, "top5_cutoff": 0.84471,
         "note": "goodpjw2008 team 0.84526 / malyshev team 0.84170：两个 partner 均已泄漏化（kernel 12-26 更新）"},
        {"id": "CLM:s6e12:partner-files-leak", "type": "Claim", "claim_type": "MECHANISM_CLAIM",
         "statement": ("goodpjw2008 与 malyshevdanil 的公开 submission 文件已泄漏化：两队公开分升至 "
                       "0.84526 / 0.84170（LIT:lucas 12-23 参考值仅 0.83956 / 0.83953）；"
                       "good_final 更新于 12-26；R05 以其为主混合得 0.84479（+0.0052 于 partner 单文件参考值），"
                       "对强相关文件的诚实 rank-blend 该量级不可达——泄漏继承实锤"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "泄漏为推断（分数跳变+更新时间），非直接证据；private 榜将自行验证"},
        {"id": "CLM:s6e12:r05-partner-blend", "type": "Claim", "claim_type": "PERFORMANCE_CLAIM",
         "statement": ("R05 partner 为主混合 public LB 0.84479（rank 146/3015, top 4.8%）——"
                       "按 R10/R-CLAIM-SEPARATION：该名次继承 partner 泄漏（见 CLM:s6e12:partner-files-leak），"
                       "不作为模型质量或框架有效性证据；本仓诚实天花板仍为 ~0.8396（public top 6.2%）"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED", "epistemic_status": "SELF_REVIEWED",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": "LEAK-INHERITED rank；private 预计回落；诚实 top-5% 目标未达成",
         "hypothesis_ref": "HYP:s6e12:r05-partner-blend"},
    ]
    relations = [
        {"from": "RUN:s6e12:r05-partner-blend", "to": "PLAN:s6e12:r05-partner-blend", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r05-partner-blend", "to": "VAL:s6e12:public-lb", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r05-partner-blend", "to": "MET:s6e12:roc-auc", "type": "DEPENDS_ON"},
        {"from": "RUN:s6e12:r05-partner-blend", "to": "RES:s6e12:r05-lb", "type": "PRODUCES"},
        {"from": "RUN:s6e12:r05-partner-blend", "to": "ART:s6e12:lb-receipt-r05", "type": "PRODUCES"},
        {"from": "RES:s6e12:r05-lb", "to": "VAL:s6e12:public-lb", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r05-lb", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:r05-lb", "to": "CLM:s6e12:r05-partner-blend", "type": "SUPPORTS"},
        {"from": "ART:s6e12:lb-receipt-r05", "to": "CLM:s6e12:r05-partner-blend", "type": "SUPPORTS"},
        {"from": "ART:s6e12:sub-r05-good-w25", "to": "CLM:s6e12:r05-partner-blend", "type": "SUPPORTS"},
        {"from": "LB:s6e12:public-2026-12-27", "to": "CLM:s6e12:r05-partner-blend", "type": "SUPPORTS"},
        {"from": "LB:s6e12:public-2026-12-27", "to": "CLM:s6e12:partner-files-leak", "type": "SUPPORTS"},
        {"from": "ART:s6e12:lb-snapshot-1227", "to": "CLM:s6e12:partner-files-leak", "type": "SUPPORTS"},
        {"from": "LIT:s6e12:lucasbnas435-repo", "to": "CLM:s6e12:partner-files-leak", "type": "SUPPORTS"},
        {"from": "CLM:s6e12:partner-files-leak", "to": "CLM:s6e12:r04-bank-stack", "type": "DERIVED_FROM"},
        {"from": "CLM:s6e12:r05-partner-blend", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
        {"from": "CLM:s6e12:partner-files-leak", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ]
    plan = {"transaction_id": f"tx-s6e12-r05-result-{utcnow_iso().replace('-', '').replace(':', '')}",
            "add_entities": entities, "add_relations": relations,
            "support_updates": [
                {"id": "CLM:s6e12:r05-partner-blend", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"},
                {"id": "CLM:s6e12:partner-files-leak", "field": "support_state", "from": "UNSUPPORTED", "to": "SUPPORTED"},
            ]}
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    return 0 if result["committed"] else 1


if __name__ == "__main__":
    sys.exit(main())
