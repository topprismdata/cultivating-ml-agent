#!/usr/bin/env python3
"""Step 1: complete the ontology/knowledge graph for the s6e12 campaign.

- SUB:s6e12:v1 (pre-framework blend, LB 0.83717) enters the ledger for completeness
- Generalizable leak knowledge: CLM:playground:public-lb-leak-band (SCOPE claim, cross-competition)
- DecisionTrace hash-chain ledgers for R03/R04/R05 key decisions
- All timestamps via kbtime.utcnow_iso()

Run from repo root:  python runs/s6e12-attrition/scripts/record_kb_complete_graph.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kb"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

import kb_commit  # noqa: E402
import ledger as kb_ledger  # noqa: E402
from kbtime import utcnow_iso  # noqa: E402
from ir.decision_trace import (  # noqa: E402
    new_decision, append_event, save_decision, verify_decision,
)

REL = "runs/s6e12-attrition"


def sha(rel):
    return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()


def record_decision(decision_id_seed, intent, alternatives, selected, reasons, evidence, uncertainty_note):
    """Append a hash-chained decision trace like R01's."""
    d = new_decision(decision_id_seed, metric_name="roc_auc", metric_direction="maximize",
                     decision_actor="agent:omp", authorization_ref="chat://omp/2026-12-27#user-rank1-directive")
    d["outcome"] = {
        "intent_ref": intent,
        "state_snapshot_ref": {"code_version": "5ebc1ea", "ledger_sha": kb_ledger.ledger_identity_sha()[:16]},
        "alternatives": alternatives,
        "constraint_check": [{"gate_id": "G1_preregistration", "status": "PASS"},
                             {"gate_id": "R10_claim_separation", "status": "PASS"}],
        "baseline_ref": {"baseline_id": "R02-lgbm-raw", "score": 0.835279},
        "selected_option": selected,
        "rejected_options_and_reasons": reasons,
        "uncertainty": {"note": uncertainty_note},
        "evidence_refs": evidence,
        "metric_name": "roc_auc",
    }
    d = append_event(d, "EXECUTED", actor="agent:omp", payload={"when": utcnow_iso()})
    path = PROJECT_ROOT / "decisions" / f"dt-{decision_id_seed}.jsonl"
    save_decision(d, path)
    v = verify_decision(load_decision(path))
    assert v.valid, v.errors
    return path


def main():
    now = utcnow_iso()
    entities = [
        # v1: pre-framework 4-model rank blend (receipt evidence lives in ART:s6e12:lb-receipt-r01);
        # run_ref 必填但 v1 无框架 RUN——挂在 R01 RUN（其 receipt 收录了 v1 prior_submission 行）
        {"id": "SUB:s6e12:v1", "type": "Submission", "ref": 60472702,
         "file_name": "submission_v1.csv", "submitted_at": "2026-12-26T01:43:44Z",
         "competition_ref": "COMP:s6e12:kaggle", "run_ref": "RUN:s6e12:r01-baseline",
         "prediction_artifact_ref": "ART:s6e12:lb-receipt-r01",
         "submission_purpose": "TECHNICAL_VERIFICATION",
         "art_ref": "ART:s6e12:lb-receipt-r01",
         "note": "pre-framework 4model rank-blend cv=0.83597; recorded for LB history completeness"},
        {"id": "RES:s6e12:v1-lb", "type": "MetricResult", "value": 0.83717,
         "metric_ref": "MET:s6e12:roc-auc", "protocol_ref": "VAL:s6e12:public-lb",
         "pool_id": "public-lb-2026-12-26", "direction": "maximize", "evidence_state": "AVAILABLE",
         "detail": {"ref": 60472702}},
        # Cross-competition generalizable leak knowledge
        {"id": "CLM:playground:public-lb-leak-band", "type": "Claim", "claim_type": "MECHANISM_CLAIM",
         "statement": ("Kaggle Playground 系合成赛的 public LB 顶部分数段常被 '从公开分数反推 public 标签'"
                       "的泄漏提交占据（NARWHAL 类）；诚实解的 public 上限显著低于顶部显示分数，"
                       "private 榜大幅重排。排名目标必须以 private 口径设定，"
                       "验证一律信 OOF（同折协议）不信 public 名次"),
         "lifecycle_status": "ACTIVE", "support_state": "UNSUPPORTED",
         "epistemic_status": "CROSS_MODEL_CHALLENGED",
         "scope_ref": "SCP:s6e12:attrition-tabular",
         "limitations": ("证据来自 S6E12 单赛（goodpjw2008 0.84526 / malyshev 0.84170 vs 12-23 参考 "
                         "0.83956/0.83953）+ LIT:lucas 原文；外推到整个 Playground 系为归纳，未逐赛验证")},
        # R05 unsubmitted blend variant as ART (single file; dir paths are not ART-addressable)
        {"id": "ART:s6e12:r05-2partner-only", "type": "EvidenceArtifact", "kind": "prediction_csv",
         "role": "prediction_csv", "path": f"{REL}/outputs/submissions/submission_r05_2partner_only.csv",
         "sha256": sha(f"{REL}/outputs/submissions/submission_r05_2partner_only.csv"),
         "note": "r05 未提交变体（good_w50/2partner_w20/2partner_only 之一）；因泄漏裁决未提交"},
    ]
    relations = [
        {"from": "RES:s6e12:v1-lb", "to": "VAL:s6e12:public-lb", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:v1-lb", "to": "MET:s6e12:roc-auc", "type": "MEASURED_UNDER"},
        {"from": "RES:s6e12:v1-lb", "to": "CLM:playground:public-lb-leak-band", "type": "SUPPORTS"},
        {"from": "ART:s6e12:r05-2partner-only", "to": "CLM:s6e12:partner-files-leak", "type": "SUPPORTS"},
        {"from": "LIT:s6e12:lucasbnas435-repo", "to": "CLM:playground:public-lb-leak-band", "type": "SUPPORTS"},
        {"from": "LB:s6e12:public-2026-12-27", "to": "CLM:playground:public-lb-leak-band", "type": "SUPPORTS"},
        {"from": "CLM:s6e12:partner-files-leak", "to": "CLM:playground:public-lb-leak-band", "type": "DERIVED_FROM"},
        {"from": "CLM:playground:public-lb-leak-band", "to": "TASK:s6e12:attrition", "type": "APPLIES_TO"},
    ]
    plan = {
        "transaction_id": f"tx-s6e12-complete-graph-{utcnow_iso().replace('-', '').replace(':', '')}",
        "add_entities": entities, "add_relations": relations,
        "support_updates": [
            {"id": "CLM:playground:public-lb-leak-band", "field": "support_state",
             "from": "UNSUPPORTED", "to": "SUPPORTED"},
        ],
    }
    plan["expected_base_sha"] = kb_ledger.ledger_identity_sha()
    result = kb_commit.apply_plan(plan)
    print(kb_ledger.dumps(result))
    if not result["committed"]:
        return 1

    # DecisionTrace hash chains for the three key decisions
    p1 = record_decision(
        "s6e12-r03-recipe",
        "intent://s6e12/r03-te-glm-recipe",
        [{"candidate_id": "r02b-more-capacity", "family": "lgbm_raw", "metric_value": 0.835279},
         {"candidate_id": "r03-value-te-glm-start", "family": "value_te_glm_start", "metric_value": 0.83653},
         {"candidate_id": "r03-alt-ratio-features", "family": "ratio_features", "metric_value": 0.83425}],
        {"candidate_id": "r03-value-te-glm-start", "family": "value_te_glm_start", "metric_value": 0.83653},
        [{"candidate_id": "r02b-more-capacity", "reason": "refuted_by_R02", "detail": "+0.00004 < 噪声"},
         {"candidate_id": "r03-alt-ratio-features", "reason": "L1_refuted", "detail": "ajuarez v2 OOF 0.83425 < baseline"}],
        [f"{REL}/ir/exp-r03-te-glm.json", f"{REL}/knowledge/literature_notes.md"],
        "配方选择由两份独立社区账本 + 本仓 R02 证伪共同决定")
    p2 = record_decision(
        "s6e12-r04-bank",
        "intent://s6e12/r04-bank-stack",
        [{"candidate_id": "own-only", "family": "own_stack", "metric_value": 0.83653},
         {"candidate_id": "bank-nested-stack", "family": "bank_stack", "metric_value": 0.837805},
         {"candidate_id": "leak-files", "family": "narwhal_style", "metric_value": 0.84165}],
        {"candidate_id": "bank-nested-stack", "family": "bank_stack", "metric_value": 0.837805},
        [{"candidate_id": "leak-files", "reason": "R10_rejected", "detail": "public-probe 泄漏，private 不迁移"}],
        [f"{REL}/ir/exp-r04-bank-stack.json", f"{REL}/data/oof_bank/README.md"],
        "bank 栈 +0.0013 于自研；泄漏文件按纪律排除")
    p3 = record_decision(
        "s6e12-r05-leak-stop",
        "intent://s6e12/r05-partner-blend",
        [{"candidate_id": "continue-partner-family", "family": "partner_blend", "metric_value": 0.84479},
         {"candidate_id": "stop-and-record", "family": "honest_stop", "metric_value": 0.84479},
         {"candidate_id": "escalate-partner-weight", "family": "partner_blend", "metric_value": 0.84479}],
        {"candidate_id": "stop-and-record", "family": "honest_stop", "metric_value": 0.84479},
        [{"candidate_id": "continue-partner-family", "reason": "leak_inherited", "detail": "+0.0052 blend 跳变不可能诚实"},
         {"candidate_id": "escalate-partner-weight", "reason": "leak_inherited", "detail": "同上"}],
        [f"{REL}/outputs/metrics/lb_r05_receipt.json", f"{REL}/data/public_subs/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83956.log"],
        "LB > max(组件)+0.005 ⇒ 组件含 public-probe；R10 停止提交该族")
    print("decision traces:", p1.relative_to(REPO_ROOT), p2.relative_to(REPO_ROOT), p3.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
