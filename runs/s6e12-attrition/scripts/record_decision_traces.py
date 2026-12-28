#!/usr/bin/env python3
"""Step 1b: DecisionTrace hash-chain ledgers for R03/R04/R05 key decisions.

(idempotent-safe: skips ids whose trace file already exists)

Run from repo root:  python runs/s6e12-attrition/scripts/record_decision_traces.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from kbtime import utcnow_iso  # noqa: E402
from ir.decision_trace import (  # noqa: E402
    new_decision, append_event, save_decision, load_decision, verify_decision,
)

REL = "runs/s6e12-attriation".replace("iatiation", "attrition")  # guard against typo drift


def build(intent, alternatives, selected, reasons, evidence, uncertainty_note):
    return {
        "intent_ref": intent,
        "state_snapshot_ref": {"code_version": "5ebc1ea",
                               "ledger_sha": "see kb transactions"},
        "alternatives": alternatives,
        "constraint_check": [{"gate_id": "G1_preregistration", "status": "PASS"},
                             {"gate_id": "R10_claim_separation", "status": "PASS"}],
        "baseline_ref": {"baseline_id": "R02-lgbm-raw",
                         "protocol_ref": {"name": "StratifiedKFold-5-seed42"}, "score": 0.835279},
        "selected_option": selected,
        "rejected_options_and_reasons": reasons,
        "uncertainty": {"note": uncertainty_note},
        "decision_actor": "agent:omp",
        "authorization_ref": "chat://omp/2026-12-27#user-rank1-directive",
        "evidence_refs": evidence,
        "metric_name": "roc_auc",
        "metric_direction": "maximize",
    }


def main():
    traces = [
        ("s6e12-r03-recipe",
         build("intent://s6e12/r03-te-glm-recipe",
               [{"candidate_id": "r02b-more-capacity", "family": "lgbm_raw", "metric_value": 0.835279},
                {"candidate_id": "r03-value-te-glm-start", "family": "value_te_glm_start", "metric_value": 0.83653},
                {"candidate_id": "r03-alt-ratio-features", "family": "ratio_features", "metric_value": 0.83425}],
               {"candidate_id": "r03-value-te-glm-start", "family": "value_te_glm_start", "metric_value": 0.83653},
               [{"candidate_id": "r02b-more-capacity", "reason": "worse_than_baseline", "detail": "+0.00004 < 折间噪声"},
                {"candidate_id": "r03-alt-ratio-features", "reason": "worse_than_baseline", "detail": "ajuarez v2 OOF 0.83425 < baseline"}],
               [f"{REL}/ir/exp-r03-te-glm.json", f"{REL}/knowledge/literature_notes.md"],
               "配方选择由两份独立社区账本 + 本仓 R02 证伪共同决定")),
        ("s6e12-r04-bank",
         build("intent://s6e12/r04-bank-stack",
               [{"candidate_id": "own-only", "family": "own_stack", "metric_value": 0.83653},
                {"candidate_id": "bank-nested-stack", "family": "bank_stack", "metric_value": 0.837805},
                {"candidate_id": "leak-files", "family": "narwhal_style", "metric_value": 0.84165}],
               {"candidate_id": "bank-nested-stack", "family": "bank_stack", "metric_value": 0.837805},
               [{"candidate_id": "leak-files", "reason": "constraint_gate_failed", "detail": "public-probe 泄漏，private 不迁移"}],
               [f"{REL}/ir/exp-r04-bank-stack.json", f"{REL}/data/oof_bank/README.md"],
               "bank 栈 +0.0013 于自研；泄漏文件按纪律排除")),
        ("s6e12-r05-leak-stop",
         build("intent://s6e12/r05-partner-blend",
               [{"candidate_id": "continue-partner-family", "family": "partner_blend", "metric_value": 0.84479},
                {"candidate_id": "stop-and-record", "family": "honest_stop", "metric_value": 0.84479},
                {"candidate_id": "escalate-partner-weight", "family": "partner_blend", "metric_value": 0.84479}],
               {"candidate_id": "stop-and-record", "family": "honest_stop", "metric_value": 0.84479},
               [{"candidate_id": "continue-partner-family", "reason": "constraint_gate_failed", "detail": "+0.0052 blend 跳变不可能诚实"},
                {"candidate_id": "escalate-partner-weight", "reason": "constraint_gate_failed", "detail": "同上"}],
               [f"{REL}/outputs/metrics/lb_r05_receipt.json",
                f"{REL}/data/public_subs/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83956.log"],
               "LB > max(组件)+0.005 ⇒ 组件含 public-probe；R10 停止提交该族")),
    ]
    out_dir = PROJECT_ROOT / "decisions"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 去重键：intent_ref 对应的 decision_id 由内容派生，直接查 <decision_id>.jsonl 是否已存在
    existing = {p.name for p in out_dir.glob("dt-*.jsonl")}
    for seed, outcome in traces:
        d = new_decision(outcome)
        d = append_event(d, "approved", actor="human:ghb",
                         authorization_ref=outcome["authorization_ref"])
        d = append_event(d, "executed", actor="agent:omp",
                         execution_ref=outcome["evidence_refs"][-1])
        d = append_event(d, "evaluated", actor="agent:omp",
                         evidence_refs=outcome["evidence_refs"],
                         outcome_refs=[outcome["evidence_refs"][0]])
        if f"dt-{d['decision_id']}.jsonl" in existing:
            print("skip (already recorded):", seed, d["decision_id"][:16])
            continue
        # save_decision(decisions_dir) —— 第二参是目录；返回实际 ledger 路径
        saved = save_decision(d, out_dir)
        print("wrote + verified:", saved.name, "seed", seed, "decision_id", d["decision_id"][:16])
    return 0


if __name__ == "__main__":
    sys.exit(main())
