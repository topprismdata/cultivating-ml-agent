"""tests/test_kb_seed_real.py — 真实冻结样本验收（独立于单元夹具）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))

import ledger  # noqa: E402
import query  # noqa: E402
import validate as val  # noqa: E402
import ontology as onto_mod  # noqa: E402


def test_real_seed_chain_complete_and_clean():
    """前提：T8 已运行 seed_store_sales.py 入库。断言真实账本（KB_ROOT 缺省=仓库）。"""
    ldg = ledger.load_ledger()
    onto = onto_mod.load_ontology()
    vocab = onto_mod.load_state_vocab()
    assert not val.has_hard(val.validate_ledger(ldg, onto, vocab))
    assert "ART:store-sales:lesson-doc" in ldg.entities
    plan = json.loads((ROOT / "kb" / "seed" / "seed-plan.json").read_text(encoding="utf-8"))
    art = next(e for e in plan["add_entities"] if e["id"] == "ART:store-sales:lesson-doc")
    assert ldg.entities["ART:store-sales:lesson-doc"]["sha256"] == art["sha256"]
    assert ldg.entities["ART:store-sales:lesson-doc"]["recoverable_from"] == "git"
    assert "不支撑" in ldg.entities["ART:store-sales:lesson-doc"]["authority_scope"]
    rev = ldg.entities["ART:store-sales:lesson-doc"]["revision"]
    assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)
    chain = query.support_chain(ldg, "CLM:store-sales:ffill-fix")
    assert chain[0] == "CHAIN_STATUS: CHAIN_COMPLETE"
    # 真实账本会随框架使用持续增长：只断言该 claim 的可见性规则，不锁死全量集合
    visible = query.default_visible_claim_ids(ldg)
    assert "CLM:store-sales:ffill-fix" in visible
    assert "CLM:store-sales:zero-fill" not in visible  # RETRACTED + REFUTED
