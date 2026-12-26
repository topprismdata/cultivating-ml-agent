#!/usr/bin/env python3
"""R04: nested LR stack over the public OOF super-bank (+ our R03 member) + honest partner blends.

Source bank: dariushafshar/s6e12-oof-super-bank (393 members, same SKF5-seed42 folds,
float32 logits; licences per members.csv). Recipe from LIT:s6e12:lucasbnas435-repo
(11_bank_stack 0.83785 / 12,14,16 partner blends -> LB 0.8395x) and bank README
(nested stack OOF 0.83784; public-board historically ~ +0.001).

Usage:  python scripts/run_r04_bank_stack.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "data" / "oof_bank"))
# load_bank.read_competition()/target() 需要比赛数据路径（adds_anything 内部调用 target()）
os.environ.setdefault("S6E12_DATA", str(PROJECT_ROOT / "data" / "raw"))

from utils.logging_utils import get_logger  # noqa: E402
from pipeline.validate import evaluation_gate  # noqa: E402

RUN_NAME = "R04_bank_stack"
BASELINE_CV = 0.835279
PARTNERS = [
    ("malyshevdanil", PROJECT_ROOT / "data" / "public_subs" / "malyshevdanil" / "submission.csv", 0.83953),
    ("goodpjw2008", PROJECT_ROOT / "data" / "public_subs" / "goodpjw2008" / "submission_stack_p4.csv", 0.83956),
]

start_time = time.time()
log = get_logger(RUN_NAME)


def logit(a, eps=1e-7):
    a = np.clip(np.asarray(a, np.float64), eps, 1 - eps)
    return np.log(a / (1 - a))


def main():
    from load_bank import load_bank, nested_stack, adds_anything, to_logit, N_TR, N_TE  # noqa
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score

    train = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "test.csv")
    assert len(train) == N_TR and len(test) == N_TE
    y = (train["attrition"].astype(str).str.lower() == "yes").to_numpy(np.int8)
    ids_te = test["id"].to_numpy()

    log.section("Stage 1: load bank (393 shared members)")
    names, O, T, info = load_bank(root=str(PROJECT_ROOT / "data" / "oof_bank"))
    log.info(f"  members={len(names)} O={O.shape} T={T.shape} ({time.time()-start_time:.0f}s)")

    log.section("Stage 2: nested stack over bank")
    r0 = nested_stack(O, y, T)
    log.metric("stack_oof_bank", round(r0["auc"], 6))
    log.info(f"  fold aucs={np.round(r0['fold_aucs'], 6).tolist()} C={r0.get('C')}")

    log.section("Stage 3: + our R03 member")
    z_r03 = None
    m3 = PROJECT_ROOT / "outputs" / "metrics" / "metrics_R03.json"
    o3 = PROJECT_ROOT / "outputs" / "oof" / "oof_R03.csv"
    if m3.exists() and o3.exists():
        m3d = json.loads(m3.read_text(encoding="utf-8"))
        w = m3d["blend_weights"]
        o3df = pd.read_csv(o3)
        z_r03 = w[0] * to_logit(o3df["lr"].to_numpy()) + w[1] * to_logit(o3df["lgb"].to_numpy()) \
            + w[2] * to_logit(o3df["xgb"].to_numpy())
        assert len(z_r03) == N_TR
        report = adds_anything(z_r03)
        log.info(f"  adds_anything: {report.get('text', '')}"[:300])
        O2 = np.column_stack([O, z_r03.astype(np.float32)])
        T2 = np.column_stack([T, np.zeros((N_TE, 1), np.float32)])
        # test-side member logit: fold models already averaged in R03 submission probs;
        # recompute from saved submission file if present
        sub3 = PROJECT_ROOT / "outputs" / "submissions" / "submission_r03_te_glm.csv"
        if sub3.exists():
            s3 = pd.read_csv(sub3)
            s3 = s3.set_index("id").loc[ids_te]
            T2[:, -1] = to_logit(s3["attrition"].to_numpy()).astype(np.float32)
            r1 = nested_stack(O2, y, T2)
            log.metric("stack_oof_bank_r03", round(r1["auc"], 6))
        else:
            r1 = r0
    else:
        r1 = r0

    stack_oof, stack_test = r1["oof"], r1["test"]
    log.metric("stack_oof", round(r1["auc"], 6))
    evaluation_gate(r1["auc"], cv_std=float(np.std(r1["fold_aucs"])), baseline_score=BASELINE_CV,
                    metric_direction="maximize", min_improvement=0.0, max_cv_std_ratio=0.1)

    log.section("Stage 4: partner rank blends")
    stack_prob = 1.0 / (1.0 + np.exp(-stack_test))
    written = []
    for tag, path, partner_lb in PARTNERS:
        if not path.exists():
            log.info(f"  skip {tag}: {path.name} missing")
            continue
        p = pd.read_csv(path)
        p = p.set_index("id").loc[ids_te]
        pp = p["attrition"].to_numpy(dtype=np.float64)
        for w in (0.05, 0.10):
            blend = (1 - w) * rankdata(stack_prob) / len(pp) + w * rankdata(pp) / len(pp)
            out = PROJECT_ROOT / "outputs" / "submissions" / f"submission_r04_{tag}_w{int(w*100):02d}.csv"
            pd.DataFrame({"id": ids_te, "attrition": blend}).to_csv(out, index=False)
            written.append({"partner": tag, "partner_lb": partner_lb, "w": w,
                            "file": str(out.relative_to(PROJECT_ROOT))})
            log.info(f"  wrote {out.name} (w={w}, partner_lb={partner_lb})")

    out_stack = PROJECT_ROOT / "outputs" / "submissions" / "submission_r04_stack.csv"
    pd.DataFrame({"id": ids_te, "attrition": stack_prob}).to_csv(out_stack, index=False)
    oof_path = PROJECT_ROOT / "outputs" / "oof" / "oof_R04_stack.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": train["id"], "y": y, "stack": stack_oof}).to_csv(oof_path, index=False)

    metrics = {"run": RUN_NAME, "bank_members": len(names),
               "stack_oof_bank": round(r0["auc"], 6),
               "stack_oof_bank_r03": (round(r1["auc"], 6) if r1 is not r0 else None),
               "fold_aucs": np.round(r1["fold_aucs"], 6).tolist(),
               "baseline_cv": BASELINE_CV, "partner_blends": written,
               "elapsed_sec": round(time.time() - start_time, 1),
               "artifacts": {"submission_stack": str(out_stack.relative_to(PROJECT_ROOT)),
                             "oof": str(oof_path.relative_to(PROJECT_ROOT))}}
    mpath = PROJECT_ROOT / "outputs" / "metrics" / "metrics_R04.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info(f"  wrote {out_stack.name}, {mpath.name} ({metrics['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
