# VQC Self-Research Design (2026-12-28)

> Status: SPEC DRAFT — for review. All numbers pinned from official verifiers / public notebooks.

## Mission

User mandate: **自研 (self-built) or it's meaningless. Deep paper study. Target #1 (LB 38.085).**
Current best: LB 33.97 (60549148, PENDING). Quota: 5/day, resets ~06:00 UTC.

## Verified state of the art (from official verifier runs + public notebooks)

### Cost model (score = geomean of ref_cost/cost over 3 tasks)

score = (Q_inv·C_inv · Q_dqi²·R(ε)·T_dqi · λ_eff·T_chem·Q_chem)^(-1/3) × const

Lever prices (per public notebook "Past the One-Norm Kink", cross-checked):
| lever | Δscore |
|---|---|
| invsqrt 36→35 qubits | **+0.317 GM** |
| invsqrt 1 toffoli/shot | +0.0067 |
| chem C45→44 (81 toff) | +0.0707 |
| chem λ_eff −0.001 | +0.0002 |
| dqi 900→899 qubits | +0.0249 |
| dqi 1 toffoli/shot | +0.00004 |

To reach 38.085 from 33.97: geomean ×1.121 needed.

### Per-task current bests (public lineage, all SHA-pinned)

| task | cost | source |
|---|---|---|
| invsqrt | 58,543.46 (36q, 1387.16 T/shot) | Borrun C10 `124b6f0b` |
| DQI | 3.0497e11 (900q) | Mingkang Yan `316ce3d9` |
| chem | 12,872 T, 45C, λ_eff 46.8614 (notebook v43) | notes_k refit |

### Saturation state (why naive levers are dead)

- chem: **four-gate saturation** — err1=err2=0.02−4e−11 (both at tolerance), E_gap=floor+2e−11, Λ=282.43. Five community refits moved λ_eff by <1e−3 total.
- invsqrt 36q: bit-serial phase design; 33 fine rotations, q19/q20 concentration, ~42 toff/bit. 0.9988 worst_error/tol margin — **private-salt fragility** documented by alex chilton notebook.
- DQI 900q: 77 toff/position; marginal lever (+0.00004/toff) hopeless; only structural qubit reduction matters.

### The one-norm kink (the core research object)

Λ₂ = ¼Σ_ρc(Σ_b|w_ρbc| + |W_ρc|)² has **kinks at w=0 entries** (thousands within 1e−6 of zero at optimum). Gradient methods (SQP/Newton-CG/L-BFGS-B) stall. notes_k's smoothing continuation (√(w²+ε²)−ε + Gauss-Newton gate restoration) got 46.8656→46.8614 (Δ 0.0042 = +0.001 score).

**Research question Q1**: is 46.86 the true constrained optimum, or an artifact of the continuation path? R10 team (Michael Rustad) reached λ_eff 47.549 at C44 with merged groups (different basin). The kink structure suggests multiple basins exist.

**Measured kink structure** (c3397 table, 2026-12-28): 98.0% of the 51,435 W entries sit inside their group's OWL-QN kink width κ_rc = (E_gap/λ_eff)·l1_rc/2; they carry **52.1% of the Λ₂ l1-mass**; 11,545 entries are exactly zero; median |w| = 0.0027 vs typical κ = 0.061. Λ₂ = 268.5 of Λ = 282.4. **The kink is the interior of the optimum, not a boundary artifact** — the notes_k continuation is pinned because the pinned entries pay their full κ in λ_eff to leave zero.

**Research question Q2'**: does ℓ1-splitting (w=p−q, p,q≥0) actually escape? At a true kink-interior optimum, the split problem has a *linear* objective in each split block — the same KKT pinning reappears as p_i·q_i = 0 complementarity. The escape must come from the *gate restoration coupling*: moving a pinned entry requires simultaneous err2/E_gap compensation. Interior-point methods handle this; kink-smoothing does not. This is a testable hypothesis (one run, ~hours on CPU).

**Research question Q3 (the 2.4× question)**: Λ floor is 49.0; current Λ=282.43. The R10 recipe shows merged groups at (10,129,60) → λ_eff 48.03 (worse than 46.86 lineage). The theoretical λ_eff floor (with Λ→49, E_gap→3.9149) is √(3.9149·(98−3.9149)) ≈ **19.19**. No public work attacks Λ₂ structure itself — all refits keep the (R,B,C) grid and slide weights. Is there a factorization family with fundamentally lower one-norm? (This is where 2.4× chem = +18 GM lives; also where the competition's "own circuit" bonus and prize rules demand self-built work anyway.)

### Measured: C44 basin-jump (2026-12-28, official verifier)

The cheapest lever candidate — R10's C44 file (`lam47549_canon`, λ_eff 47.547, err2 19.99 mHa) — measured against our submitted c3397 (45C, λ_eff 46.862, T 12,836, Q 405, cost **243.6M**):

| build | cost | T | Q | vs c3397 |
|---|---|---|---|---|
| c3397 (ours, 45C) | **243,616,337** | 12,836 | 405 | — |
| C44 @ J=5 (README recipe) | 619,107,231 | 30,281 | 430 | **×2.54 worse** |
| C44 @ J=7 (max_batch) | 519,911,464 | 24,517 | 446 | ×2.13 worse |

**Verdict**: the "C−1 = +0.07 GM" lever price is conditional on compiling C44 with the *exact tensor lookup* compiler (mrmeows lineage, which the c3397 loaders already use). With the banked-QROM compilers we have locally, C44's lower λ_eff is swamped by 2× more Toffoli. To realize the lever we must port the C44 words into the exact-lookup compiler — a D3-class task, not a data swap. The notebook's marginal-price table stays valid; the free lunch does not exist.

### Salt fragility (alex chilton notebook)

Same circuit, different salt → different score; one FAIL member = whole submission 0. 33.97 invsqrt is at 0.9987 worst_error/tol. **Every self-built artifact must target worst_error/tol ≤ 0.95 across all salts** — verified by sampling salts locally before submission.

## Self-research directions (ranked by expected value × feasibility)

### D1 (P0): invsqrt bit-serial generator from scratch
Why P0: 36→35 qubits = +0.317 GM; the 36q frontier is "direction identified but unfinished" (competition hosts' own note); full integer-phase model is exactly computable in seconds on 3.1M x; complete closed loop achievable in days.
Paper line: fixed-point Newton-Raphson iteration structure (Barlow 2026 - arXiv:2506.05923 "efficient quantum inverse square root"), plus Cuccaro/PP-adder variants for the multiply-add chain.
Plan: own kickmix builder (not the public one), exact integer phase budget per x, exhaustive search over shift-schedule × rotation-synthesis choices. Verify with official verifier + 5-salt sampling before any submission.

### D2 (P0, parallel): chem Λ₂ attack — ℓ1 variable-splitting at the gates
Reformulate: minimize λ_eff(w,W) s.t. err1≤0.02−δ, err2≤0.02−δ, E_gap≥floor+δ, w = p − q, p,q ≥ 0. Kink-free by construction. Interior-point or ADMM on the split variables; compare against notes_k's best 46.8614 from the same start.
If we reach λ_eff ≤ 46.80 → +0.007 GM; if we find a basin jump (like R10's merged groups but in the split space) → potentially much more.
Feasibility: 51,840→103,680 dims but kink-free; PyTorch autograd on 1143×1143 Gram blocks (the public model, already extracted from notebook cell 11) runs at 1-2 s/iter on CPU.

### D3 (P1): chem loader Boolean synthesis (angles 6414/12872 T)
The public compiler (mrmeows lookup, marculera four-address) is at 12,872 T for 15 loaders. Borrun C10 already does "one CCX fewer per loader". Own contribution: exact QSAT/MILP minimization of the per-loader Toffoli count under ≤128 qubits (QAOA-style local search over gate factorizations). Realistic: −5..−10% T = +0.09..0.17 GM.
### D4 (P1): DQI structural qubit reduction
900q = 840 work + 60 ancilla. Public decomposition: EEA over GF(2^12) + Chien search. Papers: [citation to be pinned from an actual search before D4 starts — no unverified arXiv numbers in this spec]. If we can drop 20 ancillas → +0.5 GM. Risky; needs full understanding of the public decoder lineage first.

### D5 (P2, exploratory): the Λ₂=49 attack (Q3 above)
The only path to >2× chem. Requires rethinking the factorization family itself (merged-group was one such move: R=10 < R=65 baseline). Approach: learn a generator (small MLP) for (R,B,C)-family factorizations with one-norm penalty, trained on FeMoCo FCIDUMP, with the verifier's exact gates as the training loss. 40 GPU-hours on Kaggle P100. High risk, existential payoff.

## Execution order (2-week horizon, 5 submissions/day budget)

1. **Day 1-2**: D1 skeleton — integer phase model + own builder + 36q reproduction of the public frontier as correctness gate.
2. **Day 1-2 (parallel)**: D2 reshaped per measurement — first basin-jumps (port C44/C46 words into the exact-lookup compiler; merged-group refits at other (R,B,C)), *then* decide whether ℓ1-splitting within the 46.86 basin is worth it. Same-basin grinding is deprioritized: the kink measurement (98% pinned, 52% of l1-mass) predicts it stalls.
3. **Day 3-5**: D1 push to 35q; D2 basin exploration.
4. **Day 5-7**: assemble best package (D1+D2), 5-salt verify, submit.
5. **Day 7+**: D3/D4; D5 if D2 shows basin structure.

## Kill criteria (preregistered)

- D1: if 35q model hits worst_error/tol > 0.95 across all salts after exhaustive phase-budget search → revert to 36q+delta_bits tricks; if still >0.95 → D1 paused.
- D2: if 100k optimizer steps from notes_k endpoint cannot reach λ_eff ≤ 46.85 → the kink is the true optimum in this basin; pivot D2 to basin-jump search only.
- D5: if GPU-trained generator cannot produce a (R,B,C) family with Λ₂ ≤ 100 at err2 ≤ 20 mHa within 40 GPU-hours → close D5 permanently.

## Verification protocol (every artifact)

1. Official verifier (exact, shots_per_x=1) — must PASS.
2. 5-salt sampling (20M shots each) — worst_error/tol ≤ 0.95, no salt FAIL.
3. Submission cost prediction vs official verifier score — must match to <0.1%.
4. Full provenance: our builder commit SHA + model weights hash + verifier JSON in ledger.
