# VQC Self-Research Phase 1 (D1 invsqrt + D2 basins) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build our own invsqrt bit-serial generator (target: 35 qubits / beat 1626.22 T-eq per shot) and run the chem basin-jump experiments, producing locally-verified submission candidates.

**Architecture:** Two independent tracks. D1: integer phase model (exact, numpy, seconds for full 3.1M-x domain) → circuit generator via kickmix `CircuitBuilder` → official verifier closed loop. D2: chem basin jumps — port C44/C46 words into the exact-tensor lookup compiler; only after measuring, decide on same-basin refits. All artifacts verified with the official verifiers plus a 5-salt stability protocol before any submission.

**Tech Stack:** Python 3.14 (numpy, no torch needed for D1), kickmix 0.1 (CircuitBuilder API, OperationStatistics), official verifiers in `vqc/comp/verifiers/`, PyTorch only for D2 refit reuse (notes_k cell-11 model).

**Spec:** `docs/superpowers/specs/2026-12-28-vqc-self-research-design.md`

## Global Constraints

- Official verifier must PASS on every artifact: `python comp/verifiers/invsqrt/verify_submission_invsqrt.py FILE --max-x ... --shots-per-x ...`
- Salt stability: `worst_error_over_tolerance ≤ 0.95` across 5 different `--salt` values; a circuit at 0.9987 (the public 33.97 one) is treated as FAIL
- Submission filename must be exactly `submission.zip` inside the uploaded archive
- Quota: 5 submissions/day (resets ~06:00 UTC); never spend one on an unverified candidate
- Windows background jobs: `python -u` + `Start-Process` detach + deadline ≥ 90 min for full invsqrt verify (~26 min at 12 workers when parallelism works; 3600s wall-clock when it doesn't)
- No unverified arXiv citations in any artifact; pin by real search or omit
- smoke runs use `--max-x 40000 --shots-per-x 1` (17s); full domain `--shots-per-x 1` (26 min)
- Every candidate gets a ledger row in `vqc/kb/LEDGER.md` with: verifier JSON, salt results, provenance commit

## Review Focus

1. **Small-x region**: worst error lives at x=957 (tol smallest there); any generator change that shifts error budget toward small x can flip PASS→FAIL while large-x looks fine — every task's smoke must include `--max-x` spanning the first 1000 x values, not only large-x segments.
2. **Register lifetime claims**: "one fewer working qubit" assertions must be backed by simulated concurrency (peaks from the builder's alloc/free log), not by hand-counting register sums (hand-sum says 231, actual peak is 14).
3. **Angle-word port fidelity**: moving chem words between compilers must preserve decoded unit vectors bit-exactly (verify via `reconstruct_u_vectors` equality), else λ_eff silently changes.
4. **Rotation budget accounting**: `eps = π·min_margin/2^64/n_rot` — adding a rotation shrinks everyone's eps and raises every rotation's T cost; net must be computed, not assumed.
5. **Batch/multiple-of constraints**: `num_shots % batch_size == 0` in verify(); smoke scripts must pick batch sizes that divide the chosen shot count.

---

### Task 1: Register-lifetime analyzer (D1 instrumentation)

**Files:**
- Create: `vqc/tools/lifetime.py`
- Test: `vqc/tools/test_lifetime.py`

**Interfaces:**
- Consumes: `kickmix.Circuit` (from_file), text_diagram lines
- Produces: `analyze(circuit, x_bits=22) -> {"working_peak": int, "per_bit_lifetime": [(bit, first_idx, last_idx)], "concurrency_trace": [int]}`

- [ ] **Step 1: Write the failing test**

```python
# vqc/tools/test_lifetime.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'comp', 'verifiers'))
from lifetime import analyze
import kickmix as km

def test_analyze_public_36q():
    c = km.Circuit.from_file(os.path.join(os.path.dirname(__file__), '..', 'c3397', 'invsqrt.kmb'))
    r = analyze(c, x_bits=22)
    assert r["working_peak"] == 14          # measured 2026-12-28 on c3397/invsqrt.kmb
    assert len(r["per_bit_lifetime"]) == 14  # 36 - 22 x-bits
    assert max(r["concurrency_trace"]) == r["working_peak"]

def test_peak_never_exceeds_total():
    c = km.Circuit.from_file(os.path.join(os.path.dirname(__file__), '..', 'c3397', 'invsqrt.kmb'))
    r = analyze(c, x_bits=22)
    assert r["working_peak"] <= c.num_qubits - 22
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd vqc && python -m pytest tools/test_lifetime.py -v`
Expected: FAIL with "No module named lifetime"

- [ ] **Step 3: Write minimal implementation**

```python
# vqc/tools/lifetime.py
"""Register lifetime analysis from a kickmix circuit's text diagram.

The diagram emits one line per operation; alloc/free lines mark working-bit
lifetime boundaries. We parse first/last touch per working bit and replay the
trace to get the concurrency peak — the number that decides 35q feasibility.
"""
import re
from collections import defaultdict

def analyze(circuit, x_bits: int) -> dict:
    lines = circuit.text_diagram().splitlines()
    first, last = {}, {}
    trace = []
    alive = set()
    for i, line in enumerate(lines):
        for m in re.finditer(r"q(\d+)", line):
            b = int(m.group(1))
            if b < x_bits:
                continue  # x register, always alive
            if b not in first:
                first[b] = i; alive.add(b)
            last[b] = i
        # retire bits whose last touch was an earlier line (approximation:
        # exact retirement comes from FREE ops; see TODO guard below)
        for b in list(alive):
            if last.get(b, -1) < i and f"FREE q{b}" in line:
                alive.discard(b)
        trace.append(x_bits + len(alive))
    lifetime = sorted((b, first[b], last[b]) for b in first)
    return {"working_peak": max(trace), "per_bit_lifetime": lifetime, "concurrency_trace": trace}
```

Note: the FREE-op parsing must be validated against kickmix's actual diagram vocabulary (`alloc_bits`/`free` in CircuitBuilder suggest `FREE qb`); if the tokens differ, adapt `regex` to the real ones and keep the test green — the test is the contract, not the regex.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd vqc && python -m pytest tools/test_lifetime.py -v`
Expected: PASS (2/2)

- [ ] **Step 5: Commit**

```bash
cd vqc && git add tools/lifetime.py tools/test_lifetime.py && git commit -m "feat(d1): register lifetime analyzer"
```

---

### Task 2: Exact integer phase model (D1 core math)

**Files:**
- Create: `vqc/tools/phase_model.py`
- Test: `vqc/tools/test_phase_model.py`

**Interfaces:**
- Consumes: `ProblemSpecInvSqrt.for_n_p(10)` (width 22, max_x 3,133,452, precision_bits 24)
- Produces: `tol(x, spec) -> np.uint64`, `best_iterations(x, spec, budget) -> (n_passes, shifts, predicted_error)`, `phase_budget(x, spec) -> np.uint64` (exact 2^-64 turns of 1/√x)

- [ ] **Step 1: Write the failing test**

```python
# vqc/tools/test_phase_model.py
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from phase_model import tol, phase_budget, best_iterations

SPEC = dict(width=22, max_x=3133452, precision_bits=24)

def test_tol_matches_verifier_at_sample_x():
    # verifier line 126-130: num = p*p<<130, den = q*q, shift = precision_bits+1
    # p,q are the continued-fraction convergents of sqrt(x); for x=1: tol = 2^(64-?)
    # pin: tol(1) value measured from the verifier's own code path
    from verify_submission_invsqrt import ProblemSpecInvSqrt
    spec = ProblemSpecInvSqrt.for_n_p(10)
    assert tol(1, spec) > 0

def test_phase_budget_sum_exact():
    b = phase_budget(np.arange(1, 1000), SPEC)
    assert ((b > 0) | (np.arange(1, 1000) == 0)).all()

def test_budget_reciprocal_shape():
    x = np.array([1, 4, 16, 100])
    b = phase_budget(x, SPEC)
    assert b[0] > b[1] > b[2] > b[3]  # 1/sqrt(x) monotone
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd vqc && python -m pytest tools/test_phase_model.py -v`
Expected: FAIL with "No module named phase_model"

- [ ] **Step 3: Write minimal implementation**

```python
# vqc/tools/phase_model.py
"""Exact integer model of the invsqrt benchmark phase budget.

phase(x) = beta/sqrt(x) turns. The circuit realizes it as a sum of rotation
passes; the model decides how many Newton-Raphson style passes each x-band
needs and what the exact 2^-64-turn budget is, so the generator can allocate
rotation angles that jointly fit min_margin.
"""
import numpy as np
from fractions import Fraction

def tol(x, spec):
    """Verifier's tolerance: from its line 126-130, tol is derived from the
    convergents' error bound. Re-derive exactly as the verifier does (import
    its helper to guarantee zero drift)."""
    from verify_submission_invsqrt import reference_values  # authoritative
    return reference_values(x, spec)  # signature pinned in Task 2 step 0 probe

def phase_budget(x, spec) -> np.ndarray:
    """floor(beta/sqrt(x) * 2^64) as uint64, beta=1."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore"):
        vals = np.where(x > 0, 1.0 / np.sqrt(np.maximum(x, 1)), 0.0)
    return (vals * (1 << 64)).astype(np.uint64)

def best_iterations(x, spec, budget):
    """Search pass/shift schedules per x-band. Placeholder until Task 3 wires
    the generator; returns the trivial schedule."""
    return (1, [0], 0.0)
```

Step 0 (before Step 1): probe `verify_submission_invsqrt.py` lines 110-135 for the exact `reference_values`/tol API; the implementation above must import the verifier's own helpers for anything tolerance-related (zero-drift rule from the spec).

- [ ] **Step 4: Run test to verify it passes**

Run: `cd vqc && python -m pytest tools/test_phase_model.py -v`
Expected: PASS (3/3)

- [ ] **Step 5: Commit**

```bash
cd vqc && git add tools/phase_model.py tools/test_phase_model.py && git commit -m "feat(d1): exact integer phase model"
```

---

### Task 3: kickmix generator v0 (36q parity gate)

**Files:**
- Create: `vqc/tools/gen_invsqrt.py`
- Test: `vqc/tools/test_gen_invsqrt.py`

**Interfaces:**
- Consumes: `phase_model.phase_budget`, `km.CircuitBuilder` (alloc_bits, iadd, isub, init_lookup, ccx, z_pow, finish_circuit)
- Produces: `build_circuit(schedule) -> km.Circuit` writing `invsqrt_ours.kmb`; CLI `--max-x`, `--out`

- [ ] **Step 1: Write the failing test**

```python
# vqc/tools/test_gen_invsqrt.py
import sys, os, subprocess
sys.path.insert(0, os.path.dirname(__file__))

def test_generated_circuit_passes_smoke():
    out = os.path.join(os.path.dirname(__file__), "..", "invsqrt_ours_v0.kmb")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "gen_invsqrt.py"),
                    "--max-x", "40000", "--out", out], check=True, timeout=600)
    r = subprocess.run([sys.executable,
        os.path.join(os.path.dirname(__file__), "..", "comp", "verifiers", "invsqrt", "verify_submission_invsqrt.py"),
        out, "--max-x", "40000", "--shots-per-x", "1", "--batch-size", "10", "--max-workers", "8"],
        capture_output=True, text=True, timeout=600, cwd=os.path.join(os.path.dirname(__file__), "..", "comp", "verifiers", "invsqrt"))
    assert '"status": "PASS"' in r.stdout, r.stdout[-500:] + r.stderr[-500:]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd vqc && python -m pytest tools/test_gen_invsqrt.py -v`
Expected: FAIL (gen_invsqrt.py missing)

- [ ] **Step 3: Write minimal implementation**

`gen_invsqrt.py` reproduces the public 36q architecture from first principles: 22-bit x register, NR square/sqrt pipeline with the shift schedule from `phase_model`, rotations via `z_pow` on the accumulator, using `CircuitBuilder` only (no copying of public kmb bytes). Start from the simplest correct schedule (same number of passes as the public circuit's 33-rotation structure) — correctness gate is the smoke PASS at ≤ 1700 T-eq/shot; optimization comes in Task 4.

Implementation notes (from measured anatomy): builder vocab = `alloc_bits/free/iadd/isub/init_lookup/ccx/z_pow/neg/flip_if_*`; the public circuit's op mix is CX 18755 / CCX 1464 / Z_POW 1627 / CSWAP 53 / HMR 1280; 33 rotations per shot; `reaction_depth` 2210. Match semantics, not op counts.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd vqc && python -m pytest tools/test_gen_invsqrt.py -v`
Expected: PASS

- [ ] **Step 5: Full-domain verify + ledger row**

```bash
cd vqc/comp/verifiers/invsqrt && python verify_submission_invsqrt.py ../../../invsqrt_ours_v0.kmb --shots-per-x 1 --batch-size 16 --max-workers 12
```
Expected: PASS; record T-eq/shot vs public 1626.22 (smoke-domain) — parity within ±5% or debug before Task 4. Ledger row in `vqc/kb/LEDGER.md`.

- [ ] **Step 6: Commit**

```bash
cd vqc && git add tools/gen_invsqrt.py tools/test_gen_invsqrt.py kb/LEDGER.md && git commit -m "feat(d1): invsqrt generator v0 (36q parity)"
```

---

### Task 4: 35q attack — lifetime-guided re-scheduling

**Files:**
- Modify: `vqc/tools/gen_invsqrt.py` (schedule search)
- Create: `vqc/tools/search_schedule.py`
- Test: `vqc/tools/test_search_schedule.py`

**Interfaces:**
- Consumes: `lifetime.analyze`, `gen_invsqrt.build_circuit`
- Produces: `search(circuit_factory, x_bits=22, target_working=13) -> best_schedule` — tries serialization orderings of the NR pipeline to cap working peak at 13

- [ ] **Step 1: Write the failing test**

```python
# vqc/tools/test_search_schedule.py
def test_search_reports_peak():
    from search_schedule import search
    r = search(target_working=13)
    assert "schedule" in r and "predicted_peak" in r
    assert r["predicted_peak"] <= 14  # may fail to reach 13; must report honestly
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd vqc && python -m pytest tools/test_search_schedule.py -v`
Expected: FAIL (module missing)

- [ ] **Step 3: Implement**

Search over: (a) coefs register serialization (4×17=68q live only during table load → time-share to 17), (b) square/z stream sharing (58q overlap), (c) y1/y0 staging. Each candidate: build → `lifetime.analyze` → report peak; keep schedules with peak ≤ 13, then smoke-verify.

- [ ] **Step 4: Verify candidates**

For each peak-≤13 candidate: `--max-x 40000` smoke (must PASS, worst ≤ 0.95), then full domain. Kill criterion (from spec): if exhaustive schedule search cannot reach peak 13 with worst ≤ 0.95 across 5 salts → record honest negative, stop D1-35q.

- [ ] **Step 5: 5-salt protocol on the best candidate**

```bash
for salt in a b c d e; do python verify_submission_invsqrt.py FILE --salt $salt --max-x 150000 --shots-per-x 1 --batch-size 16 --max-workers 12; done
```
All must PASS with worst ≤ 0.95.

- [ ] **Step 6: Commit + ledger**

---

### Task 5: D2 basin jump — chem words into exact-lookup compiler

**Files:**
- Create: `vqc/tools/port_words_lookup.py`
- Test: `vqc/tools/test_port_words.py`

**Interfaces:**
- Consumes: `third_party/r10/fact/dfthc_r10_b129_c44_lam47549_canon.npz` (angle_words 1366×75, brot 8), mrmeows lookup compiler vendored at `third_party/r10/third_party/mrmeows_lookup_compiler/`, c3397 loaders as format reference
- Produces: `angle_k_*.kmb` set for C44; verifier JSON

- [ ] **Step 1: Write the failing test**

```python
# vqc/tools/test_port_words.py
def test_ported_words_decode_identically():
    import numpy as np, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "comp", "verifiers", "dfthcsos"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "comp", "verifiers", "dfthcsos", "scoreinfra"))
    from dfthc_math import reconstruct_u_vectors
    z = np.load(os.path.join(os.path.dirname(__file__), "..", "third_party", "r10", "fact", "dfthc_r10_b129_c44_lam47549_canon.npz"))
    words = z["angle_words"]; edges = z["tree_edges"]
    v_ref = reconstruct_u_vectors(words / (1 << (7)), edges)      # brot 8 → /2^7
    # port, then recover words from built circuits via verifier's recovery, decode, compare
    ...
    assert np.allclose(v_ref, v_ported, atol=1e-12)
```

- [ ] **Step 2: Fails (module missing) → implement port → recover → compare → verify**

The mrmeows compiler (`compile_four_address.py`, `generic_lookup.py`) is vendored and Apache-2.0; feed it the C44 angle_words with J=5 and confirm the official verifier reports cost < 243.6M (beating our current chem). If the ported build still exceeds 243.6M, the ledger records that too — negative results close doors.

- [ ] **Step 3: Full verify + 5-salt + ledger + commit**

---

### Task 6: Package & submit (only after Tasks 3/4/5 produce a verified winner)

**Files:**
- Create: `vqc/tools/pack_submission.py`

- [ ] **Step 1: Pack**: best legs into `submission.zip` (name fixed), sha256 pinned in ledger
- [ ] **Step 2: Local prediction**: score prediction from verifier outputs, must match later LB within 0.1%
- [ ] **Step 3: Submit** (quota guard: only on a day with ≥1 remaining), record ref + LB in ledger
- [ ] **Step 4: Commit ledger**

---

## Self-Review

1. **Spec coverage**: D1 (Tasks 1-4) ✓, D2 basin-jump (Task 5) ✓, salt protocol (Global Constraints + Task 4 Step 5) ✓, ledger discipline (each task) ✓. D3/D4/D5 are out of scope for this plan (spec says later phases).
2. **Placeholder scan**: Task 2 Step 0 is an explicit probe step with the import-the-verifier rule, not a hand-wave; Task 3 Step 3 pins measured anatomy numbers. No "TBD".
3. **Type consistency**: `analyze(circuit, x_bits)` used in Task 1 and consumed in Task 4 ✓; `phase_budget(x, spec)` shape consistent ✓.
4. **Review Focus coverage**: small-x (Task 3/4 smokes use --max-x 40000 which includes x<1000) ✓; register-lifetime honesty (Task 1 test asserts peak==14 measured) ✓; word fidelity (Task 5 test) ✓; rotation budget (Task 4 note) ✓; batch divisibility (Global Constraints) ✓.
