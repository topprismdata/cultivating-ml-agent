# History-derived Eval Cases (2026-12-28)

Source: 172 session transcripts (`~/.omp/agent/sessions`, 2026-09-26 → 2026-12-28),
14,253 bash calls. Error-code counts are occurrences in `isError` tool-result
lines. Every case below is a *reproducible* failure from history with a
verifying test that exists in this repo.

## KB / ledger failure codes (top recurring)

| code | history count | failing scenario (from history) | expected behaviour | verifying test |
|------|--------------:|--------------------------------|--------------------|----------------|
| `ART_SHA_MISMATCH` | 109 | edit a doc that an ART entity has already pinned (sha recorded) | `validate` reports HARD and refuses; disposition = register a **new** ART id + restore the frozen file byte-exactly (never edit in place) | `tests/test_kb_validate.py::test_art_unobtainable_sha_mismatch_and_revision_missing` |
| `VERIFIED_LOCKED_P1` | 61 | transition a claim's `support_state` to `VERIFIED` during P1 | commit is refused with reason `VERIFIED_LOCKED_P1`; record independent verification as `INDEPENDENTLY_VERIFIED` edge instead | `tests/test_kb_commit_semantics.py` (2 tests) |
| `BASE_SHA_CONFLICT` | 44 | replay the same plan after a crash/receipt-loss window without an intervening `load_ledger` | recovery runs first; replay is idempotent (`COMMITTED_IDEMPOTENT`) not a base conflict | `tests/test_kb_commit_persistence.py::test_replay_after_receipt_loss_window_without_load` |
| `TXID_INVALID` | 32 | `transaction_id` contains a Windows-reserved char (`:`) | fail closed with `TXID_INVALID` before touching the filesystem (was: raw `OSError WinError 123`) | `tests/test_kb_commit_persistence.py::test_txid_invalid_chars_refused_fail_closed` |

## CI-environment failures (recurring test failures in history)

| failure | history count | scenario | fixing test |
|---------|--------------:|----------|-------------|
| `test_kb_seed_real` FAILED | 8 | fresh clone / CI has no `runs/` artifacts (gitignored) → `ART_UNOBTAINABLE` HARD | `tests/test_kb_seed_real.py` (local-only `runs/` findings filtered; all other HARD still fail) |
| shallow clone `ART_REVISION_MISMATCH` | new (found in CI run 52207577883) | `actions/checkout` default fetch-depth=1 → old revision object absent | `tests/test_kb_validate.py::test_shallow_clone_marks_git_revision_unchecked_not_hard` |

## Agent-side recurring failures (prompt / tool discipline)

These are not repo tests; they became rules in `AGENTS.md`
("Agent Runtime Discipline", PR #44).

| failure | history count | fix (prompt rule) |
|---------|--------------:|-------------------|
| bash `Traceback` from python heredoc edits | 129 | edit via `edit`/`write` tools, never heredoc |
| `edit` validation failures | 79 | use the edit script format, not ad-hoc input |
| service mode + `timeout` argument error | 24 | `name` (service) never combines with `timeout` |
| `sleep`-poll bash calls | 35 (plus `wait` 83.1 h / 1270 calls) | background job + `notify`; `wait` only when blocked |

## Reproduce (all pass on `feat/auditable-kb-phase1`)

```bash
python -m pytest tests/test_kb_validate.py tests/test_kb_commit_semantics.py \
  tests/test_kb_commit_persistence.py tests/test_kb_seed_real.py -q
# 298 passed, 7 skipped (full suite)
```

## Iteration log

- 2026-12-28: eval set created from history scan; each case mapped to an existing
  verifying test (all green on `feat/auditable-kb-phase1` / PR #40).
  Prompt-side iteration for the agent-discipline rows = PR #44 (AGENTS.md).
