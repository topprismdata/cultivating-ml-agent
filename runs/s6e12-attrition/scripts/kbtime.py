"""Shared UTC timestamp helper for receipt/record scripts.

Rule (post-R04 fix): timestamps in ledger entities must come from
utcnow_iso() — never hand-copied from the local wall clock (UTC+8 here,
which produced e.g. SUB:s6e12:r03.submitted_at="...T23:00:50Z" where the
true UTC instant was 15:00:50Z; the value is frozen in P1 and cannot be
corrected in-place).
"""
from datetime import datetime, timezone


def utcnow_iso() -> str:
    """Current UTC instant as second-precision ISO-8601 with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
