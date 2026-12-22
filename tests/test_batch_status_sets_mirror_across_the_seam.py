""""Which batch statuses mean work is still at the provider" is one rule, and
it is written in two languages.

Python owns the definition — `_ACTIVE_BATCH_STATUSES` and
`_ACTIVE_GLOSSARY_BATCH_STATUSES` in `app/job_runner.py`, where the poll loop
reads it. Rust re-spells it as a SQL literal in every query that has to ask the
same question before the sidecar exists, which is the one moment Python cannot
answer: the boot predicate that decides whether to spawn the sidecar at all.

The two halves drifted. `cancelling` joined the Python tuple (a cancel is not
instant at the provider, and everything that finished before it is published
only when the batch settles) and joined nothing on the Rust side, so a cancel
left settling matched no startup predicate, the sidecar was never spawned, and
the already-billed chapters the status exists to rescue were unreachable
(R6, D-590).

`tests/test_batch_cancel_waits_for_the_provider.py::test_cancelling_is_a_polled_status`
did not catch it and could not: it asserts on the Python tuple, which was the
half that was right. A mirror test has to read the OTHER language's source, the
way `tests/test_path_redact.py` reads `lib.rs`.

Exhaustiveness is the point as much as equality. The table below is asserted to
cover every status set in `db.rs`, so a NEW Rust query carrying one fails here
until somebody classifies it — which is the failure mode a test pinning today's
values would sleep through.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.job_runner import (
    _ACTIVE_BATCH_STATUSES,
    _ACTIVE_GLOSSARY_BATCH_STATUSES,
)

_DB_RS = Path(__file__).resolve().parents[1] / "src-tauri" / "src" / "db.rs"

# Which Python constant each Rust table's status sets must mirror. A set over
# any other table is unclassified and fails the exhaustiveness check below.
_TABLE_OWNER: dict[str, tuple[str, tuple[str, ...]]] = {
    "batch_state": ("_ACTIVE_BATCH_STATUSES", _ACTIVE_BATCH_STATUSES),
    "glossary_batch_state": (
        "_ACTIVE_GLOSSARY_BATCH_STATUSES",
        _ACTIVE_GLOSSARY_BATCH_STATUSES,
    ),
}

# The one place in db.rs that deliberately does NOT mirror the tuple.
#
# `list_library`'s `in_progress` answers a different question — not "is work
# still at the provider" but "what does this book's card say" — and `cancelling`
# has a card of its own there ("stopping"), pinned by
# `list_library_shows_a_settling_cancel_as_stopping`. Folding it into
# `in_progress` would delete that card.
_MATCHES_EXCEPTION: tuple[str, tuple[str, ...]] = (
    "list_library",
    ("submitted", "polling", "ready_to_finalize"),
)


def _source() -> str:
    return _DB_RS.read_text(encoding="utf-8")


def _owning_fn(src: str, pos: int) -> str:
    """Name of the last `pub fn` declared before `pos`."""
    name = "<module>"
    for m in re.finditer(r"^pub fn (\w+)", src, re.M):
        if m.start() > pos:
            break
        name = m.group(1)
    return name


def _sql_status_sets(src: str) -> list[tuple[str, str, frozenset[str]]]:
    """Every `status IN ('…')` in db.rs as (fn, table, statuses).

    The table is the nearest `FROM <table>` before the set — which is the table
    the set filters, since each of these sits in a single-table SELECT.
    """
    out = []
    for m in re.finditer(r"status\s+IN\s*\(([^)]*)\)", src):
        table_matches = list(re.finditer(r"FROM\s+(\w+)", src[: m.start()]))
        table = table_matches[-1].group(1) if table_matches else "<none>"
        statuses = frozenset(re.findall(r"'([^']*)'", m.group(1)))
        out.append((_owning_fn(src, m.start()), table, statuses))
    return out


def _matches_status_sets(src: str) -> list[tuple[str, tuple[str, ...]]]:
    """Every `matches!(bstatus, …)` in db.rs as (fn, statuses).

    Scanned with balanced parentheses rather than a regex, because every arm is
    itself `Some("…")` and a non-greedy `[^)]*` stops inside the first one.
    """
    out = []
    for m in re.finditer(r"matches!\(\s*bstatus\s*,", src):
        depth, i = 1, m.end()
        while i < len(src) and depth:
            depth += (src[i] == "(") - (src[i] == ")")
            i += 1
        body = src[m.end() : i - 1]
        out.append((_owning_fn(src, m.start()), tuple(re.findall(r'"([^"]*)"', body))))
    return out


def test_every_rust_status_set_is_over_a_table_we_have_classified() -> None:
    """Exhaustiveness: an unclassified set is a drift nobody is watching."""
    sets = _sql_status_sets(_source())
    assert sets, "found no `status IN (…)` in db.rs — the extractor is broken"
    unknown = [(fn, tbl) for fn, tbl, _ in sets if tbl not in _TABLE_OWNER]
    assert not unknown, (
        "db.rs filters on a status set over a table this mirror does not know "
        f"about: {unknown}. Add it to _TABLE_OWNER with the Python constant it "
        "must equal, or say here why it is exempt."
    )


@pytest.mark.parametrize("table", sorted(_TABLE_OWNER))
def test_rust_sql_status_sets_mirror_the_python_tuple(table: str) -> None:
    """Both halves, compared — not one half pinned to today's literals."""
    const_name, expected = _TABLE_OWNER[table]
    found = [(fn, s) for fn, tbl, s in _sql_status_sets(_source()) if tbl == table]
    assert found, f"no db.rs query filters {table} on status — extractor broken?"
    for fn, statuses in found:
        assert statuses == frozenset(expected), (
            f"status-set drift across the Python/Rust seam:\n"
            f"  db.rs   {fn}() over {table}: {sorted(statuses)}\n"
            f"  python  {const_name}: {sorted(expected)}\n"
            "Both sides answer 'is this work still at the provider'. Change "
            "them together or record the exception in this test."
        )


def test_the_one_deliberate_exception_is_still_the_only_one() -> None:
    """`list_library` renders cards; it is allowed to disagree, alone."""
    found = _matches_status_sets(_source())
    assert len(found) == 1, (
        f"db.rs now decides batch activity from {len(found)} `matches!(bstatus, …)` "
        "sites; this mirror knows one. Classify the new one."
    )
    (fn, statuses) = found[0]
    assert (fn, statuses) == _MATCHES_EXCEPTION, (
        f"the documented exception moved or changed: got {(fn, statuses)}, "
        f"expected {_MATCHES_EXCEPTION}"
    )


def test_cancelling_is_active_to_both_sides_and_absent_from_the_exception() -> None:
    """The R6 regression, stated as the two facts that together caused it."""
    assert "cancelling" in _ACTIVE_BATCH_STATUSES, (
        "the poll loop reads this tuple; without `cancelling` the row is "
        "dropped the moment the user presses Cancel"
    )
    batch_sets = [
        (fn, s) for fn, tbl, s in _sql_status_sets(_source()) if tbl == "batch_state"
    ]
    for fn, statuses in batch_sets:
        assert "cancelling" in statuses, (
            f"db.rs {fn}() treats a settling cancel as terminal. At boot that "
            "means the sidecar is never spawned, so the paid work the status "
            "exists to rescue is unreachable (R6)."
        )
    assert "cancelling" not in _MATCHES_EXCEPTION[1], (
        "list_library must keep `cancelling` out of `in_progress` — it has its "
        "own 'stopping' card"
    )
