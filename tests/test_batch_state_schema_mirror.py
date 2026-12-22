"""Python writes `batch_state`; Rust reads it. The columns are the contract.

Twice in one session a perfectly good change went red on "no such column":
`read_batch_progress` reached for `last_check_error`, and then for
`provider_batch_id`, and the hand-written CREATE TABLE inside `db.rs`'s test
module had neither. Neither failure said anything about the code under test.

Two directions, and they are not equally bad:

  * a column the FIXTURE lacks → a red test on an unrelated change. Noisy,
    and what actually happened, twice.
  * a column PRODUCTION lacks → the query fails on a real database, in a
    release. Silent here, loud there.

So this checks both, and precisely rather than broadly. The partial fixtures in
db.rs are allowed to stay partial — several exist to exercise a path that never
touches the rest, and forcing them all to be complete would be churn for its own
sake. What is pinned is the one fixture that mirrors the whole table, and the
rule that no reader may ask for a column production does not have.
"""

from __future__ import annotations

import pathlib
import re

from app.job_runner import _BATCH_STATE_DDL

_DB_RS = pathlib.Path(__file__).resolve().parents[1] / "src-tauri" / "src" / "db.rs"
_SRC = _DB_RS.read_text(encoding="utf-8")


def _columns(ddl_body: str) -> set[str]:
    out = set()
    for line in ddl_body.splitlines():
        line = line.strip().rstrip(",")
        if not line or line.startswith("--") or line in {"(", ")"}:
            continue
        name = line.lstrip("(").split()[0] if line.lstrip("(") else ""
        if not name or name.upper() in {
                "PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT"}:
            continue
        out.add(name)
    return out


def _balanced(src: str, open_at: int) -> str:
    """The text between `(` at `open_at` and its matching `)`.

    Not a regex: several of these tables sit inside an `execute_batch` with
    further statements after them, and a lazy `(.*?)\\)` runs past the closing
    paren and swallows Rust as if it were columns.
    """
    depth, j = 0, open_at
    while j < len(src):
        if src[j] == "(":
            depth += 1
        elif src[j] == ")":
            depth -= 1
            if depth == 0:
                return src[open_at + 1: j]
        j += 1
    raise AssertionError("unbalanced CREATE TABLE")


def _fixtures() -> list[set[str]]:
    out = []
    for m in re.finditer(r"CREATE TABLE batch_state\s*\(", _SRC):
        out.append(_columns(_balanced(_SRC, _SRC.index("(", m.start()))))
    return out


def _selected_columns() -> set[str]:
    """Every column any Rust reader names in a SELECT from `batch_state`."""
    out: set[str] = set()
    # The column list may not contain another SELECT or FROM. Without that
    # guard a lazy `(.+?)` happily spans from some earlier query, across
    # paragraphs of comment prose, to the next `FROM batch_state` — and every
    # English word in between arrives as a "column".
    for m in re.finditer(
            r"SELECT\s+((?:(?!SELECT|FROM)[\s\S])*?)\s+FROM batch_state", _SRC):
        for part in m.group(1).split(","):
            name = part.strip().split()[0] if part.strip() else ""
            if re.fullmatch(r"[a-z_][a-z0-9_]*", name) and name != "1":
                out.add(name)
    return out


PRODUCTION = _columns(_BATCH_STATE_DDL[_BATCH_STATE_DDL.index("("):])


def test_the_parsers_return_something_sane():
    """A parser that silently returned an empty set would make every assertion
    below vacuously true — the failure mode this whole file exists to avoid."""
    assert len(PRODUCTION) >= 15
    for expected in ("epub_id", "provider_batch_id", "last_check_error", "extra"):
        assert expected in PRODUCTION, expected
    assert _fixtures(), "no batch_state fixture found in db.rs"
    assert len(_selected_columns()) >= 8


def test_no_reader_asks_for_a_column_production_does_not_have():
    """The direction that ships. A SELECT naming a column the real database
    lacks fails at runtime, on a user's machine, with no test able to see it."""
    unknown = _selected_columns() - PRODUCTION
    assert not unknown, (
        f"db.rs selects {sorted(unknown)} from batch_state, and "
        f"_BATCH_STATE_DDL declares no such column")


def test_the_full_schema_fixture_matches_production_exactly():
    """One fixture in db.rs mirrors the whole table, and it is the one every
    `read_batch_progress` test uses. Both of this session's red runs were it
    drifting behind."""
    full = [c for c in _fixtures() if len(c) >= 15]
    assert len(full) == 1, (
        f"expected exactly one full-schema batch_state fixture, found {len(full)}")
    assert full[0] == PRODUCTION, (
        f"missing {sorted(PRODUCTION - full[0])}, "
        f"extra {sorted(full[0] - PRODUCTION)}")


def test_every_fixture_column_is_a_real_one():
    """A partial fixture may omit columns; it may not invent them. A test that
    passes against a column the real database will never have tests nothing."""
    for i, cols in enumerate(_fixtures()):
        extra = cols - PRODUCTION
        assert not extra, f"batch_state fixture #{i} declares {sorted(extra)}"
