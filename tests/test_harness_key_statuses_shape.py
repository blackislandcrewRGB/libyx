"""The browser harness must answer `get_key_statuses` in the app's shape.

`keychain::get_key_statuses` returns `{statuses, unreadable}` (D-586); the
fixtures answered the bare `statuses` map. Nothing felled it — `CommandAnswer`
is `unknown`, so an untyped fixture object type-checks against anything — and
the consequence was invisible until someone picked a file:

    keyStatuses = boot.statuses          // undefined
    keyStatuses[provider] ?? false       // throws, inside render()

The throw landed as an unhandled rejection partway through `acceptEpubPath`, so
`read_epub_stats` and the assess call never ran. Start stayed disabled, the
commit bar stayed blank, and no message appeared. Every runnable scenario,
every pick, in a harness whose README says the app "runs completely unmodified".

`dev/fixtures/index.ts` now routes every answer through a `keyStatuses()`
helper annotated `KeyStatusesResult`, which makes `tsc` the real gate. This file
guards the half `tsc` cannot see: that no site goes back to writing the literal.
A bare object literal there is valid TypeScript and would restore the bug in
silence.
"""
from __future__ import annotations

import pathlib
import re

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_FIXTURES = _ROOT / "dev/fixtures/index.ts"

# `get_key_statuses:` followed by whatever it answers with, up to the newline.
_ANSWER = re.compile(r"get_key_statuses:\s*(.+)$", re.M)


def test_every_key_statuses_answer_goes_through_the_typed_helper() -> None:
    src = _FIXTURES.read_text(encoding="utf-8")
    answers = _ANSWER.findall(src)
    assert answers, "no get_key_statuses fixture found — did the file move?"
    bare = [a.strip() for a in answers if not a.strip().startswith("keyStatuses(")]
    assert not bare, (
        "get_key_statuses must be answered through the typed keyStatuses() "
        "helper, which is what makes tsc check the {statuses, unreadable} "
        "wrapper. These answer with something else:\n  "
        + "\n  ".join(bare)
    )


def test_the_helper_wraps_rather_than_returns_the_map() -> None:
    """And the helper itself still builds the wrapper.

    Routing every call site through a helper buys nothing if the helper is
    later 'simplified' to return its argument — an `as unknown as` cast would
    make that type-check too.
    """
    src = _FIXTURES.read_text(encoding="utf-8")
    helper = re.search(
        r"const keyStatuses = \([^)]*\): KeyStatusesResult =>\s*(.+?);", src, re.S
    )
    assert helper, "the keyStatuses() helper is gone or has changed shape"
    body = " ".join(helper.group(1).split())
    assert "statuses:" in body and "unreadable:" in body, (
        f"keyStatuses() must build the wrapper, not pass the map through: {body}"
    )
