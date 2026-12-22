"""A lone UTF-16 surrogate in a book's filename must not kill the job.

Reported from the field (Libyx 0.2.8, Windows 11): three consecutive batch
submits of the same book failed with

    UnicodeEncodeError: 'utf-8' codec can't encode character '\\udc81'
    in position 28: surrogates not allowed

raised from `set_batch_state` down in aiosqlite's connection thread. Windows
accepts unpaired surrogates in filenames, `os.fsdecode` returns them in a `str`
without complaint, and nothing between there and the SQL bind rejected them:
`safe_filename`'s illegal-character class covered `<>:"/\\|?*` and the C0
controls but not U+D800-DFFF, so the character rode the derived output path
into a hot column, which is bound raw.

Two independent guards, tested separately because they protect different
callers: the source-level strip in `safe_filename` (paths) and the backstop in
`_encode` (every other hot-column string — `error` and `last_check_error` never
pass through `safe_filename`).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.job_runner import _encode, _utf8_safe
from app.storage import build_output_filename, safe_filename

# An unpaired low surrogate — the exact character from the field report.
LONE_SURROGATE = "\udc81"


def _has_surrogate(s: str) -> bool:
    return any("\ud800" <= ch <= "\udfff" for ch in s)


def run(coro):
    return asyncio.run(coro)


# ── Guard 1: strip at the source, so paths never carry one ───────────────────


def test_safe_filename_strips_lone_surrogate():
    out = safe_filename(f"Some Title {LONE_SURROGATE} Here")
    assert not _has_surrogate(out)
    assert out == "Some Title Here"


def test_safe_filename_output_is_utf8_encodable():
    """The property that actually matters — the regex is just how we get it."""
    safe_filename(f"A{LONE_SURROGATE}B").encode("utf-8")


def test_safe_filename_keeps_ordinary_non_ascii():
    """Stripping surrogates must not touch legitimate non-ASCII titles."""
    assert safe_filename("Bröderna Lejonhjärta – 日本語") == "Bröderna Lejonhjärta – 日本語"


def test_build_output_filename_survives_surrogate_title():
    """The real entry point: title -> derived '{Author} - {Title} (Lang).epub'."""
    name = build_output_filename(
        {"title": f"Bad{LONE_SURROGATE}Title", "author": f"Au{LONE_SURROGATE}thor"},
        "Portuguese (Brazil)",
    )
    assert not _has_surrogate(name)
    name.encode("utf-8")
    assert name == "Author - BadTitle (Portuguese (Brazil)).epub"


# ── Guard 2: backstop at the SQL bind, for strings that skip safe_filename ────


def test_utf8_safe_substitutes_rather_than_drops():
    """Diagnostic strings keep evidence that a character was there."""
    assert _utf8_safe(f"boom{LONE_SURROGATE}") == "boom�"


def test_encode_passes_clean_strings_through_unchanged():
    assert _encode("perfectly ordinary") == "perfectly ordinary"
    assert _encode(42) == 42
    assert _encode(None) is None


def test_encode_still_json_encodes_containers():
    """The surrogate branch must not shadow the dict/list branch."""
    assert json.loads(_encode({"a": 1})) == {"a": 1}
    assert json.loads(_encode([1, 2])) == [1, 2]


# ── The crash itself, end to end ─────────────────────────────────────────────


def test_set_batch_state_survives_surrogate_output_path(make_runner):
    """This is the exact call that raised in the field report."""

    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_batch_state(
            "epub-id",
            output_path=f"C:\\Users\\x\\Bad{LONE_SURROGATE}Name.epub",
            status="submitted",
        )
        state = await runner.get_batch_state("epub-id")
        assert state["status"] == "submitted"
        assert not _has_surrogate(state["output_path"])

    run(_run())


def test_set_state_survives_surrogate_error_string(make_runner):
    """`error` is a hot column too, and no exception text is sanitized."""

    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_state(
            "job-id", status="failed", error=f"failed on {LONE_SURROGATE}",
        )
        state = await runner.get_state("job-id")
        assert state["status"] == "failed"
        assert not _has_surrogate(state["error"])

    run(_run())


@pytest.mark.parametrize("column", ["output_path", "last_check_error"])
def test_every_string_hot_column_is_bindable(make_runner, column):
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_batch_state("epub-id", **{column: LONE_SURROGATE})

    run(_run())


def test_extra_blob_was_never_the_problem(make_runner):
    """Documents why only hot columns failed: json.dumps escapes surrogates.

    If this ever starts failing, `ensure_ascii` was turned off somewhere and the
    long-tail path needs the same backstop the hot path has.
    """

    async def _run():
        runner = make_runner()
        await runner.start()
        # not in _BATCH_HOT_COLS -> goes through the json.dumps RMW path
        await runner.set_batch_state("epub-id", some_extra_field=LONE_SURROGATE)
        state = await runner.get_batch_state("epub-id")
        assert state["some_extra_field"] == LONE_SURROGATE

    run(_run())
