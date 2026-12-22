"""H10 — partial batch results are accepted, only missing blocks retried.

Before this fix, _validate was all-or-nothing: a 63/64-block response was
discarded entirely, the full batch resent up to _MAX_RETRIES more times,
then recursively split with full resends — every successful block in the
failed attempts was paid for and thrown away (30-80k wasted tokens per
validation-failure cascade on flaky models).

Now individually-valid {id, html} items are accepted across attempts and
only the still-missing blocks are retried / split.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from app.translator import (
    _extract_valid_partial,
    _polish_batch,
    _translate_batch,
    _validate,
)


def _make_batch(n: int) -> list[dict]:
    return [{"id": i, "html": f"<p>block {i}</p>"} for i in range(n)]


def _ok(blocks: list[dict]) -> list[dict]:
    return [{"id": b["id"], "html": f"<p>ok {b['id']}</p>"} for b in blocks]


# ── _extract_valid_partial unit behavior ─────────────────────────────────────


def test_extract_valid_partial_filters_garbage():
    expected = {0, 1, 2}
    result = [
        {"id": 0, "html": "<p>good</p>"},
        {"id": 99, "html": "<p>foreign id</p>"},   # not expected → dropped
        {"id": "x", "html": "<p>bad id</p>"},      # unparseable → dropped
        {"id": 1},                                  # no html → dropped
        "not a dict",                               # → dropped
        {"id": 2, "html": "<p>first</p>"},
        {"id": 2, "html": "<p>last wins</p>"},      # duplicate → last kept
    ]
    out = _extract_valid_partial(result, expected)
    assert set(out) == {0, 2}
    assert out[2]["html"] == "<p>last wins</p>"
    assert _extract_valid_partial(None, expected) == {}
    assert _extract_valid_partial("garbage", expected) == {}


# ── T1 (part 3): a non-str html must not pass validation / partial-accept ────
# The apply loop runs _normalize_quotes(t["html"]) before any guard, so a JSON
# number / null html (e.g. a numeric heading echoed as a number) would crash it
# and break translate_chapter's never-raises contract. Both gates must reject it
# so the block degrades to "missing" and is re-translated by retry/rescue.


def test_validate_rejects_non_string_html():
    assert _validate([{"id": 0, "html": "<p>ok</p>"}], {0}) is True
    assert _validate([{"id": 0, "html": 5}], {0}) is False       # JSON number
    assert _validate([{"id": 0, "html": None}], {0}) is False    # JSON null
    assert _validate([{"id": 0, "html": ["x"]}], {0}) is False   # array
    assert _validate([{"id": 0}], {0}) is False                  # missing (regression)


def test_extract_valid_partial_drops_non_string_html():
    expected = {0, 1, 2}
    result = [
        {"id": 0, "html": "<p>good</p>"},
        {"id": 1, "html": 5},        # number → dropped
        {"id": 2, "html": None},     # null → dropped
    ]
    out = _extract_valid_partial(result, expected)
    assert set(out) == {0}


# ── _translate_batch ─────────────────────────────────────────────────────────


def test_partial_accepted_and_only_missing_retried():
    """First attempt returns 3/4 blocks → retry must carry ONLY the
    missing block, and the final result must combine all 4."""
    batch = _make_batch(4)
    calls: list[list[int]] = []

    async def fake_request(blocks, *args, **kwargs):
        calls.append([b["id"] for b in blocks])
        if len(calls) == 1:
            return _ok(blocks[:3])  # block 3 missing
        return _ok(blocks)

    async def _run():
        with patch("app.translator._request_translations",
                   side_effect=fake_request):
            return await _translate_batch(batch, "Swedish", "m", None, "")

    result = asyncio.run(_run())
    assert calls == [[0, 1, 2, 3], [3]], calls
    assert result is not None
    assert sorted(int(t["id"]) for t in result) == [0, 1, 2, 3]


def test_partial_then_split_only_covers_remaining():
    """Accepted blocks must survive into the split path: retries return
    nothing useful for the remaining 2 blocks → only THEY are split."""
    batch = _make_batch(4)
    calls: list[list[int]] = []

    async def fake_request(blocks, *args, **kwargs):
        calls.append([b["id"] for b in blocks])
        ids = {b["id"] for b in blocks}
        if calls and len(calls) == 1:
            return _ok(blocks[:2])  # 0,1 accepted; 2,3 missing
        if ids <= {2, 3} and len(blocks) == 1:
            return _ok(blocks)      # single-block leaves succeed
        return None                 # retries on {2,3} keep failing

    async def _run():
        with patch("app.translator._request_translations",
                   side_effect=fake_request):
            return await _translate_batch(batch, "Swedish", "m", None, "")

    result = asyncio.run(_run())
    assert result is not None
    assert sorted(int(t["id"]) for t in result) == [0, 1, 2, 3]
    # No call after the first may contain the already-accepted blocks 0/1.
    for ids in calls[1:]:
        assert 0 not in ids and 1 not in ids, calls


def test_all_attempts_fail_returns_none():
    batch = _make_batch(2)

    async def fake_request(blocks, *args, **kwargs):
        return None

    async def _run():
        with patch("app.translator._request_translations",
                   side_effect=fake_request):
            return await _translate_batch(batch, "Swedish", "m", None, "")

    assert asyncio.run(_run()) is None


def test_single_block_failure_still_returns_accepted():
    """2 blocks: one accepted on attempt 1, the other fails every retry
    and is too small to split — the accepted block must still come back."""
    batch = _make_batch(2)

    async def fake_request(blocks, *args, **kwargs):
        if len(blocks) == 2:
            return _ok(blocks[:1])  # only block 0
        return None                 # block 1 never succeeds

    async def _run():
        with patch("app.translator._request_translations",
                   side_effect=fake_request):
            return await _translate_batch(batch, "Swedish", "m", None, "")

    result = asyncio.run(_run())
    assert result is not None
    assert [int(t["id"]) for t in result] == [0]


# ── _polish_batch (mirrors _translate_batch) ─────────────────────────────────


def test_polish_partial_accepted_and_only_missing_retried():
    batch = _make_batch(4)
    calls: list[list[int]] = []

    async def fake_request(blocks, *args, **kwargs):
        calls.append([b["id"] for b in blocks])
        if len(calls) == 1:
            return _ok(blocks[1:])  # block 0 missing
        return _ok(blocks)

    async def _run():
        with patch("app.translator._request_polish",
                   side_effect=fake_request):
            return await _polish_batch(
                batch, "Swedish", "standard", "m", None, "")

    result = asyncio.run(_run())
    assert calls == [[0, 1, 2, 3], [0]], calls
    assert result is not None
    assert sorted(int(t["id"]) for t in result) == [0, 1, 2, 3]


# ── T5 (part 3): a sustained provider outage must NOT split-storm ────────────
# Splitting a down-provider batch fans out a binary tree of doomed calls (each
# with full backoff, cancel unresponsive) before the caller's rescue path can
# take its fast recoverable-abort. On provider-error exhaustion the batch must
# return after _MAX_RETRIES+1 top-level attempts — no recursive split.


def _rate_limit_error():
    import litellm

    from app.translator import _ensure_litellm

    _ensure_litellm()  # populate _PROVIDER_ERRORS so the `except` matches
    return litellm.RateLimitError(
        message="429 provider busy", llm_provider="gemini", model="m",
    )


def test_translate_provider_outage_does_not_split():
    from app.translator import _MAX_RETRIES

    batch = _make_batch(4)
    calls = {"n": 0}

    async def fake_request(blocks, *args, **kwargs):
        calls["n"] += 1
        raise _rate_limit_error()

    async def _run():
        with patch("app.translator._request_translations", side_effect=fake_request):
            return await _translate_batch(batch, "Swedish", "m", None, "")

    result = asyncio.run(_run())
    assert result is None
    assert calls["n"] == _MAX_RETRIES + 1, (
        f"outage must not split: expected {_MAX_RETRIES + 1} calls, got {calls['n']}"
    )


def test_polish_provider_outage_does_not_split():
    from app.translator import _MAX_RETRIES

    batch = _make_batch(4)
    calls = {"n": 0}

    async def fake_request(blocks, *args, **kwargs):
        calls["n"] += 1
        raise _rate_limit_error()

    async def _run():
        with patch("app.translator._request_polish", side_effect=fake_request):
            return await _polish_batch(batch, "Swedish", "standard", "m", None, "")

    result = asyncio.run(_run())
    assert result is None
    assert calls["n"] == _MAX_RETRIES + 1, (
        f"outage must not split: expected {_MAX_RETRIES + 1} calls, got {calls['n']}"
    )
