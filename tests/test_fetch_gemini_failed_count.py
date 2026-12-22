"""Regression test: _fetch_gemini must track failed_count on per-request errors.

BP-H01 fix: previously _fetch_gemini logged the error and continued without
incrementing out.failed_count / out.failed_custom_ids. The other three providers
(Anthropic, OpenAI, Mistral) all tracked failures correctly.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.batch_providers import _fetch_gemini


def _make_gemini_response(*, cid: str, error=None, text: str | None = None):
    """Minimal mock of a Gemini inlined batch response entry."""
    r = SimpleNamespace()
    r.metadata = {"chapter_key": cid}
    r.error = error
    if text is not None:
        part = SimpleNamespace(text=text)
        content = SimpleNamespace(parts=[part])
        candidate = SimpleNamespace(content=content)
        r.response = SimpleNamespace(candidates=[candidate], usage_metadata=None)
    else:
        r.response = None
    return r


def _make_gemini_client(responses: list):
    """Mock Gemini client whose batches.get() returns inlined_responses."""
    job = SimpleNamespace(dest=SimpleNamespace(inlined_responses=responses))
    client = MagicMock()
    client.batches.get.return_value = job
    return client


def test_fetch_gemini_error_increments_failed_count():
    """A per-request error must increment failed_count and append to failed_custom_ids."""
    client = _make_gemini_client([
        _make_gemini_response(cid="ch_001", error="RESOURCE_EXHAUSTED"),
    ])

    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("fake-batch-id", "fake-key")

    assert result.failed_count == 1
    assert "ch_001" in result.failed_custom_ids
    assert "ch_001" not in result.text_by_custom_id


def test_fetch_gemini_mixed_success_and_error():
    """Successful responses go to text_by_custom_id; errors to failed_custom_ids."""
    client = _make_gemini_client([
        _make_gemini_response(cid="ch_001", text="Translated text"),
        _make_gemini_response(cid="ch_002", error="SERVER_ERROR"),
        _make_gemini_response(cid="ch_003", text="More text"),
    ])

    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("fake-batch-id", "fake-key")

    assert result.failed_count == 1
    assert result.failed_custom_ids == ["ch_002"]
    assert "ch_001" in result.text_by_custom_id
    assert "ch_003" in result.text_by_custom_id
    assert "ch_002" not in result.text_by_custom_id


def test_fetch_gemini_no_errors_zero_failed_count():
    """No errors → failed_count stays 0."""
    client = _make_gemini_client([
        _make_gemini_response(cid="ch_001", text="OK"),
    ])

    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("fake-batch-id", "fake-key")

    assert result.failed_count == 0
    assert result.failed_custom_ids == []


# ── Abnormal-finish classification (Fas 3 / finding C) ──────────────────────

def _make_gemini_safety_blocked(*, cid: str, finish_reason: str = "SAFETY", usage=None):
    """A candidate that returned with no usable text (e.g. a SAFETY block)."""
    r = SimpleNamespace()
    r.metadata = {"chapter_key": cid}
    r.error = None
    candidate = SimpleNamespace(
        content=SimpleNamespace(parts=[]), finish_reason=finish_reason,
    )
    r.response = SimpleNamespace(
        candidates=[candidate], usage_metadata=usage,
        model_version="gemini-3.1-flash-lite",
    )
    return r


def _make_gemini_no_candidates(*, cid: str, usage=None):
    """A response with usage metadata but no candidates (prompt-level block)."""
    r = SimpleNamespace()
    r.metadata = {"chapter_key": cid}
    r.error = None
    r.response = SimpleNamespace(
        candidates=[], usage_metadata=usage,
        model_version="gemini-3.1-flash-lite",
    )
    return r


def _usage(prompt=120, candidates=0, thoughts=0, cached=0):
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        cached_content_token_count=cached,
    )


def _make_gemini_success_with_usage(*, cid, text, usage):
    r = SimpleNamespace()
    r.metadata = {"chapter_key": cid}
    r.error = None
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text=text)]))
    r.response = SimpleNamespace(
        candidates=[candidate], usage_metadata=usage,
        model_version="gemini-3.1-pro-preview",
    )
    return r


def test_fetch_gemini_splits_cached_tokens_out_of_prompt():
    """Gemini's cached_content_token_count is a subset of prompt_token_count;
    _fetch_gemini must record it disjointly (prompt_tokens = fresh, cache_read =
    cached) so cost bills the cached part at the cache rate, not full-price."""
    client = _make_gemini_client([
        _make_gemini_success_with_usage(
            cid="ch_001", text="hej",
            usage=_usage(prompt=10_000, candidates=2_000, cached=7_000),
        ),
    ])
    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("b", "k")
    u = result.usage_records[0]["usage"]
    assert u["cache_read_input_tokens"] == 7_000
    assert u["prompt_tokens"] == 3_000          # 10_000 - 7_000 fresh
    assert u["completion_tokens"] == 2_000


def test_fetch_gemini_no_cache_records_full_prompt():
    """No cache hit (cached=0): prompt_tokens stays the full prompt, cache_read 0."""
    client = _make_gemini_client([
        _make_gemini_success_with_usage(
            cid="ch_001", text="hej", usage=_usage(prompt=5_000, candidates=1_000),
        ),
    ])
    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("b", "k")
    u = result.usage_records[0]["usage"]
    assert u["prompt_tokens"] == 5_000
    assert u["cache_read_input_tokens"] == 0


def test_fetch_gemini_safety_blocked_counts_as_failed():
    # A candidate with no usable text and a non-MAX_TOKENS finish (SAFETY) must
    # be classified as failed — not silently dropped (which left failed_count=0
    # and routed the chapter to a phantom "never returned" realtime rescue).
    client = _make_gemini_client([
        _make_gemini_safety_blocked(cid="ch_001", finish_reason="SAFETY"),
    ])
    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("fake-batch-id", "fake-key")
    assert result.failed_count == 1
    assert result.failed_custom_ids == ["ch_001"]
    assert "ch_001" not in result.text_by_custom_id
    assert result.truncated_count == 0


def test_fetch_gemini_no_candidates_counts_as_failed_and_records_usage():
    # A billed response with usage but no candidates must be failed AND have its
    # token spend recorded (previously: silently skipped, usage lost).
    client = _make_gemini_client([
        _make_gemini_no_candidates(cid="ch_001", usage=_usage(prompt=150)),
    ])
    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("fake-batch-id", "fake-key")
    assert result.failed_count == 1
    assert result.failed_custom_ids == ["ch_001"]
    assert len(result.usage_records) == 1
    assert result.usage_records[0]["custom_id"] == "ch_001"
    assert result.usage_records[0]["usage"]["prompt_tokens"] == 150
