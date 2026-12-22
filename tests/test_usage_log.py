"""Tests for _persist_usage_log and the _usage_log_ctx context variable."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.translator import _persist_usage_log, _usage_log_ctx


class _FakeUsage:
    def __init__(
        self,
        prompt_tokens=10,
        completion_tokens=5,
        cache_read_input_tokens=3,
        cache_creation_input_tokens=1,
    ):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.cache_read_input_tokens = cache_read_input_tokens
        self.cache_creation_input_tokens = cache_creation_input_tokens


def test_persist_usage_log_writes_jsonl(tmp_path):
    usage = _FakeUsage(prompt_tokens=100, completion_tokens=50)
    _persist_usage_log(tmp_path, "chap01", "translate", "claude-sonnet-4-6", usage)

    lines = (tmp_path / "usage_log.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["chapter_id"] == "chap01"
    assert record["pass"] == "translate"
    assert record["model"] == "claude-sonnet-4-6"
    assert record["prompt_tokens"] == 100
    assert record["completion_tokens"] == 50
    assert record["cache_read_input_tokens"] == 3
    assert record["cache_creation_input_tokens"] == 1
    assert "ts" in record


def test_persist_usage_log_appends(tmp_path):
    usage = _FakeUsage()
    _persist_usage_log(tmp_path, "chap01", "translate", "m", usage)
    _persist_usage_log(tmp_path, "chap01", "translate", "m", usage)
    _persist_usage_log(tmp_path, "chap02", "critic", "m", usage)

    lines = (tmp_path / "usage_log.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3
    assert json.loads(lines[2])["chapter_id"] == "chap02"


def test_persist_usage_log_fail_soft(tmp_path):
    """A filesystem error must not propagate."""
    usage = _FakeUsage()
    bad_path = tmp_path / "nonexistent_dir" / "sub"
    # Should log via logger.exception but not raise.
    _persist_usage_log(bad_path, "c", "translate", "m", usage)


def _record(tmp_path, usage, model="m"):
    _persist_usage_log(tmp_path, "c", "translate", model, usage)
    return json.loads((tmp_path / "usage_log.jsonl").read_text(encoding="utf-8").strip())


def test_reasoning_tokens_recorded(tmp_path):
    """The hidden-reasoning count survives the run.

    It is INSIDE completion_tokens and is never subtracted from them; the record
    carries both so a reader can take the ratio.
    """
    usage = _FakeUsage(completion_tokens=21_350)
    usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=19_856)
    rec = _record(tmp_path, usage)
    assert rec["reasoning_tokens"] == 19_856
    assert rec["completion_tokens"] == 21_350


def test_reasoning_tokens_zero_when_provider_is_silent(tmp_path):
    """No details block (Anthropic's shape) is 0, not a missing key.

    A reader has to be able to tell "this model did not reason" from "this
    field did not exist yet", and only a present 0 says the first.
    """
    rec = _record(tmp_path, _FakeUsage())
    assert rec["reasoning_tokens"] == 0


def test_cache_read_promoted_from_prompt_tokens_details(tmp_path):
    """DeepSeek/OpenAI report cache hits one level down.

    Reading only Anthropic's attribute wrote a 0 that reads as "no cache hit"
    — against a real August invoice showing 40% of input served from cache.
    """
    usage = _FakeUsage(prompt_tokens=3_357, cache_read_input_tokens=0)
    usage.prompt_tokens_details = SimpleNamespace(cached_tokens=1_664)
    assert _record(tmp_path, usage)["cache_read_input_tokens"] == 1_664


def test_anthropic_cache_attribute_is_not_overridden(tmp_path):
    """Both fields present: the top-level one is the provider's own answer."""
    usage = _FakeUsage(cache_read_input_tokens=900)
    usage.prompt_tokens_details = SimpleNamespace(cached_tokens=7)
    assert _record(tmp_path, usage)["cache_read_input_tokens"] == 900


def test_real_litellm_deepseek_usage_is_not_recorded_as_zero(tmp_path):
    """The regression, pinned against litellm's own object rather than a stub.

    A hand-built fake cannot catch this: the bug was that litellm's Usage has NO
    `cache_read_input_tokens` attribute for DeepSeek, and every stub in this file
    defines one. This constructs the shape litellm actually produces from
    DeepSeek's `prompt_cache_hit_tokens`, so it fails on the pre-fix code.
    Re-run on any litellm bump — D-517's shape checks live on the same footing.
    """
    from litellm.types.utils import Usage

    usage = Usage(
        prompt_tokens=3_357,
        completion_tokens=21_350,
        total_tokens=24_707,
        prompt_cache_hit_tokens=1_664,
    )
    usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=19_856)
    assert not hasattr(usage, "cache_read_input_tokens"), (
        "litellm grew the Anthropic-shaped attribute for DeepSeek — re-check "
        "_persist_usage_log's promotion and usage_aggregator's Step 1 together"
    )
    rec = _record(tmp_path, usage, model="deepseek/deepseek-v4-pro")
    assert rec["cache_read_input_tokens"] == 1_664
    assert rec["reasoning_tokens"] == 19_856


def test_usage_log_ctx_default_none():
    assert _usage_log_ctx.get() is None


def test_usage_log_ctx_set_and_read(tmp_path):
    token = _usage_log_ctx.set((tmp_path, "chap01"))
    try:
        ctx = _usage_log_ctx.get()
        assert ctx is not None
        epub_dir, chapter_id = ctx
        assert epub_dir == tmp_path
        assert chapter_id == "chap01"
    finally:
        _usage_log_ctx.reset(token)
