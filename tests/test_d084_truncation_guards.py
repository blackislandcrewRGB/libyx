"""D-084 (2026-05-19) regression tests: Gemini 3 Pro silent truncation incident.

Three guards added after the incident:

1. _BATCH_MAX_TOKENS_BY_MODEL must contain every flagship-tier model
   (Anthropic Sonnet/Opus, Gemini Pro). A missing entry caused the original
   bug: gemini-3-pro-preview fell back to 16k default, truncating 5/11
   "successful" chapters silently. Add new flagship models to the table.

2. _fetch_gemini must set truncated_count + truncated_custom_ids when a
   candidate's finish_reason is MAX_TOKENS, and must NOT add the partial
   text to text_by_custom_id (so finalize sees it as missing).

3. finalize_batch_job aborts with status='failed' instead of silently
   realtime-rescuing when the failure is *systemic* — D-161 (2026-06-28)
   narrowed this from "truncated_count > 0" to "> _AUTO_RESCUE_MAX_TRUNCATED
   chapters truncated" (a small number is a stochastic per-sub-batch
   repetition loop that the bounded per-block rescue heals cheaply) OR
   missing > 50% of submitted.

4. _finalize_batch_job_safe promotes job_state.status='running' at entry
   so a resumed-after-restart finalize doesn't keep showing the UI as
   "Translation cancelled" while it's actively processing.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.batch_providers import (
    BatchFetchResult,
    _BATCH_MAX_TOKENS_BY_MODEL,
    _batch_max_tokens,
    _fetch_gemini,
    _gemini_thinking_config,
    _strip_litellm_prefix,
)
from app.models import MODELS


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_gemini_response(
    *,
    cid: str,
    text: str | None = None,
    finish_reason: str | None = "STOP",
    error=None,
):
    """Minimal mock of a Gemini inlined batch response entry.

    finish_reason may be a string ("STOP", "MAX_TOKENS") or None.
    """
    r = SimpleNamespace()
    r.metadata = {"chapter_key": cid}
    r.error = error
    if error is not None or text is None:
        r.response = None
        return r
    part = SimpleNamespace(text=text)
    content = SimpleNamespace(parts=[part])
    # finish_reason is an enum in the real SDK; .name is what we inspect.
    fr = SimpleNamespace(name=finish_reason) if finish_reason else None
    candidate = SimpleNamespace(content=content, finish_reason=fr)
    r.response = SimpleNamespace(candidates=[candidate], usage_metadata=None)
    return r


def _make_gemini_client(responses: list):
    job = SimpleNamespace(dest=SimpleNamespace(inlined_responses=responses))
    client = MagicMock()
    client.batches.get.return_value = job
    return client


# ── 1. Token table coverage ──────────────────────────────────────────────────

def test_all_flagship_models_have_explicit_batch_token_cap():
    """Flagship-tier models (Pro/Opus/Sonnet) translate long chapters and
    must have an explicit 64k cap rather than the 16k default. Regression
    test for D-084 — gemini-3-pro-preview was missing, silently truncating
    5/11 "successful" chapters at 16k.
    """
    flagship_ids = {
        m.id for m in MODELS
        if any(token in m.id.lower() for token in ("pro", "opus", "sonnet"))
    }
    # Sanity-check: at minimum Sonnet, Opus, and the Gemini Pro should match.
    # (gemini-2.5-pro was retired from the registry — Google shutdown 2026-10-16.)
    assert "claude-sonnet-4-6" in flagship_ids
    assert "claude-opus-4-8" in flagship_ids
    assert "gemini/gemini-3.1-pro-preview" in flagship_ids

    missing = []
    for mid in flagship_ids:
        bare = _strip_litellm_prefix(mid)
        if bare not in _BATCH_MAX_TOKENS_BY_MODEL:
            missing.append(mid)
    assert not missing, (
        f"Flagship models missing explicit batch-token cap (will fall back "
        f"to {16384}-token default → silent chapter truncation): {missing}. "
        f"Add to app/batch_providers.py:_BATCH_MAX_TOKENS_BY_MODEL."
    )


def test_gemini_3_pro_preview_has_64k_cap():
    """Pinpoint regression for the D-084 root cause."""
    assert _batch_max_tokens("gemini-3.1-pro-preview") == 64000


# ── 2. Thinking-budget config ────────────────────────────────────────────────

def test_thinking_config_flash_disabled():
    cfg = _gemini_thinking_config("gemini-2.5-flash")
    assert cfg is not None
    assert getattr(cfg, "thinking_budget", None) == 0


def test_thinking_config_gemini3_pro_explicit_cap():
    """Gemini 3 Pro's default-high thinking ate >50% of output budget in
    the D-084 incident. Must be explicitly capped — now a HARD thinking_level
    (D-165): the earlier soft thinking_budget=2048 was ignored by gemini-3-pro
    (D-163), so it neither bounded cost nor prevented truncation."""
    cfg = _gemini_thinking_config("gemini-3.1-pro-preview")
    assert cfg is not None
    assert str(getattr(cfg, "thinking_level", "")).lower().endswith("low"), cfg


def test_thinking_config_gemini25_pro_low_budget():
    """2.5 Pro can't disable thinking (floor 128), so it's capped to a low fixed
    budget (D-166) rather than its dynamic ~8192-token default. Translation gains
    nothing from extended thinking (ICML 2026: reasoning is neutral-to-harmful)."""
    cfg = _gemini_thinking_config("gemini-2.5-pro")
    assert cfg is not None
    assert getattr(cfg, "thinking_budget", None) == 1024


# ── 3. _fetch_gemini truncation detection ────────────────────────────────────

def test_fetch_gemini_max_tokens_marks_truncated_not_success():
    """A candidate that hit MAX_TOKENS must NOT land in text_by_custom_id
    and MUST be tallied in truncated_custom_ids."""
    client = _make_gemini_client([
        _make_gemini_response(
            cid="ch_001", text="partial output here", finish_reason="MAX_TOKENS"
        ),
        _make_gemini_response(
            cid="ch_002", text="full translation", finish_reason="STOP"
        ),
    ])
    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("fake-batch-id", "fake-key")

    assert result.truncated_count == 1
    assert "ch_001" in result.truncated_custom_ids
    assert "ch_001" not in result.text_by_custom_id, (
        "truncated text must not be applied — that was the original D-084 bug"
    )
    assert result.text_by_custom_id.get("ch_002") == "full translation"
    # Truncation is NOT a provider-side error — Google returned 200 OK.
    assert result.failed_count == 0


def test_fetch_gemini_finish_reason_enum_or_string():
    """SDK has been known to return finish_reason as either an enum (with
    .name) or a bare string. Detection must work for both shapes."""
    # Enum-like (has .name)
    client_enum = _make_gemini_client([
        _make_gemini_response(cid="a", text="partial", finish_reason="MAX_TOKENS"),
    ])
    with patch("app.batch_providers._gemini_client", return_value=client_enum):
        r1 = _fetch_gemini("b", "k")
    assert r1.truncated_count == 1

    # Bare string (no .name attr)
    bare_response = SimpleNamespace()
    bare_response.metadata = {"chapter_key": "x"}
    bare_response.error = None
    part = SimpleNamespace(text="partial")
    candidate = SimpleNamespace(
        content=SimpleNamespace(parts=[part]),
        finish_reason="MAX_TOKENS",  # bare string, no .name
    )
    bare_response.response = SimpleNamespace(
        candidates=[candidate], usage_metadata=None,
    )
    client_str = _make_gemini_client([bare_response])
    with patch("app.batch_providers._gemini_client", return_value=client_str):
        r2 = _fetch_gemini("b", "k")
    assert r2.truncated_count == 1


def test_fetch_gemini_normal_stop_is_not_truncated():
    """Sanity: finish_reason=STOP must NOT be flagged as truncated."""
    client = _make_gemini_client([
        _make_gemini_response(cid="ch_001", text="ok", finish_reason="STOP"),
    ])
    with patch("app.batch_providers._gemini_client", return_value=client):
        result = _fetch_gemini("b", "k")
    assert result.truncated_count == 0
    assert result.text_by_custom_id["ch_001"] == "ok"


# ── 4. finalize_batch_job fail-policy guard ──────────────────────────────────

class _FakeRunner:
    """Minimal stand-in for JobRunner — records the calls finalize makes
    on the fail path so we can assert no rescue was attempted."""

    def __init__(self, *, api_key="fake", cancelled=False, batch_meta=None):
        self._api_key = api_key
        self._cancelled = cancelled
        self._batch_meta = batch_meta or {}
        self.state_calls: list[dict] = []
        self.batch_state_calls: list[dict] = []

    async def is_cancelled(self, job_id):
        return self._cancelled

    async def get_batch_state(self, epub_id):
        return dict(self._batch_meta)

    async def set_state(self, job_id, **kw):
        self.state_calls.append({"job_id": job_id, **kw})

    async def set_batch_state(self, epub_id, **kw):
        self.batch_state_calls.append({"epub_id": epub_id, **kw})


def _make_batch_meta(num_chapters: int) -> tuple[dict, dict]:
    custom_id_map = {f"ch_{i:04d}": f"chap_{i}" for i in range(num_chapters)}
    meta = {
        "provider": "google",
        "provider_batch_id": "batches/x",
        "target_language": "Swedish",
        "model": "gemini/gemini-3.1-pro-preview",
        "custom_id_map": custom_id_map,
        "bilingual_mode": False,
        "bilingual_order": "translation_first",
    }
    return custom_id_map, meta


def test_finalize_auto_rescues_one_truncated_chapter(tmp_path):
    """D-161: a SMALL number of truncated chapters (≤ _AUTO_RESCUE_MAX_TRUNCATED)
    is a stochastic per-sub-batch repetition loop, not a systemic failure — it
    must NOT abort. Finalize gets past the guard into the reinsert + per-block
    rescue path (which physically cannot truncate), so the rest of the paid
    batch is salvaged instead of discarded."""
    from app import jobs

    _, meta = _make_batch_meta(5)
    runner = _FakeRunner(batch_meta=meta)

    # 4 chapters returned cleanly, 1 truncated → below the abort threshold.
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}": f"text_{i}" for i in range(4)},
        truncated_count=1,
        truncated_custom_ids=["ch_0004"],
    )

    sentinel = RuntimeError("got past the D-084 guard — expected")

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "book_paths", return_value=SimpleNamespace(
                 source=tmp_path / "missing.epub",
                 chapters=tmp_path / "chapters",
             )), \
             patch.object(jobs, "_install_usage_aggregator"), \
             patch.object(jobs, "_read_spine_documents", side_effect=sentinel):
            await jobs.finalize_batch_job(
                runner, job_id="job1", epub_id="epub1",
            )

    with pytest.raises(RuntimeError, match="got past the D-084 guard"):
        asyncio.run(_run())

    fail_calls = [c for c in runner.state_calls if c.get("status") == "failed"]
    assert not fail_calls, "one truncated chapter must auto-rescue, not abort"


def test_finalize_fails_when_many_chapters_truncated(tmp_path):
    """D-161: MORE than _AUTO_RESCUE_MAX_TRUNCATED truncated chapters signals a
    systemic issue (misconfigured cap / model looping on everything), where
    blanket realtime rescue would be a silent cost surprise — abort, even when
    the miss-ratio alone stays under the 50% threshold."""
    from app import jobs

    # 10 chapters, 7 clean, 3 truncated → miss-ratio 0.3 (under 0.5) but
    # truncated count 3 (> 2) trips the abort.
    _, meta = _make_batch_meta(10)
    runner = _FakeRunner(batch_meta=meta)
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}": f"text_{i}" for i in range(7)},
        truncated_count=3,
        truncated_custom_ids=["ch_0007", "ch_0008", "ch_0009"],
    )

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "book_paths", return_value=SimpleNamespace(
                 source=tmp_path / "missing.epub",
                 chapters=tmp_path / "chapters",
             )), \
             patch.object(jobs, "_install_usage_aggregator"):
            return await jobs.finalize_batch_job(
                runner, job_id="job1", epub_id="epub1",
            )

    out = asyncio.run(_run())

    assert out["status"] == "failed"
    assert "truncated" in out["error"].lower()
    assert "chap_7" in out["truncated"]
    fail_calls = [c for c in runner.state_calls if c.get("status") == "failed"]
    assert fail_calls, "many truncations must call set_state(status='failed')"
    fail_batch = [c for c in runner.batch_state_calls if c.get("status") == "failed"]
    assert fail_batch


def test_finalize_fails_when_more_than_half_missing(tmp_path):
    """If >50% of submitted chapters are missing, abort without rescue."""
    from app import jobs

    # 10 chapters submitted, only 4 returned → 60% missing.
    _, meta = _make_batch_meta(10)
    runner = _FakeRunner(batch_meta=meta)
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}": f"text_{i}" for i in range(4)},
        failed_count=6,
        failed_custom_ids=[f"ch_{i:04d}" for i in range(4, 10)],
    )

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "book_paths", return_value=SimpleNamespace(
                 source=tmp_path / "missing.epub",
                 chapters=tmp_path / "chapters",
             )), \
             patch.object(jobs, "_install_usage_aggregator"):
            return await jobs.finalize_batch_job(
                runner, job_id="job1", epub_id="epub1",
            )

    out = asyncio.run(_run())
    assert out["status"] == "failed"
    assert "missing" in out["error"].lower()


def test_finalize_does_not_fail_when_few_missing_no_truncation(tmp_path):
    """Sanity: a small miss-ratio (1/10) without truncation does NOT trip
    the new guard — existing rescue path should still run for legitimate
    per-request failures."""
    from app import jobs

    _, meta = _make_batch_meta(10)
    runner = _FakeRunner(batch_meta=meta)
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}": f"text_{i}" for i in range(9)},
        failed_count=1,
        failed_custom_ids=["ch_0009"],
    )

    sentinel = RuntimeError("got past the D-084 guard — expected")

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "book_paths", return_value=SimpleNamespace(
                 source=tmp_path / "missing.epub",
                 chapters=tmp_path / "chapters",
             )), \
             patch.object(jobs, "_install_usage_aggregator"), \
             patch.object(jobs, "_read_spine_documents", side_effect=sentinel):
            await jobs.finalize_batch_job(
                runner, job_id="job1", epub_id="epub1",
            )

    with pytest.raises(RuntimeError, match="got past the D-084 guard"):
        asyncio.run(_run())

    fail_calls = [c for c in runner.state_calls if c.get("status") == "failed"]
    assert not fail_calls


# ── 5. _finalize_batch_job_safe status promotion ─────────────────────────────

def test_finalize_safe_promotes_status_to_running():
    """Resume-after-restart: wrapper must set status='running' BEFORE
    invoking finalize_batch_job, so the UI doesn't keep showing the stale
    'interrupted' state from runner.start()'s recovery sweep."""
    from app import jobs

    runner = _FakeRunner()

    async def fake_finalize(runner_, *, job_id, epub_id):
        return {"epub_id": epub_id, "status": "complete"}

    async def _run():
        with patch.object(jobs, "finalize_batch_job", side_effect=fake_finalize):
            await jobs._finalize_batch_job_safe(runner, "job1", "epub1")

    asyncio.run(_run())

    assert runner.state_calls, "wrapper must call set_state at entry"
    first = runner.state_calls[0]
    assert first.get("status") == "running"
    assert first.get("phase") == "finalizing"


def test_fetch_gemini_continuation_is_truncation():
    """D-727: Argon says CONTINUATION, not MAX_TOKENS, at its 32 768 ceiling —
    as a bare string, since the google-genai enum has no such member."""
    resp = SimpleNamespace(metadata={"chapter_key": "x"}, error=None)
    cand = SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text="partial")]),
                           finish_reason="CONTINUATION")
    resp.response = SimpleNamespace(candidates=[cand], usage_metadata=None)
    with patch("app.batch_providers._gemini_client", return_value=_make_gemini_client([resp])):
        r = _fetch_gemini("b", "k")
    assert r.truncated_count == 1
