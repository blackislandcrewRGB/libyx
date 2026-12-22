"""A slow Gemini batch says whether the model is overloaded (D-686).

Google's batch service retries a 503 inside the job and reports nothing about
it while the job runs — measured 2026-09-10: the AI Studio log showed a wall of
503s on gemini-3.8-flash while the batch object said only RUNNING. And its
per-request counts do not move mid-run (two live batches jumped from all
pending to all succeeded in one step), so a progress bar is not the answer.

What the screen can show is whether the same model answers one tiny realtime
call right now. These tests pin the classification, the schedule, and every
layer the reading crosses on its way to the batch box.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.batch_providers import gemini_model_health
from app.jobs import _GEMINI_HEALTH_AFTER_S, _GEMINI_HEALTH_EVERY_S, _gemini_health_due

genai_errors = pytest.importorskip("google.genai.errors")

_ROOT = Path(__file__).resolve().parents[1]
G38 = "gemini/gemini-3.8-flash"


def _client(effect):
    calls: list[dict] = []

    def _generate(**kw):
        calls.append(kw)
        if isinstance(effect, BaseException):
            raise effect
        return SimpleNamespace(text="ok")

    return SimpleNamespace(models=SimpleNamespace(generate_content=_generate)), calls


def _health(effect, model: str = G38):
    client, calls = _client(effect)
    with patch("app.batch_providers._gemini_client", return_value=client):
        return gemini_model_health(model, "key"), calls


def _api_error(cls, code: int):
    return cls(code, {"error": {"code": code, "message": "x", "status": "X"}})


# ── classification ──────────────────────────────────────────────────────────
def test_an_answer_is_ok():
    assert _health(None)[0] == {"state": "ok", "code": None}


@pytest.mark.parametrize("code", [503, 529])
def test_503_and_529_are_overloaded(code: int):
    assert _health(_api_error(genai_errors.ServerError, code))[0] == {
        "state": "overloaded", "code": code}


@pytest.mark.parametrize("cls,code", [
    ("ClientError", 429),   # the user's own quota, not Google being overloaded
    ("ClientError", 400),   # a request problem the poll reports on its own
    ("ClientError", 404),
    ("ServerError", 500),
])
def test_other_errors_are_unknown_not_overloaded(cls: str, code: int):
    state = _health(_api_error(getattr(genai_errors, cls), code))[0]
    assert state == {"state": "unknown", "code": code}


def test_a_non_api_failure_never_raises():
    assert _health(RuntimeError("network down"))[0] == {"state": "unknown", "code": None}


def test_the_probe_is_tiny_and_never_sends_minimal_to_38():
    """3.8 Flash rejects thinking_level MINIMAL with a 400 — which this probe
    would then misreport as unknown on exactly the model it exists for."""
    _, calls = _health(None)
    (call,) = calls
    assert call["model"] == "gemini-3.8-flash", "the SDK takes the bare id"
    cfg = call["config"]
    assert cfg.max_output_tokens <= 16
    assert str(cfg.thinking_config.thinking_level).lower().endswith("low")


# ── the schedule ────────────────────────────────────────────────────────────
NOW = 1_000_000.0


def _meta(**kw):
    base = {"provider": "google", "model": G38,
            "submitted_at": NOW - _GEMINI_HEALTH_AFTER_S - 1}
    base.update(kw)
    return base


def test_due_once_the_batch_has_waited_and_never_been_checked():
    assert _gemini_health_due(_meta(), NOW) is True


def test_not_due_while_the_batch_is_young():
    assert _gemini_health_due(_meta(submitted_at=NOW - 60), NOW) is False


def test_not_due_again_until_the_interval_has_passed():
    recent = {"state": "overloaded", "code": 503, "checked_at": NOW - 60}
    old = {"state": "overloaded", "code": 503,
           "checked_at": NOW - _GEMINI_HEALTH_EVERY_S - 1}
    assert _gemini_health_due(_meta(provider_health=recent), NOW) is False
    assert _gemini_health_due(_meta(provider_health=old), NOW) is True


@pytest.mark.parametrize("override", [
    {"provider": "openai"}, {"provider": "anthropic"}, {"model": None},
    {"submitted_at": None},
])
def test_never_due_off_gemini_or_without_what_it_needs(override: dict):
    assert _gemini_health_due(_meta(**override), NOW) is False


# ── the layers ──────────────────────────────────────────────────────────────
def test_the_poll_loop_asks_only_through_the_schedule_and_writes_beside_the_counts():
    src = (_ROOT / "app/jobs.py").read_text("utf-8")
    pending = src[src.index("if new_status == STATUS_PENDING:"):]
    pending = pending[: pending.index("continue")]
    assert "_gemini_health_due(meta, now)" in pending
    assert "gemini_model_health, meta[\"model\"], api_key" in pending
    assert 'progress_fields["provider_health"] = {**health, "checked_at": now}' in pending


def test_the_reading_reaches_the_batch_box():
    db_rs = (_ROOT / "src-tauri/src/db.rs").read_text("utf-8")
    assert "pub provider_health:      Option<ProviderHealth>," in db_rs
    assert 'v.get("provider_health")' in db_rs

    main_ts = (_ROOT / "src/main.ts").read_text("utf-8")
    assert 'const batchProgressHealth    = $("batch-progress-health");' in main_ts
    assert 'health.state === "overloaded"' in main_ts
    assert "healthAgeMs < BATCH_HEALTH_FRESH_MS" in main_ts, "a stale reading must not speak"
    assert 't("batch.progress.modelOverloaded"' in main_ts

    html = (_ROOT / "index.html").read_text("utf-8")
    assert '<p id="batch-progress-health" class="batch-progress-stall" hidden></p>' in html

    en = json.loads((_ROOT / "src/i18n/locales/en.json").read_text("utf-8"))
    text = en["batch.progress.modelOverloaded"]
    for placeholder in ("{{provider}}", "{{model}}", "{{code}}", "{{checkedAgo}}"):
        assert placeholder in text, placeholder
    # It offers the choice and does not claim to know what this batch is doing.
    assert "Cancel" in text and "likely" in text


def test_google_is_still_not_a_live_progress_provider():
    """The counts exist on the raw resource but freeze until the end — measured
    twice. If this ever changes, re-measure before adding Google: a frozen zero
    read as a real zero forfeits paid work on Cancel."""
    from app.batch_providers import _LIVE_PROGRESS_PROVIDERS, batch_progress

    assert "google" not in _LIVE_PROGRESS_PROVIDERS
    assert batch_progress("google", "b", "k") is None
