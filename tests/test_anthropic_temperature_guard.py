"""D-134: claude-opus-4-8 rejects the `temperature` parameter outright.

Anthropic returns 400 invalid_request_error "temperature is deprecated for this
model" for any temperature value on opus-4-8 (confirmed empirically 2026-06-19),
which failed every request in a 76-request polish batch. The guard omits the
field for such models on both batch submit paths and the realtime path.

These tests assert the classifier and that the two Anthropic batch submitters
build request params WITHOUT temperature for opus-4-8 but WITH it for the
models that still accept it (sonnet-4-6, haiku-4-5).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app.batch_providers as bp
from app.translator import (
    _anthropic_rejects_temperature,
    _anthropic_thinks_by_default,
    _translate_thinking_kwargs,
)


# ── classifier ────────────────────────────────────────────────────────────────

def test_classifier_opus_rejects_temperature():
    assert _anthropic_rejects_temperature("claude-opus-4-8") is True


def test_classifier_sonnet5_rejects_temperature():
    # Confirmed empirically 2026-07-01 (litellm 1.83.14): temperature=0.7 → 400.
    assert _anthropic_rejects_temperature("claude-sonnet-5") is True
    assert _anthropic_rejects_temperature("anthropic/claude-sonnet-5") is True


def test_classifier_opus5_rejects_temperature():
    """And here the classifier is the ONLY guard, not a mirror of litellm.

    litellm 1.91.3 strips temperature for opus-4-8 itself, because opus-4-8 is
    in its bundled cost map. claude-opus-5 is NOT in that map (the app pins to
    it via LITELLM_LOCAL_MODEL_COST_MAP=True), so litellm forwards the
    parameter and Anthropic answers 400. Measured 2026-09-05 through
    get_optional_params under that pin. See docs/OPUS_5_INVESTIGATION.md §4.
    """
    assert _anthropic_rejects_temperature("claude-opus-5") is True
    assert _anthropic_rejects_temperature("anthropic/claude-opus-5") is True


def test_classifier_other_anthropic_models_accept_temperature():
    assert _anthropic_rejects_temperature("claude-sonnet-4-6") is False
    assert _anthropic_rejects_temperature("claude-haiku-4-5-20251001") is False


def test_classifier_is_prefix_agnostic():
    assert _anthropic_rejects_temperature("anthropic/claude-opus-4-8") is True
    assert _anthropic_rejects_temperature("ANTHROPIC/CLAUDE-OPUS-4-8") is True


def test_classifier_ignores_other_providers():
    for m in ("gpt-5.5", "o3", "mistral/mistral-large-latest",
              "gemini/gemini-3.1-pro-preview"):
        assert _anthropic_rejects_temperature(m) is False, m


# ── batch submitters omit/include temperature by model ────────────────────────

def _capture_requests():
    """Patch the Anthropic client+batches API; return a dict that will hold the
    requests_list passed to batches.create()."""
    captured: dict = {}

    class _FakeBatches:
        def create(self, requests):
            captured["requests"] = requests
            return SimpleNamespace(id="batch_test")

    return captured, _FakeBatches()


def _run_translate_submit(model):
    captured, fake_batches = _capture_requests()
    chapters = [{"ch_idx": 0, "chapter_id": "c1", "marked_text": "<p>hej</p>"}]
    with patch.object(bp, "_anthropic_client", MagicMock(return_value=object())), \
         patch.object(bp, "_anthropic_batches_api", MagicMock(return_value=fake_batches)):
        bp._submit_anthropic(
            model, chapters, "Swedish", None, "key", temperature=0.3)
    return captured["requests"][0]["params"]


def _run_polish_submit(model):
    captured, fake_batches = _capture_requests()
    chapter_specs = [{
        "chapter_id": "c1",
        "system_prompt": "system text",
        "block_batches": [[{"id": 0, "html": "<p>x</p>"}]],
    }]
    with patch.object(bp, "_anthropic_client", MagicMock(return_value=object())), \
         patch.object(bp, "_anthropic_batches_api", MagicMock(return_value=fake_batches)):
        bp._submit_anthropic_polish_batch(
            model, chapter_specs, "key", temperature=1.0)
    return captured["requests"][0]["params"]


def test_translate_batch_omits_temperature_for_opus():
    params = _run_translate_submit("claude-opus-4-8")
    assert "temperature" not in params
    # sanity: the rest of the request is still well-formed
    assert params["model"] == "claude-opus-4-8"
    assert "messages" in params and "system" in params


def test_translate_batch_keeps_temperature_for_sonnet():
    params = _run_translate_submit("claude-sonnet-4-6")
    assert "temperature" in params


def test_polish_batch_omits_temperature_for_opus():
    params = _run_polish_submit("claude-opus-4-8")
    assert "temperature" not in params
    assert params["model"] == "claude-opus-4-8"


def test_polish_batch_keeps_temperature_for_sonnet():
    params = _run_polish_submit("claude-sonnet-4-6")
    assert "temperature" in params
    assert params["temperature"] == 1.0


# ── Sonnet 5 thinking-disable (default adaptive thinking is ON) ────────────────
# Empirically 2026-07-01 (litellm 1.83.14): omitting `thinking` on Sonnet 5 ran
# adaptive thinking ~12× the output tokens on MT; disabling it via the raw field
# collapsed it. `reasoning_effort` crashes on 1.83.14 — must be the raw field.

def test_thinks_by_default_classifier():
    assert _anthropic_thinks_by_default("claude-sonnet-5") is True
    assert _anthropic_thinks_by_default("anthropic/claude-sonnet-5") is True
    # Opus 4.8 defaults thinking OFF already — must NOT be disabled.
    assert _anthropic_thinks_by_default("claude-opus-4-8") is False
    assert _anthropic_thinks_by_default("claude-sonnet-4-6") is False


def test_thinks_by_default_classifier_opus5():
    """Opus 5 flipped the default its predecessor set.

    Measured 2026-09-05, one literary paragraph, three runs per arm: omitting
    `thinking` produced 770/807/910 completion tokens against 451/467/455 with
    it disabled — 1.81×. The opus-4-8 control returned 470 both ways, which is
    the direct measurement behind the assertion above it.

    NOT the ~12× Sonnet 5 showed (D-179). Both numbers are real; neither
    transfers to the other model.
    """
    assert _anthropic_thinks_by_default("claude-opus-5") is True
    assert _anthropic_thinks_by_default("anthropic/claude-opus-5") is True


def test_opus5_membership_is_what_confers_the_reasoning_lever():
    """The ordering trap, pinned.

    `register_missing_model_costs()` confers supports_reasoning on a model only
    when `_sends_reasoning_lever()` says the realtime path sends a lever for it
    — and that predicate is computed by CALLING _translate_thinking_kwargs. So
    for a model litellm's bundled map has never heard of (opus-5, exactly as
    sonnet-5), membership in _ANTHROPIC_DISABLE_THINKING is what stops the
    thinking kwarg raising UnsupportedParamsError — a BadRequestError subclass
    that is not in _PROVIDER_ERRORS and is therefore never retried.

    Drop opus-5 from the frozenset and this fails, which is the signal that
    app/models.py must lose its entry in the same commit.
    """
    from app.translator import _sends_reasoning_lever

    assert _sends_reasoning_lever("claude-opus-5") is True


def test_translate_thinking_kwargs_sonnet5_disables():
    assert _translate_thinking_kwargs("claude-sonnet-5") == {"thinking": {"type": "disabled"}}


def test_translate_thinking_kwargs_opus5_disables():
    assert _translate_thinking_kwargs("claude-opus-5") == {"thinking": {"type": "disabled"}}


def test_translate_thinking_kwargs_noop_for_uncapped_models():
    assert _translate_thinking_kwargs("claude-sonnet-4-6") == {}
    assert _translate_thinking_kwargs("claude-opus-4-8") == {}
    # Gemini cap still flows through the merged helper unchanged.
    assert _translate_thinking_kwargs("gemini/gemini-2.5-pro") == {"reasoning_effort": "low"}


def test_translate_batch_disables_thinking_for_sonnet5():
    params = _run_translate_submit("claude-sonnet-5")
    assert params.get("thinking") == {"type": "disabled"}
    assert "temperature" not in params  # also stripped


def test_translate_batch_no_thinking_key_for_sonnet46():
    params = _run_translate_submit("claude-sonnet-4-6")
    assert "thinking" not in params


def test_polish_batch_disables_thinking_for_sonnet5():
    params = _run_polish_submit("claude-sonnet-5")
    assert params.get("thinking") == {"type": "disabled"}
    assert "temperature" not in params
