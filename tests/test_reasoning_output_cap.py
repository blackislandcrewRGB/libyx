"""What happens when a model's thinking eats the output ceiling.

Every assertion here comes from one production run on 2026-08-11: a DeepSeek
job at reasoning level `high`, watched live. Three bugs surfaced in eleven
minutes, and none of them was the user configuring anything wrong.

    19:23  pass1a-ish            24 070 / 26 400  (91%)  survived
    19:24  classify_candidates    8 000 /  8 000 (100%)  cut off, NO JSON
    19:26  (term slice)          14 760 / 15 669  (94%)  survived by 331 tokens
    19:29  run_term_pass         15 688 / 16 000  (98%)  cut off
    19:33  run_term_pass retry   16 000 / 16 000 (100%)  cut off AGAIN
    19:35  pass 1b (Pro)          4 411 /  6 718  (66%)  survived

The single sentence that explains all of it: **`max_tokens` is a ceiling on
reasoning PLUS answer**, and every cap in the glossary chain was sized when the
only thing under it was an answer.

The wider lesson, worth more than the fix: D-369 measured that DeepSeek's
reasoning levels are honoured, using short probe prompts, and recorded reasoning
as "constant-size per request (~325-1 576 tokens regardless of payload)". The
numbers above are 10-15x the top of that range and scale with the payload. A
probe can show that a control is obeyed without showing what obeying it costs.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from app.term_pass import TERM_PASS_MAX_TOKENS
from app.translator import (
    _extraction_max_tokens,
    _extraction_thinking_kwargs,
    _translate_thinking_kwargs,
    set_deepseek_effort,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
GLOSSARY = (REPO / "app" / "glossary.py").read_text(encoding="utf-8")
SIDECAR = (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")

FLASH = "deepseek/deepseek-v4-flash"
PRO = "deepseek/deepseek-v4-pro"


@pytest.fixture(autouse=True)
def _reset_effort():
    set_deepseek_effort("off")
    yield
    set_deepseek_effort("off")


# ── Bug 1: extraction inherited the translate level ─────────────────────────

@pytest.mark.parametrize("level", ["off", "low", "high", "max"])
def test_extraction_follows_the_translate_setting_and_is_given_room(level: str) -> None:
    """The two paths move together again — insulation was the wrong fix.

    Extraction was cut off from the user's level after 2026-08-11, when a `high`
    run cost two stages their entire answer. Every one of those stages died at
    its own `max_tokens` cap while the single stage with headroom survived, so
    the binding constraint was the ceiling, not the thinking. Session 265 raised
    the extraction ceiling for direct DeepSeek to 64 000 and reconnected the
    level.

    What must stay true is that the level and the room are never separated: the
    level reaching extraction against a pass-sized cap is the configuration that
    failed. `off` remains off, so the previous behaviour is one click away.
    """
    set_deepseek_effort(level)
    extraction = _extraction_thinking_kwargs(FLASH)["extra_body"]
    translate = _translate_thinking_kwargs(FLASH)["extra_body"]

    if level == "off":
        assert extraction == {"thinking": {"type": "disabled"}}
        assert translate == {"thinking": {"type": "disabled"}}
        return

    assert extraction["reasoning_effort"] == level
    assert extraction["thinking"] == {"type": "enabled"}
    assert _extraction_max_tokens(FLASH, TERM_PASS_MAX_TOKENS) >= 64000, (
        "extraction reasons without the ceiling that makes it safe"
    )
    assert translate["reasoning_effort"] == level, (
        "the translate path stopped following the user's choice — reconnecting "
        "extraction was not supposed to disturb it"
    )


def test_the_falsified_claim_is_not_still_being_asserted() -> None:
    """D-369's "constant-size per request" premise is what justified routing the
    user's level into extraction. It is false on real workloads, and the
    docstring that carried it must not keep teaching it to the next reader."""
    src = (REPO / "app" / "translator.py").read_text(encoding="utf-8")
    fn = src.split("def _extraction_thinking_kwargs(", 1)[1].split("\ndef ", 1)[0]
    assert "constant-size per request" not in fn or "falsifies" in fn, (
        "the docstring still states reasoning is constant-size per request "
        "without recording that production falsified it"
    )


# ── Bug 2: the retry could not succeed ──────────────────────────────────────

def test_truncation_raises_for_every_provider_not_just_custom_endpoints() -> None:
    """The retry appends the truncated reply and asks again against the SAME
    ceiling. The code always knew this — the comment said so — but only acted on
    it for custom endpoints, so DeepSeek paid for the doomed second call."""
    site = GLOSSARY.split('if finish_reason in ("length", "max_tokens"):', 1)[1]
    site = site.split("raw = _extract_json_payload", 1)[0]
    assert "raise GlossaryOutputTruncated(" in site, (
        "truncation no longer raises — it falls through to a retry that cannot "
        "succeed"
    )
    # The old gate. If it comes back, the built-in path silently retries again.
    guarded = re.search(r"if endpoint_tuning is not None:\s*\n\s*raise GlossaryOutputTruncated",
                        site)
    assert guarded is None, (
        "the raise is gated on endpoint_tuning again — a reasoning model on a "
        "built-in provider reaches the identical dead end"
    )


def test_every_caller_of_a_truncating_pass_degrades_rather_than_dying() -> None:
    """Widening the raise is only safe because the callers absorb it. Pass 1a is
    the deliberate exception (D-209: no glossary at all must abort, not silently
    translate a whole book without the one the user paid for)."""
    cands = (REPO / "app" / "glossary_candidates.py").read_text(encoding="utf-8")
    assert "except Exception as exc:" in cands and "return 0" in cands, (
        "classify_candidates no longer degrades — a truncation would now sink "
        "the run"
    )
    terms = (REPO / "app" / "term_pass.py").read_text(encoding="utf-8")
    tail = terms.split("caller=\"run_term_pass\"", 1)[1]
    assert "continue" in tail.split("results.absorb", 1)[0], (
        "the term pass no longer skips a failed slice — one truncated slice "
        "would lose the whole pass"
    )


# ── Bug 3: Pass 1b ignored cancel ───────────────────────────────────────────

def test_pass_1b_takes_a_should_stop() -> None:
    """The most expensive single call in the chain, and the only paid step that
    ignored a cancel. A user cancelled and watched the run start it anyway."""
    fn = GLOSSARY.split("async def build_style_analysis_realtime(", 1)[1]
    sig = fn.split(")", 1)[0]
    assert "should_stop" in sig, "Pass 1b still cannot be cancelled"
    body = fn.split('"""', 2)[2].split("\nasync def ", 1)[0]
    assert body.count("await should_stop()") >= 2, (
        "Pass 1b checks the cancel fewer than twice — it makes up to three paid "
        "calls, and each one a cancelled user does not want is money spent"
    )


def test_both_pass_1b_call_sites_pass_the_cancel() -> None:
    """Two entry points reach this pass: the full chain and the voice upgrade on
    an existing glossary. Both spend the same money."""
    assert SIDECAR.count("build_style_analysis_realtime(") == 2, (
        "the number of Pass 1b call sites changed — check the new one honours "
        "the cancel"
    )
    for chunk in SIDECAR.split("build_style_analysis_realtime(")[1:]:
        call = chunk.split(")", 1)[0]
        assert "should_stop" in call, (
            "a Pass 1b call site does not pass should_stop — that path cannot "
            "be cancelled"
        )


def test_a_cancel_is_not_reported_as_a_failure() -> None:
    """Falling into the generic handler would raise the "voice & style couldn't
    be built" banner and stamp voice_degraded on the book — describing a fault
    for something the user chose."""
    assert "class GlossaryPassCancelled" in GLOSSARY
    assert SIDECAR.count("except GlossaryPassCancelled:") == 2, (
        "a Pass 1b call site treats a cancel as a failure"
    )
    for chunk in SIDECAR.split("except GlossaryPassCancelled:")[1:]:
        handler = chunk.split("except Exception", 1)[0]
        # Comments stripped: the rule is about what the handler DOES, and the
        # comment above it names the flag precisely to explain why it must not
        # be set. An earlier version of this test failed on its own explanation.
        code = "\n".join(ln for ln in handler.splitlines()
                         if not ln.strip().startswith("#"))
        assert "voice_degraded" not in code, (
            "the cancel handler stamps voice_degraded — that flag means the "
            "pass was paid for and failed, not that it was stopped"
        )
        assert 'status="cancelled"' in code


# ── Bug 4: no way to stop a realtime glossary run ───────────────────────────

def test_the_realtime_glossary_screen_offers_a_cancel() -> None:
    """The button and its handler existed; they were reachable only through the
    batched chain's poll, which never runs on a realtime job. A user who wanted
    to stop a pass had to quit the app."""
    fn = TS.split("function paintGlossaryRealtimeJourney(", 1)[1].split("\n}", 1)[0]
    assert "glossaryChainCancelBtn.hidden" in fn, (
        "the realtime timeline never shows the cancel button"
    )
    # The VALUE assigned, not merely the presence of the assignment: writing
    # `hidden = true` there leaves the statement (and the now-unused predicate
    # above it) in place, and an earlier version of this test passed on exactly
    # that mutation.
    rhs = fn.split("glossaryChainCancelBtn.hidden =", 1)[1].split(";", 1)[0].strip()
    assert rhs not in ("true", "false"), (
        f"the cancel button's visibility is hardcoded to {rhs} — it must follow "
        f"whether the run still has a station to stop"
    )
    # …and the predicate it follows is derived from the stations' own state.
    assert 'status === "running"' in fn or 'status === "pending"' in fn, (
        "the cancel is shown without checking whether anything is still running"
    )
    assert rhs.lstrip("!") in fn.split("glossaryChainCancelBtn.hidden", 1)[0], (
        "the value assigned is not computed anywhere above the assignment"
    )


def test_the_cancel_hint_matches_the_speed_it_describes() -> None:
    """The batched wording says the running step "has been sent to the
    provider" — that is the queue, and it is wrong for a realtime run. Both
    versions must make the same promise about money."""
    import json

    en = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))
    assert "glossaryChain.cancelHint.realtime" in en
    assert "sent to the provider" not in en["glossaryChain.cancelHint.realtime"]
    for key in ("glossaryChain.cancelHint", "glossaryChain.cancelHint.realtime"):
        assert "billed" in en[key], (
            f"{key} no longer says the in-flight request is billed either way — "
            f"that is the one fact a user needs before pressing cancel"
        )
    # The assignment inside the GLOSSARY cancel handler specifically. Anchoring
    # on `extra.textContent` alone finds the translate/polish one first, and
    # anchoring on the key name finds the en.json lookup — both measured
    # something other than the thing under test.
    handler = TS.split("glossaryChainCancelBtn.addEventListener", 1)[1]
    assign = handler.split("extra.textContent =", 1)[1].split(";", 1)[0]
    assert "glossaryChainSeen" in assign, (
        "the hint is no longer chosen by speed — a realtime run would be told "
        "its step was sent to a provider queue it never used"
    )
    assert "cancelHint.realtime" in assign
