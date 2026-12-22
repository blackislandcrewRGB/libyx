"""The Anthropic thinking switch, pinned across every layer it has to cross.

A user-facing setting in this app travels en.json -> index.html -> main.ts ->
lib.rs -> sidecar.rs -> cli/sidecar.py -> app/translator.py, and almost every
link fails SILENTLY: a missing i18n key renders as the raw key, a missing
element id makes the section a no-op, a field the Rust command drops never
reaches Python, and an unbound contextvar reads as its default. The same
hand-mirroring risk `test_chapter_concurrency.py` was written for.

The stakes here are money in one direction only. The switch's OFF position is
what keeps two models from thinking on every call, billed as output — so every
assertion below is written so that a break falls towards off.
"""

from __future__ import annotations

import contextvars
import json
import re
from pathlib import Path

import pytest

from app.models import MODELS
from app.translator import (
    _ANTHROPIC_NO_OFF,
    _ANTHROPIC_THINKS_BY_DEFAULT,
    anthropic_thinking_kwargs,
    anthropic_thinking_on,
    set_anthropic_thinking,
)

_ROOT = Path(__file__).parent.parent


def _in_fresh_context(fn):
    """Run `fn` in its own context so a set_anthropic_thinking cannot leak into
    another test — the same isolation each sidecar job gets from its task."""
    return contextvars.copy_context().run(fn)


# ── the two models, and only those two ────────────────────────────────────
def test_the_switch_reaches_exactly_the_models_that_think_by_default() -> None:
    """Measured 2026-09-05, one sentence to translate, output tokens:

      Haiku 4.5   REJECTS `thinking` outright ("thinking is not supported on
                  this model") — it only knows the pre-4.6 budget_tokens form.
      Sonnet 4.6  128 with thinking vs 22 without: it CAN, but does not unless
                  asked, so off is already its behaviour.
      Opus 4.8    33 either way — the switch would be visibly inert.
      Sonnet 5    thinks by default.
      Opus 5      thinks by default.
      Haiku 5.5, Sonnet 5.5 think by default too (2026-10-15, raw API, one hard
                  literary paragraph, n=3: 594-1001 output tokens with the
                  parameter omitted vs 181-188 disabled on Haiku; 658-1002 vs
                  180-185 on Sonnet) — and unlike Haiku 4.5 they accept it.
    """
    assert _ANTHROPIC_THINKS_BY_DEFAULT == {
        "claude-sonnet-5", "claude-opus-5", "claude-haiku-5-5", "claude-sonnet-5-5",
        "claude-opus-5-6", "claude-sonnet-5-6",
    }


@pytest.mark.parametrize("model_id", [m.id for m in MODELS if m.provider == "anthropic"])
def test_every_anthropic_model_has_a_stated_thinking_default(model_id: str) -> None:
    """F1 from docs/OPUS_5_INVESTIGATION.md, in the narrow form the codebase can
    actually enforce: whatever a model's default is, asking the owner must
    produce an answer that is either an explicit instruction or a deliberate
    silence — never a crash, and never a value we did not choose.

    This is the test that would have caught Opus 5 flipping the default its
    predecessor set, and it is parametrised over the live registry so the next
    Anthropic model cannot ship without an answer here.
    """
    kwargs = anthropic_thinking_kwargs(model_id)
    if model_id in _ANTHROPIC_NO_OFF:
        assert kwargs == {"output_config": {"effort": "low"}}   # no off word (D-732)
    elif model_id in _ANTHROPIC_THINKS_BY_DEFAULT:
        # Sonnet 5.5 400s on "disabled" and wants "between_tools" (measured).
        off = "between_tools" if model_id == "claude-sonnet-5-5" else "disabled"
        assert kwargs == {"thinking": {"type": off}}, (
            f"{model_id} thinks unless told not to, so silence is not neutral — "
            f"the default job must send an explicit disable."
        )
    else:
        assert kwargs == {}, (
            f"{model_id} does not think unless asked, so the parameter must be "
            f"omitted. Haiku 4.5 REJECTS it outright; sending one 400s the job."
        )


# ── the switch itself ─────────────────────────────────────────────────────
def test_default_is_off() -> None:
    assert _in_fresh_context(anthropic_thinking_on) is False


@pytest.mark.parametrize("raw", [None, "", "off", "no", "0", "false", "adaptive",
                                "high", "  ", "ON_", 0, False, [], {}])
def test_everything_unrecognised_resolves_to_off(raw: object) -> None:
    """The polarity IS the safety argument. A payload from an older frontend, a
    typo, or a value a future build stops sending must never switch on a setting
    that costs money. Note "adaptive" and "high" are in this list deliberately:
    they are the wire words of the two OTHER providers' controls, and a payload
    that confused them must not be read as consent.
    """
    def _check() -> bool:
        set_anthropic_thinking(raw)
        return anthropic_thinking_on()

    assert _in_fresh_context(_check) is False


@pytest.mark.parametrize("raw", ["on", "ON", " on ", "true", "1", "yes", True])
def test_only_explicit_consent_switches_it_on(raw: object) -> None:
    def _check() -> bool:
        set_anthropic_thinking(raw)
        return anthropic_thinking_on()

    assert _in_fresh_context(_check) is True


def test_on_sends_adaptive_and_only_to_the_two() -> None:
    def _check() -> tuple[dict, dict, dict]:
        set_anthropic_thinking("on")
        return (anthropic_thinking_kwargs("claude-opus-5"),
                anthropic_thinking_kwargs("anthropic/claude-sonnet-5"),
                anthropic_thinking_kwargs("claude-opus-4-8"))

    opus5, sonnet5, opus48 = _in_fresh_context(_check)
    assert opus5 == {"thinking": {"type": "adaptive"}}
    assert sonnet5 == {"thinking": {"type": "adaptive"}}, "prefix-agnostic"
    # Not merely unaffected — Opus 4.8 measured 33 output tokens with thinking
    # allowed and 33 with it disabled, so honouring the switch there would buy
    # the user nothing while making the control look like it did something.
    assert opus48 == {}


def test_the_glossary_path_never_asks_the_switch() -> None:
    """`_extraction_thinking_kwargs` hardcodes disabled, deliberately.

    D-371 measured what a user's reasoning level does when it reaches an
    extraction chain: two stages returned no JSON at all and the job produced no
    glossary. A measurement on the prose pass does not transfer to that one.
    """
    from app.translator import _extraction_thinking_kwargs

    def _check() -> dict:
        set_anthropic_thinking("on")
        return _extraction_thinking_kwargs("claude-opus-5")

    assert _in_fresh_context(_check) == {"thinking": {"type": "disabled"}}


def test_realtime_and_batch_share_one_owner() -> None:
    """Both Anthropic batch submitters must ask `anthropic_thinking_kwargs`, not
    re-derive the rule. Three copies, one of them updated, is how a batch
    silently diverges from the realtime run it mirrors."""
    batch = (_ROOT / "app/batch_providers.py").read_text("utf-8")
    assert batch.count("anthropic_thinking_kwargs(model)") == 2, (
        "the two Anthropic batch submitters (translate + polish) must each go "
        "through the shared owner"
    )
    assert 'params["thinking"] = {"type": "disabled"}' not in batch, (
        "a hand-rolled copy of the rule has come back into the batch path"
    )


# ── the layers between the checkbox and the API call ──────────────────────
def test_the_switch_is_wired_across_every_layer() -> None:
    en = json.loads((_ROOT / "src/i18n/locales/en.json").read_text("utf-8"))
    main_ts = (_ROOT / "src/main.ts").read_text("utf-8")
    index_html = (_ROOT / "index.html").read_text("utf-8")
    sidecar_rs = (_ROOT / "src-tauri/src/sidecar.rs").read_text("utf-8")
    lib_rs = (_ROOT / "src-tauri/src/lib.rs").read_text("utf-8")
    sidecar_py = (_ROOT / "cli/sidecar.py").read_text("utf-8")

    for key in ("adv.anthropicThinking.label", "adv.anthropicThinking.infoAria",
                "adv.anthropicThinking.card.off.title",
                "adv.anthropicThinking.card.off.meta",
                "adv.anthropicThinking.card.on.title",
                "adv.anthropicThinking.card.on.meta",
                "adv.anthropicThinking.card.on.cost",
                "prose.pop.adv.anthropicThinking.heading",
                "prose.pop.adv.anthropicThinking.p1",
                "prose.pop.adv.anthropicThinking.p2",
                "prose.pop.adv.anthropicThinking.p3",
                "prose.pop.adv.anthropicThinking.p4"):
        assert key in en, key

    for el in ("anthropic-thinking-inline-section", "anthropic-thinking-inline-select",
               "anthropic-thinking-inline-cards", "anthropic-thinking-on-cost",
               "anthropic-thinking-inline-info-btn",
               "anthropic-thinking-inline-info-popover",
               "anthropic-thinking-inline-info-close"):
        assert f'id="{el}"' in index_html, el

    # The cards are a VIEW of the select, never a second store of the value —
    # the shape D-235 and D-249 are named after. So both wire words must exist
    # as card radios AND as options, and the commit path must go through the
    # select's own change event.
    for value in ("off", "on"):
        assert f'<input type="radio" name="anthropic-thinking-card" value="{value}" />' in index_html, value
        assert f'<option value="{value}"' in index_html, value
    assert 'bindCardsToSelect("anthropic-thinking-inline-cards"' in main_ts
    # The price badge is why this is cards and not a checkbox: a checkbox has
    # nowhere to say what ticking it costs, and the cost is per model.
    assert "renderAnthropicThinkingCostBadge" in main_ts

    assert "DEFAULT_ANTHROPIC_THINKING = false" in main_ts
    assert "saveAnthropicThinking(anthropicThinking)" in main_ts
    assert "anthropicThinkingPending" in main_ts, "Cancel must mean cancel"

    # Rust must carry the field on the way down, in both the Tauri command args
    # and the enum that is actually serialised to the sidecar.
    assert "anthropic_thinking: Option<String>," in lib_rs
    assert "anthropic_thinking: Option<String>," in sidecar_rs

    # …and Python must bind it per job, next to its two siblings.
    assert 'set_anthropic_thinking(payload.get("anthropic_thinking"))' in sidecar_py
    assert "anthropic_thinking=" in sidecar_py, "the run's row must record it"


def test_the_frontend_model_list_matches_the_backend_one() -> None:
    """main.ts decides whether to SHOW the control; translator.py decides whether
    it does anything. Drift means a checkbox that is offered and ignored, or a
    setting silently applied to a model the UI never offered it for."""
    main_ts = (_ROOT / "src/main.ts").read_text("utf-8")
    start = main_ts.index("const ANTHROPIC_THINKS_BY_DEFAULT")
    # From the `= [` and not from `start`: the type annotation is
    # `readonly string[]`, so the first `]` after `start` is that one.
    open_at = main_ts.index("= [", start)
    block = main_ts[open_at:main_ts.index("]", open_at)]
    listed = set(re.findall(r'"([^"]+)"', block))   # EXACT: an extra TS member fails too
    assert listed == _ANTHROPIC_THINKS_BY_DEFAULT, (
        f"src/main.ts lists {listed}, app/translator.py has "
        f"{_ANTHROPIC_THINKS_BY_DEFAULT}"
    )
    # And the priced multipliers cover exactly those models: a model the switch
    # reaches but the estimate does not price quotes a run at the no-thinking
    # figure, which is the shape D-534 fixed for DeepSeek.
    mstart = main_ts.index("const ANTHROPIC_THINKING_ON_MULT")
    mblock = main_ts[mstart:main_ts.index("};", mstart)]
    for model in _ANTHROPIC_THINKS_BY_DEFAULT:
        assert f'"{model}"' in mblock, (
            f"{model} can be switched on but ANTHROPIC_THINKING_ON_MULT does "
            f"not price it — the quote would ignore the setting."
        )


def test_thinking_on_raises_the_output_ceiling() -> None:
    """Anthropic counts thinking tokens INSIDE max_tokens, so a batch built for
    a 16 000-token answer shares that budget with the thinking.

    This is the DeepSeek and OpenAI-`high` shape, and on OpenAI it was measured
    rather than reasoned about: one call in four spent 16 000 of 16 000 on
    reasoning and returned no translation at all
    (`_OPENAI_REASONING_OUTPUT_TOKENS`). The switch must not ship without the
    matching raise. 64 000 probed as accepted on both models 2026-09-05.

    Gated on the model as well as the setting: a job carrying the switch from a
    previous model must not raise the ceiling on one that is never sent
    `thinking` at all.
    """
    from app.translator import _MAX_OUTPUT_TOKENS, _max_output_tokens_for

    def _check() -> dict[str, int]:
        set_anthropic_thinking("on")
        return {m: _max_output_tokens_for(m)
                for m in ("claude-opus-5", "claude-sonnet-5", "claude-opus-4-8")}

    off = {m: _max_output_tokens_for(m)
           for m in ("claude-opus-5", "claude-sonnet-5", "claude-opus-4-8")}
    assert set(off.values()) == {_MAX_OUTPUT_TOKENS}, off

    on = _in_fresh_context(_check)
    assert on["claude-opus-5"] == 64000
    assert on["claude-sonnet-5"] == 64000
    assert on["claude-opus-4-8"] == _MAX_OUTPUT_TOKENS, (
        "4.8 is never sent `thinking`, so raising its ceiling would only raise "
        "the cost of a runaway that cannot happen"
    )


def test_model_comparison_cards_price_thinking_off() -> None:
    """The per-model price badge must not carry the thinking setting.

    Reported from a real build: Opus 5 selected with Claude thinking on quoted
    ~$23.85 beside Opus 4.8's ~$14.38 on the same book — while Opus 5's own card
    text read "priced identically to Opus 4.8 ... so the same book costs the
    same". Both numbers were correct and the pair was nonsense: 4.8 cannot
    think, so it alone was quoted unmultiplied, and the grid whose whole job is
    comparison compared two different questions.

    Same rule the review pass already follows in that function ("a separate
    decision with its own toggle"). The setting's cost is stated where the
    setting lives instead.
    """
    main_ts = (_ROOT / "src/main.ts").read_text("utf-8")
    start = main_ts.index("const cardArgs = [modelId")
    block = main_ts[start:start + 2000]
    assert 'estimateJobCostUsd(...cardArgs, null, "point", null, false, "low")' in block, (
        "the model-card badge must pass anthropicThinkingOverride=false — "
        "otherwise two identically-priced models quote different figures"
    )
    for bound in ("low", "high"):
        assert f'estimateJobCostUsd(...cardArgs, null, "{bound}", null, false, "low")' in block, bound


def test_the_ui_promises_a_direction_not_an_amount() -> None:
    """The copy must not claim thinking fails to improve a translation — we have
    not measured that — and must lead with the cost being unpredictable.

    Written after a "+$16.55 on this book" badge was traced to a Sonnet 5
    multiplier of 12 that re-measurement put at 0.99. The lesson is not "fix the
    number"; it is that an adaptive setting has no one number to fix.
    """
    en = json.loads((_ROOT / "src/i18n/locales/en.json").read_text("utf-8"))
    banned = ("makes a translation better", "makes the text better",
              "no better", "improves anything")
    for key, text in en.items():
        if "hinking" not in key and "easoning" not in key:
            continue
        for phrase in banned:
            assert phrase not in text, (
                f"{key} claims thinking does not improve the output: {phrase!r}. "
                f"We have not measured that — say what it costs instead."
            )
    # The warning lives on the On card, not in a paragraph under the control:
    # `adv.anthropicThinking.risk` is gone and its sentence is the opening
    # clause of the card meta, shared word-for-word with the OpenAI and
    # DeepSeek cards next to it. What is pinned here is the promise, not
    # the address — an amount we cannot give in advance.
    assert "adv.anthropicThinking.risk" not in en
    assert "cannot say how much before the run" in en["adv.anthropicThinking.card.on.meta"]


# ── Claude 5.5 (measured 2026-10-15 against the raw API) ──────────────────
def test_sonnet_55_off_lever_is_between_tools_and_haiku_55_is_disabled() -> None:
    """Each model 400s on the other's word: Sonnet 5.5 rejects `disabled` ("send
    between_tools instead"), Haiku 5.5 rejects `between_tools` ("not supported
    for this model"). One shared constant would kill one of the two."""
    assert anthropic_thinking_kwargs("claude-sonnet-5-5") == {"thinking": {"type": "between_tools"}}
    assert anthropic_thinking_kwargs("anthropic/claude-sonnet-5-5") == {"thinking": {"type": "between_tools"}}
    assert anthropic_thinking_kwargs("claude-haiku-5-5") == {"thinking": {"type": "disabled"}}


@pytest.mark.parametrize("model_id", ["claude-haiku-5-5", "claude-sonnet-5-5"])
def test_55_models_reject_temperature_and_get_a_batch_cap(model_id: str) -> None:
    """Both 400 on temperature and top_p ("is deprecated for this model"), and a
    missing batch cap would fall back to 16 384 and truncate chapters."""
    from app.batch_providers import _BATCH_MAX_TOKENS_BY_MODEL
    from app.translator import _anthropic_rejects_temperature

    assert _anthropic_rejects_temperature(model_id)
    assert _BATCH_MAX_TOKENS_BY_MODEL[model_id] == 64000


@pytest.mark.parametrize("model_id", ["claude-haiku-5-5", "claude-sonnet-5-5"])
def test_55_models_survive_the_pinned_litellm_with_the_thinking_lever(model_id: str) -> None:
    """The real pinned litellm, no network: the `thinking` field must reach the
    wire shape unchanged and `temperature` must not be injected."""
    from litellm.utils import get_optional_params

    from app.translator import _translate_thinking_kwargs, ensure_model_costs_registered

    ensure_model_costs_registered()
    wire = get_optional_params(model=model_id, custom_llm_provider="anthropic",
                               max_tokens=1000, **_translate_thinking_kwargs(model_id))
    assert wire["thinking"] == anthropic_thinking_kwargs(model_id)["thinking"]
    assert "temperature" not in wire


# ── one spelling of "off" across every pass (second-review finding) ────────
@pytest.mark.parametrize("model_id", sorted(_ANTHROPIC_THINKS_BY_DEFAULT))
def test_every_pass_spells_thinking_off_the_same_way(model_id: str) -> None:
    """Prose, extraction (glossary realtime+batch) and paragraph actions must all
    send the model's own off word. Sonnet 5.5 400s on `disabled`, and the
    extraction helper kept a hardcoded copy after D-726."""
    from app.translator import _extraction_thinking_kwargs, anthropic_thinking_off

    off = anthropic_thinking_off(model_id)
    assert _in_fresh_context(lambda: anthropic_thinking_kwargs(model_id)) == off
    assert _extraction_thinking_kwargs(model_id) == off


def test_no_pass_hardcodes_the_off_word_for_anthropic() -> None:
    src = (_ROOT / "app/paragraph_actions.py").read_text("utf-8")
    assert '{"type": "disabled"}' not in src


@pytest.mark.parametrize("model_id", ["claude-sonnet-5", "claude-opus-5", "claude-opus-4-8",
                                      "claude-haiku-5-5", "claude-sonnet-5-5"])
def test_routed_claude_ids_classify_like_the_native_one(model_id: str) -> None:
    """src/main.ts::temperatureInert strips `openrouter/anthropic/`; the backend
    must agree or the slider says inert while the request still carries it."""
    from app.translator import _anthropic_rejects_temperature

    assert _anthropic_rejects_temperature(f"openrouter/anthropic/{model_id}")
    assert _anthropic_rejects_temperature(f"anthropic/{model_id}")
