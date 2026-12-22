"""The user-selectable OpenAI reasoning level — and the three things that keep
it from being dangerous.

Everything asserted here was measured first; the numbers live in
`docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md` (94 real calls). What the code
must guarantee:

1. **The choice reaches exactly one pass.** The level is injected in
   `_acompletion_with_backoff`, the choke point EVERY realtime call goes
   through, so a knob wired the obvious way would also steer the glossary. D-371
   measured what that does on DeepSeek: two stages of the extraction chain
   returned nothing at all and the retry could not have succeeded.

2. **Polish never sees it.** Same model, same chapter, same 64 blocks, only the
   system prompt differs — gpt-5.6-sol translates 12/12 cleanly at `high` and
   burned the entire output cap on both polish calls.

3. **A level the model would reject can never be sent.** An unsupported value is
   not a soft failure: `UnsupportedParamsError` subclasses `BadRequestError`, is
   not in `_PROVIDER_ERRORS`, and is never retried — the job dies.
"""

from __future__ import annotations

import inspect

import pytest

from app import translator as T


@pytest.fixture(autouse=True)
def _reset_level():
    """Each test starts at the shipped default and leaves it there — the level
    is a contextvar, and a leaked binding would make the next test lie."""
    token = T.set_openai_effort(None)
    yield
    T._openai_effort.reset(token)


# ── 1. Exactly one pass reads the choice ────────────────────────────────────

_REASONING_MODEL = "gpt-5.6-sol"          # the family `high` is allowed on


@pytest.mark.parametrize("pass_kind", ["other", "polish", "glossary", "critic"])
def test_only_the_translate_pass_reads_the_choice(pass_kind: str) -> None:
    T.set_openai_effort("high")
    assert T._openai_reasoning_effort(_REASONING_MODEL, pass_kind=pass_kind) == "low", (
        f"pass_kind={pass_kind!r} must keep D-085's pin regardless of what the "
        f"user picked for the translation"
    )
    assert T._openai_reasoning_effort(_REASONING_MODEL, pass_kind="translate") == "high"


def test_an_unknown_pass_kind_gets_the_pin_not_the_choice() -> None:
    """The default polarity IS the safety argument: a future caller that does
    not know `pass_kind` exists must inherit today's behaviour, never a raised
    level. (D-374 inverted — a gate every caller must remember is the gate the
    next caller forgets.)"""
    T.set_openai_effort("high")
    assert T._openai_reasoning_effort(_REASONING_MODEL) == "low"


def test_the_glossary_path_cannot_see_the_choice() -> None:
    """The extraction chain builds its kwargs from `_extraction_thinking_kwargs`
    and then passes through `_normalize_openai_reasoning_kwargs` in the choke
    point. Drive both, exactly as app/glossary.py does, and assert the user's
    level is nowhere in the result."""
    T.set_openai_effort("high")
    kwargs = {"model": _REASONING_MODEL, "max_tokens": 8000}
    kwargs.update(T._extraction_thinking_kwargs(_REASONING_MODEL))   # glossary.py
    T._normalize_openai_reasoning_kwargs(_REASONING_MODEL, kwargs)   # the choke point
    assert kwargs.get("reasoning_effort") == "low", (
        "the glossary chain must never run at the translation's level — D-371"
    )


def test_the_choke_point_never_raises_the_level() -> None:
    """`_acompletion_with_backoff` serves translate, polish, critic and rescue
    and cannot tell them apart, so its normalizer must always resolve to the
    pin. The translate path gets its value in BEFORE this runs, and setdefault
    is what protects it."""
    T.set_openai_effort("high")
    for model in ("gpt-5.6-sol", "gpt-5.4", "gpt-5.5"):
        kwargs = {"model": model}
        T._normalize_openai_reasoning_kwargs(model, kwargs)
        assert kwargs["reasoning_effort"] == "low", model

    # …and a value already placed by the translate path survives it untouched.
    kwargs = {"model": _REASONING_MODEL, "reasoning_effort": "high"}
    T._normalize_openai_reasoning_kwargs(_REASONING_MODEL, kwargs)
    assert kwargs["reasoning_effort"] == "high"


def test_translate_opts_in_and_polish_does_not() -> None:
    """Source-level, because the opt-in is one keyword argument at one call site
    and its absence elsewhere is the whole design. `_post_blocks_to_llm` is
    shared by both passes; only the translate caller may pass the flag."""
    assert 'pass_kind="translate"' in inspect.getsource(T._request_translations)
    assert "pass_kind" not in inspect.getsource(T._request_polish)


# ── 2. The per-model gates ──────────────────────────────────────────────────

# Measured on the real translate prompt at full batch size. 5.6: 12 successes in
# 12. Older generations: 2 in 8, and the failures are runaways that fill the
# whole output cap and return no translation at all.
_HIGH_OK = ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-sol", "gpt-6-luna"]
_HIGH_DEGRADES = ["gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano"]


@pytest.mark.parametrize("model", _HIGH_OK)
def test_high_reaches_the_models_it_was_measured_on(model: str) -> None:
    T.set_openai_effort("high")
    assert T._openai_reasoning_effort(model, pass_kind="translate") == "high"


@pytest.mark.parametrize("model", _HIGH_DEGRADES)
def test_high_degrades_to_the_pin_on_older_models(model: str) -> None:
    """Degrades rather than errors, and that is deliberate: the level is saved
    per user and travels with the JOB, so it will routinely meet a model it was
    not chosen for. Failing there would break a run for a setting the user made
    in another context."""
    T.set_openai_effort("high")
    assert T._openai_reasoning_effort(model, pass_kind="translate") == "low", model


def test_off_is_withheld_from_o_series() -> None:
    """o3 answers `Unsupported value: 'reasoning_effort' does not support 'none'`
    — measured, a real 400. It is out of the picker now, but the id still
    arrives through the custom-endpoint box, and an "Off" saved from a GPT-5 run
    would otherwise kill the next run outright."""
    T.set_openai_effort("off")
    assert T._openai_reasoning_effort("o3", pass_kind="translate") == "low"
    assert T._openai_reasoning_effort("gpt-5.6-sol", pass_kind="translate") == "none"


def test_non_reasoning_models_get_no_parameter_at_all() -> None:
    """gpt-4.1 rejects `reasoning_effort` outright — None means the caller omits
    the field rather than sending something the model refuses."""
    for level in ("off", "low", "high"):
        T.set_openai_effort(level)
        assert T._openai_reasoning_effort("gpt-4.1", pass_kind="translate") is None
        assert T._openai_reasoning_effort("gpt-4.1-mini") is None


# ── 3. Nothing can raise the level by accident ──────────────────────────────

@pytest.mark.parametrize("junk", [None, "", "  ", "HIGH ", "medium", "xhigh",
                                  "minimal", "off!", "9"])
def test_an_unusable_value_resolves_to_the_default(junk) -> None:
    """The failure direction matters: the wrong answer here spends the user's
    money and can kill the job, so anything unrecognised must land on `low`.
    `medium`, `xhigh` and `minimal` are in the list on purpose — they are real
    API words this UI deliberately does not offer, so a hand-edited setting or
    an older frontend must not smuggle them through."""
    T.set_openai_effort(junk)
    assert T.openai_effort() in T._OPENAI_EFFORTS
    if isinstance(junk, str) and junk.strip().lower() == "high":
        return                                  # "HIGH " normalises, correctly
    assert T.openai_effort() == T._OPENAI_DEFAULT_EFFORT, junk


def test_the_shipped_vocabulary_is_the_measured_one() -> None:
    """`medium` was measured indistinguishable from `low` (46/83/97 vs
    63/128/138 reasoning tokens, n=3 each) and `xhigh` fills the entire output
    cap and returns nothing. Neither may appear in the picker."""
    assert T._OPENAI_EFFORTS == ("off", "low", "high")
    assert T._OPENAI_DEFAULT_EFFORT == "low"
    assert set(T._OPENAI_EFFORT_API) == set(T._OPENAI_EFFORTS)
    assert "medium" not in T._OPENAI_EFFORT_API.values()
    assert "xhigh" not in T._OPENAI_EFFORT_API.values()


def test_the_default_is_exactly_todays_behaviour() -> None:
    """The promise made when this was commissioned: nobody who leaves the
    control alone sees any change."""
    for model in ("gpt-5.6-sol", "gpt-5.5", "gpt-5.4", "gpt-5.4-nano", "o3"):
        assert T._openai_reasoning_effort(model, pass_kind="translate") == "low", model
        assert T._openai_reasoning_effort(model) == "low", model
    assert T._openai_reasoning_effort("gpt-4.1", pass_kind="translate") is None


# ── 4. The batch submitters ─────────────────────────────────────────────────

def test_batch_translate_reads_the_choice_and_batch_polish_does_not() -> None:
    """Source-level for the same reason as the realtime twin above: the two
    submitters are near-identical and the single differing keyword is the whole
    of the rule. Batch was verified to honour the field with a real batch."""
    from app import batch_providers as B

    translate_src = inspect.getsource(B._submit_openai)
    polish_src = inspect.getsource(B._submit_openai_polish_batch)
    assert '_openai_reasoning_effort(model, pass_kind="translate")' in translate_src
    # Matched on the CALL, not on the word: the polish submitter's comment names
    # `pass_kind` to explain why it does not pass one, and a test that forbade
    # the string would forbid the explanation.
    assert "_openai_reasoning_effort(model)" in polish_src
    assert 'pass_kind="translate"' not in polish_src


def test_the_control_is_wired_through_every_layer() -> None:
    """Six files have to agree for the level to leave the browser and reach a
    request, and most of them fail SILENTLY: a missing i18n key renders as a raw
    key, a missing element id makes the section invisible, a payload field the
    Rust struct does not declare is dropped in transit, and a level list that
    drifts offers something the sidecar will refuse.

    The same hand-mirroring risk `test_target_language_registry` exists for —
    that one was written after a list in five places had three of them broken.
    """
    import json as _json
    from pathlib import Path as _P

    root = _P(__file__).resolve().parents[1]
    en = _json.loads((root / "src/i18n/locales/en.json").read_text("utf-8"))
    main_ts = (root / "src/main.ts").read_text("utf-8")
    index_html = (root / "index.html").read_text("utf-8")
    lib_rs = (root / "src-tauri/src/lib.rs").read_text("utf-8")
    sidecar_rs = (root / "src-tauri/src/sidecar.rs").read_text("utf-8")

    # i18n — every string the section renders
    for key in ("adv.openaiReasoning.label", "adv.openaiReasoning.infoAria",
                "adv.openaiReasoning.off", "adv.openaiReasoning.low",
                "adv.openaiReasoning.high", "adv.openaiReasoning.note",
                "adv.openaiReasoning.inert",
                "prose.pop.adv.openaiReasoning.heading"):
        assert key in en, f"{key} missing from en.json"
    # The label must keep saying which pass it steers — unlike DeepSeek's, this
    # level does NOT reach polish, and a label that omits that promises wider
    # than it delivers.
    assert "translation only" in en["adv.openaiReasoning.label"].lower()

    # Markup — the ids main.ts looks up, and exactly the three offered levels
    for el in ("openai-reasoning-section", "openai-reasoning-select",
               "openai-reasoning-note", "openai-reasoning-inert"):
        assert f'id="{el}"' in index_html, f"#{el} missing from index.html"
    for level in T._OPENAI_EFFORTS:
        assert f'<option value="{level}"' in index_html, level
    for absent in ("medium", "xhigh", "minimal"):
        assert f'id="openai-reasoning-select"' in index_html
        assert f'<option value="{absent}" data-i18n="adv.openaiReasoning' not in index_html

    # Frontend state — default, persistence, and the pending value Cancel needs
    assert 'DEFAULT_OPENAI_REASONING: OpenaiReasoning = "low"' in main_ts
    assert "saveOpenaiReasoning(openaiReasoning)" in main_ts
    assert "openaiReasoningPending = null" in main_ts
    assert main_ts.count("      openaiReasoning,\n") >= 6, (
        "the level must ride on every job payload that carries deepseekThinking"
    )

    # Rust — declared on every command variant, and skipped when absent so the
    # existing "N required fields" JSON-shape tests keep holding
    assert sidecar_rs.count("openai_reasoning: Option<String>,") == 7
    assert lib_rs.count("openai_reasoning: Option<String>,") == 7
    assert lib_rs.count("                openai_reasoning,\n") == 7
    for decl in sidecar_rs.split("openai_reasoning: Option<String>,")[:-1]:
        assert 'skip_serializing_if = "Option::is_none"' in decl[-200:], (
            "every declaration needs the skip attribute — without it the field "
            "serializes as null and changes the command's JSON shape"
        )


def test_the_sidecar_binds_the_level_on_every_job() -> None:
    """Bound inside `_run()`, never in a handler body: `asyncio.create_task`
    copies the context at creation, so binding outside would leak the level into
    the dispatch loop and from there into the NEXT job."""
    from cli import sidecar

    src = inspect.getsource(sidecar._bind_deepseek_effort)
    assert 'set_openai_effort(payload.get("openai_reasoning"))' in src


def test_the_reasoning_control_moved_inline_and_narrowed_to_5_6() -> None:
    """It lived in the Advanced Options modal for every gpt-5.x; it now lives in
    the inline box under the model picker, for GPT-5.6 alone.

    The narrowing is the substance, not the move. "High" is the only level that
    measurably does anything (prose.pop.adv.openaiReasoning.p3: Off/Low/Medium
    "almost identical on real book text"), and High reaches 5.6 only (p4) — so
    on 5.4/5.5 every reachable setting was the same setting. Because the box now
    appears only where High works, the modal's "does nothing on this model" hint
    has no inline twin, and that absence is correct rather than an omission.
    """
    from pathlib import Path as _P

    root = _P(__file__).resolve().parents[1]
    html = (root / "index.html").read_text("utf-8")
    ts = (root / "src" / "main.ts").read_text("utf-8")

    for el in ("openai-reasoning-inline-section", "openai-reasoning-inline-select",
               "openai-reasoning-inline-info-btn",
               "openai-reasoning-inline-info-popover",
               "openai-reasoning-inline-info-close"):
        assert f'id="{el}"' in html, el
    # #openai-reasoning-inline-note was removed with the paragraph it held:
    # the cost warning is the High card's own text now, so a hidden <p> that
    # only ever appeared when High was selected said it twice.
    assert 'id="openai-reasoning-inline-note"' not in html
    assert "openaiReasoningInlineNote" not in ts

    # Inline, i.e. between the model picker and the glossary section — not in
    # the modal, which lives far below both.
    box = html.index('id="openai-reasoning-inline-section"')
    assert (html.index("<!-- /form-section: Translation model -->")
            < box < html.index("GLOSSARY, NAMES & STYLE")), (
        "the OpenAI reasoning section is not in the inline box"
    )

    # The gate is the 5.6 test, and the old wider one is gone rather than left
    # around to be picked up again by mistake.
    apply_body = ts.split("function applyInlineProviderOptions(): void {", 1)[1]
    apply_body = apply_body.split("\n}\n", 1)[0]
    assert "const isOpenaiReasoner = openaiReasoningHighReaches();" in apply_body
    assert "function openaiReasoningIsInPlay" not in ts, (
        "the every-gpt-5.x gate is dead now; leaving it invites a future caller "
        "to widen the control back without noticing why it was narrowed"
    )

    # Writes straight through — the inline box has no Save/Cancel.
    assert "openaiReasoning = loadOpenaiReasoningFrom(openaiReasoningInlineSelect.value);" in ts
    assert "saveOpenaiReasoning(openaiReasoning);" in ts

    # The modal section is hidden unconditionally, but its pending value is still
    # synced: Reset and Save still address it, and a stale level committed out of
    # a control nobody can see is exactly the bug the DeepSeek twin has a test for.
    modal = ts.split("function applyOpenaiReasoningSection(): void {", 1)[1]
    modal = modal.split("\n  }", 1)[0]
    assert "openaiReasoningSection.hidden = true;" in modal
    assert "openaiReasoningPending = openaiReasoning;" in modal
