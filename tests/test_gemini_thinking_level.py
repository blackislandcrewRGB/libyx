"""The Gemini 3.8 Flash thinking level (D-684), pinned across every layer.

Same shape as `test_anthropic_thinking_switch.py`: a setting travels en.json ->
index.html -> main.ts -> lib.rs -> sidecar.rs -> cli/sidecar.py ->
app/translator.py, and nearly every link fails silently.

Two measurements drive what is pinned here, both from
scripts/diag/gemini38_thinking_cost.py on a real 64-block batch:

  * `low` spent 0 output tokens on thinking (n=3) — the level every Gemini 3
    translate call has always sent, and the default.
  * `medium` at the old 16 000 ceiling spent 15 361 of 15 996 output tokens on
    thinking and returned NO translation. A raised level without a raised
    ceiling is a dead chapter, so the two ship together.

And one from the same day that is not about the choice at all: 3.8 Flash
rejects `thinking_level=minimal` with a 400, which is what `none` becomes on
any gemini-3 flash id — so every extraction call would have died.
"""

from __future__ import annotations

import contextvars
import json
import re
from pathlib import Path

import pytest

from app.translator import (
    _GEMINI_CHOICE_MODELS,
    _GEMINI_DEFAULT_EFFORT,
    _GEMINI_EFFORTS,
    _GEMINI_REASONING_OUTPUT_TOKENS,
    _GEMINI_REASONING_TIMEOUT_S,
    _LITELLM_TIMEOUT_DEFAULT,
    _MAX_OUTPUT_TOKENS,
    _extraction_thinking_kwargs,
    _gemini_translate_effort,
    _max_output_tokens_for,
    _timeout_for,
    gemini_effort,
    set_gemini_effort,
)

_ROOT = Path(__file__).parent.parent
G38 = "gemini/gemini-3.8-flash"


def _fresh(fn):
    """Each sidecar job gets its own context; so does each check here."""
    return contextvars.copy_context().run(fn)


def _at(level: object, fn):
    def _run():
        set_gemini_effort(level)
        return fn()
    return _fresh(_run)


# ── the level itself ──────────────────────────────────────────────────────
def test_the_default_is_low_the_level_gemini_3_always_got() -> None:
    assert _GEMINI_DEFAULT_EFFORT == "low"
    assert _fresh(gemini_effort) == "low"


@pytest.mark.parametrize("raw", [None, "", "off", "none", "minimal", "max",
                                 "on", "adaptive", "HIGHER", 0, False, []])
def test_everything_unrecognised_resolves_to_low(raw: object) -> None:
    """`minimal` and `none` are in the list on purpose: they are the words that
    400 on this model, and a payload carrying them must not reach the wire."""
    assert _at(raw, gemini_effort) == "low"


@pytest.mark.parametrize("raw,expected", [("low", "low"), ("MEDIUM", "medium"),
                                          (" high ", "high")])
def test_the_three_levels_the_model_accepts(raw: str, expected: str) -> None:
    assert _at(raw, gemini_effort) == expected


def test_the_levels_are_exactly_what_the_model_accepts() -> None:
    assert _GEMINI_EFFORTS == ("low", "medium", "high")


# ── which model, which pass ───────────────────────────────────────────────
def test_the_level_reaches_gemini_38_flash_only() -> None:
    # Argon joined in D-727 (low/medium/high all measured accepted).
    assert _GEMINI_CHOICE_MODELS == {
        "gemini-3.8-flash", "gemini-4-argon", "gemini-4-carbon", "gemini-helium"}

    def _check() -> dict:
        return {m: _gemini_translate_effort(m) for m in (
            G38, "gemini-3.8-flash", "gemini/gemini-3.1-pro-preview",
            "gemini/gemini-3.5-flash-lite", "gemini/gemini-3.6-flash",
            "openrouter/google/gemini-3.8-flash", "gpt-5.6-terra")}

    got = _at("high", _check)
    assert got[G38] == "high"
    assert got["gemini-3.8-flash"] == "high", "the batch path strips the prefix"
    for model, level in got.items():
        if model not in (G38, "gemini-3.8-flash"):
            assert level is None, model


def test_polish_and_rescue_keep_the_pin() -> None:
    """The shared translate/polish helper must still say `low`; only the
    translate call site in `_post_blocks_to_llm` overwrites it."""
    from app.translator import _translate_thinking_kwargs

    assert _at("high", lambda: _translate_thinking_kwargs(G38)) == {
        "reasoning_effort": "low"}
    src = (_ROOT / "app/translator.py").read_text("utf-8")
    body = src[src.index("async def _post_blocks_to_llm"):]
    body = body[:body.index("response = await _acompletion_with_backoff")]
    branch = body[body.index('if pass_kind == "translate":'):]
    assert "_gemini_translate_effort(model)" in branch, (
        "the Gemini level must be applied inside the translate-only branch")


def test_batch_translate_reads_the_level_and_polish_does_not() -> None:
    from app.batch_providers import _gemini_thinking_config

    def _levels() -> tuple[str, str, str]:
        return (str(_gemini_thinking_config(G38, pass_kind="translate").thinking_level),
                str(_gemini_thinking_config(G38).thinking_level),
                str(_gemini_thinking_config("gemini/gemini-3.1-pro-preview",
                                            pass_kind="translate").thinking_level))

    translate, polish, other = _at("high", _levels)
    assert translate.lower().endswith("high")
    assert polish.lower().endswith("low")
    assert other.lower().endswith("low")

    src = (_ROOT / "app/batch_providers.py").read_text("utf-8")
    assert src.count('_gemini_thinking_config(model, pass_kind="translate")') == 1, (
        "exactly one Gemini batch submitter — translate — reads the level")


# ── the pairs that must ship with a raised level ──────────────────────────
def test_a_raised_level_raises_the_ceiling_and_low_does_not() -> None:
    assert _at("low", lambda: _max_output_tokens_for(G38)) == _MAX_OUTPUT_TOKENS
    for level in ("medium", "high"):
        assert _at(level, lambda: _max_output_tokens_for(G38)) == _GEMINI_REASONING_OUTPUT_TOKENS
    # Not on a model the level never reaches.
    assert _at("high", lambda: _max_output_tokens_for(
        "gemini/gemini-3.1-pro-preview")) == _MAX_OUTPUT_TOKENS
    # 65 536 is the model's own output limit (litellm's live map).
    assert _GEMINI_REASONING_OUTPUT_TOKENS <= 65536


def test_the_clock_survives_the_ceiling() -> None:
    """A ceiling the model is allowed to fill is a ceiling the clock has to
    survive (the OpenAI and DeepSeek pairs). Derived from the slowest sustained
    rate the probe measured at a raised level, not from the comment."""
    slowest_tok_per_s = 150.0
    need = _GEMINI_REASONING_OUTPUT_TOKENS / slowest_tok_per_s
    assert _GEMINI_REASONING_TIMEOUT_S >= need, (_GEMINI_REASONING_TIMEOUT_S, need)
    assert _at("high", lambda: _timeout_for(G38)) == _GEMINI_REASONING_TIMEOUT_S
    assert _at("low", lambda: _timeout_for(G38)) == _LITELLM_TIMEOUT_DEFAULT


# ── extraction: the 400 that is not about the choice ──────────────────────
def test_extraction_sends_low_where_minimal_is_rejected() -> None:
    assert _extraction_thinking_kwargs(G38) == {"reasoning_effort": "low"}
    for other in ("gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash-lite",
                  "gemini/gemini-3.1-pro-preview"):
        assert _extraction_thinking_kwargs(other) == {"reasoning_effort": "none"}, other
    # And the user's level never reaches extraction.
    assert _at("high", lambda: _extraction_thinking_kwargs(G38)) == {
        "reasoning_effort": "low"}


def test_no_model_in_the_picker_is_sent_minimal_if_it_rejects_it() -> None:
    """Walks the live registry, like the D-241 gate beside it: what litellm
    would put on the wire for each Gemini extraction request, checked against
    the models known to reject MINIMAL."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    from app.batch_schema import SchemaRequest, _gemini_thinking_config
    from app.models import MODELS
    from app.translator import _gemini_rejects_minimal

    from app.translator import gemini_caps

    for m in (m.id for m in MODELS if m.id.startswith("gemini/")):
        if gemini_caps(m) is not None:
            # D-727: no litellm mapping in between — the level IS the wire value.
            kw = _extraction_thinking_kwargs(m)["thinkingConfig"]["thinkingLevel"]
            assert kw != "minimal", m
            continue
        effort = _extraction_thinking_kwargs(m)["reasoning_effort"]
        wire = VertexGeminiConfig._map_reasoning_effort_to_thinking_level(
            effort, m.split("/", 1)[1])["thinkingLevel"]
        batch = _gemini_thinking_config(SchemaRequest(
            custom_id="x", model=m, system_prompt="s", user_content="u",
            schema={"type": "object"}, schema_name="FastGlossary",
            max_tokens=100, cap_thinking=True))
        if _gemini_rejects_minimal(m):
            assert str(wire).lower() != "minimal", m
            assert batch.thinking_level.value.lower() != "minimal", m


# ── the layers between the card and the API call ──────────────────────────
def test_the_level_is_wired_across_every_layer() -> None:
    en = json.loads((_ROOT / "src/i18n/locales/en.json").read_text("utf-8"))
    main_ts = (_ROOT / "src/main.ts").read_text("utf-8")
    index_html = (_ROOT / "index.html").read_text("utf-8")
    sidecar_rs = (_ROOT / "src-tauri/src/sidecar.rs").read_text("utf-8")
    lib_rs = (_ROOT / "src-tauri/src/lib.rs").read_text("utf-8")
    sidecar_py = (_ROOT / "cli/sidecar.py").read_text("utf-8")

    for key in ("adv.geminiThinking.label", "adv.geminiThinking.infoAria",
                "adv.geminiThinking.group.aria",
                "adv.geminiThinking.card.low.title", "adv.geminiThinking.card.low.meta",
                "adv.geminiThinking.card.medium.title", "adv.geminiThinking.card.medium.meta",
                "adv.geminiThinking.card.high.title", "adv.geminiThinking.card.high.meta",
                "adv.geminiThinking.card.cost", "adv.geminiThinking.card.cost.title",
                "prose.pop.adv.geminiThinking.heading",
                "prose.pop.adv.geminiThinking.p1", "prose.pop.adv.geminiThinking.p2",
                "prose.pop.adv.geminiThinking.p3"):
        assert key in en, key

    for el in ("gemini-thinking-inline-section", "gemini-thinking-inline-select",
               "gemini-thinking-inline-cards", "gemini-thinking-medium-cost",
               "gemini-thinking-high-cost", "gemini-thinking-inline-info-btn",
               "gemini-thinking-inline-info-popover",
               "gemini-thinking-inline-info-close"):
        assert f'id="{el}"' in index_html, el

    for value in _GEMINI_EFFORTS:
        assert f'<input type="radio" name="gemini-thinking-card" value="{value}" />' in index_html, value
    assert 'bindCardsToSelect("gemini-thinking-inline-cards"' in main_ts
    assert "renderGeminiThinkingCostBadges" in main_ts
    assert 'DEFAULT_GEMINI_THINKING: GeminiThinking = "low"' in main_ts
    assert "saveGeminiThinking(geminiThinking)" in main_ts
    assert main_ts.count("geminiThinking: geminiThinkingWire(),") >= 8, (
        "every command that already carries anthropicThinking must carry this")

    assert "gemini_thinking: Option<String>," in lib_rs
    assert "gemini_thinking: Option<String>," in sidecar_rs
    assert lib_rs.count("gemini_thinking: Option<String>,") == \
        lib_rs.count("anthropic_thinking: Option<String>,")
    assert sidecar_rs.count("gemini_thinking: Option<String>,") == \
        sidecar_rs.count("anthropic_thinking: Option<String>,")

    assert 'set_gemini_effort(payload.get("gemini_thinking"))' in sidecar_py
    assert "gemini_thinking=gemini_effort()" in sidecar_py


def test_hyphen_repair_never_sends_minimal_to_38(monkeypatch) -> None:
    """The PDF import's hyphen repair has its own lever, `reasoning_effort=
    "disable"`, which litellm turns into MINIMAL on any gemini-3 flash id — the
    same 400 as extraction, on a third call site."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import litellm

    from app.hyphen_repair import Candidate, _ask

    sent: list[dict] = []
    reply = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="1 join"))])

    async def _record(**kw):
        sent.append(kw)
        return reply

    monkeypatch.setattr(litellm, "acompletion", AsyncMock(side_effect=_record))
    item = [Candidate("mean", "time", "in the", "we", "join")]
    for model in (G38, "gemini/gemini-3.1-flash-lite"):
        asyncio.run(_ask(model, item))
    assert sent[0]["reasoning_effort"] == "low"
    assert sent[1]["reasoning_effort"] == "disable"


def test_no_catalog_calls_the_38_text_by_its_36_name() -> None:
    """A key whose English text now names 3.8 must not be one the other
    catalogs already translated while it named 3.6. They keep the old
    translation until the release sweep, so reusing the key put "Gemini 3.6
    Flash — 95 %" beside the 3.8 option in the Swedish UI — the D-583 shape,
    found in the Browser pane after verify was green. New text, new key; the
    fallback is then correct English, not wrong Swedish.

    Stale means a translation that says 3.6 where English says 3.8 — so it
    carries fewer 3.8s than English. A bare "3.6" is not enough: English may
    name 3.6 itself (the predecessor in `generousTier38`), and every correct
    translation then does too."""
    en = json.loads((_ROOT / "src/i18n/locales/en.json").read_text("utf-8"))
    mentions_38 = {k: v.count("3.8") for k, v in en.items() if "3.8" in v}
    assert mentions_38, "no English text names 3.8 — has the swap been reverted?"
    stale: list[str] = []
    for path in sorted((_ROOT / "src/i18n/locales").glob("*.json")):
        if path.name == "en.json" or path.name.startswith("."):
            continue
        catalog = json.loads(path.read_text("utf-8"))
        for k, want in mentions_38.items():
            text = str(catalog.get(k, ""))
            if "3.6" in text and text.count("3.8") < want:
                stale.append(f"{path.stem}:{k}")
    assert not stale, stale


def test_the_retired_36_still_prices_and_labels_old_books() -> None:
    """3.6 left the picker, not the history. Its PRICING row prices books
    already translated with it, and the cost-history table and the colophon
    must keep naming it — dropping the display entry turned old rows into the
    raw id `gemini-3.6-flash` in the first cut of D-684."""
    from app.colophon import COLOPHON_MODEL_LABELS
    from app.models import MODELS
    from app.pricing import PRICING, normalize_model_name

    assert "gemini/gemini-3.6-flash" not in {m.id for m in MODELS}
    assert normalize_model_name("gemini-3.6-flash") == "gemini/gemini-3.6-flash"
    assert "gemini/gemini-3.6-flash" in PRICING
    assert COLOPHON_MODEL_LABELS["gemini/gemini-3.6-flash"] == "Gemini 3.6 Flash"
    main_ts = (_ROOT / "src/main.ts").read_text("utf-8")
    names = main_ts[main_ts.index("const MODEL_DISPLAY_NAMES"):]
    names = names[: names.index("};")]
    assert '"gemini/gemini-3.6-flash":        "Gemini 3.6 Flash"' in names


def test_the_frontend_lists_match_the_backend() -> None:
    main_ts = (_ROOT / "src/main.ts").read_text("utf-8")
    levels = re.search(r"GEMINI_THINKING_LEVELS = \[([^\]]*)\]", main_ts)
    assert levels and tuple(re.findall(r'"([^"]+)"', levels.group(1))) == _GEMINI_EFFORTS
    models = main_ts[main_ts.index("const GEMINI_THINKING_MODELS"):]
    models = models[models.index("= [") : models.index("];")]
    listed = {m.split("/", 1)[1] for m in re.findall(r'"([^"]+)"', models)}
    assert listed == set(_GEMINI_CHOICE_MODELS)
    # A level the estimate does not price quotes a run at the no-thinking figure.
    mult = main_ts[main_ts.index("const GEMINI_THINKING_OUTPUT_MULT"):]
    mult = mult[: mult.index("};")]
    for level in ("medium", "high"):
        assert f"{level}:" in mult, level


# ── Gemini 4 Argon (D-727): the caps adapter ──────────────────────────────
def test_argon_is_asked_by_level_through_the_raw_kwarg() -> None:
    from app.translator import gemini_thinking_lever, _translate_thinking_kwargs

    assert _translate_thinking_kwargs("gemini/gemini-4-argon") == {
        "thinkingConfig": {"thinkingLevel": "low"}}
    assert gemini_thinking_lever("gemini/gemini-4-argon", "high") == {
        "thinkingConfig": {"thinkingLevel": "high"}}
    # `minimal` 400s on Argon — the lever never sends it.
    assert gemini_thinking_lever("gemini/gemini-4-argon", "minimal") == {
        "thinkingConfig": {"thinkingLevel": "low"}}
    # 3.x keeps reasoning_effort, byte for byte.
    assert gemini_thinking_lever(G38, "high") == {"reasoning_effort": "high"}


def test_argon_kwarg_survives_the_pinned_litellm() -> None:
    """The lever is litellm's provider-specific pass-through, which is not a
    documented contract — pin it. Measured live: 2 489 thought tokens at high."""
    import litellm
    from litellm.utils import get_optional_params

    op = get_optional_params(model="gemini-4-argon", custom_llm_provider="gemini",
                             max_tokens=100, thinkingConfig={"thinkingLevel": "high"})
    assert op.get("thinkingConfig") == {"thinkingLevel": "high"}, op
    assert "temperature" not in op   # litellm injects 1.0 only for "gemini-3" ids


def test_argon_batch_config_is_level_capped_and_sampling_free() -> None:
    from app.batch_providers import _BATCH_MAX_TOKENS_BY_MODEL, _gemini_thinking_config
    from app.translator import gemini_ignores_sampling, model_output_ceiling

    assert _BATCH_MAX_TOKENS_BY_MODEL["gemini-4-argon"] == 32768
    assert model_output_ceiling("gemini/gemini-4-argon") == 32768
    assert model_output_ceiling(G38) is None
    assert gemini_ignores_sampling("gemini/gemini-4-argon")
    assert not gemini_ignores_sampling(G38)
    cfg = _gemini_thinking_config("gemini/gemini-4-argon")
    assert str(cfg.thinking_level).lower().endswith("low") and cfg.thinking_budget is None
    hi = _at("high", lambda: _gemini_thinking_config("gemini/gemini-4-argon", pass_kind="translate"))
    assert str(hi.thinking_level).lower().endswith("high")


def test_choke_point_clamps_output_and_strips_sampling() -> None:
    """Above 32 768 Argon answers CONTINUATION, which litellm reads as "stop" —
    a cut-off chapter that looks complete. The choke point must never ask."""
    import asyncio
    from unittest.mock import patch

    import app.translator as tr

    seen: dict = {}

    async def fake(_litellm, wire, model, expects_json=False):
        seen.update(wire)
        return object()

    with patch.object(tr, "_complete_maybe_streamed", fake):
        asyncio.run(tr._acompletion_with_backoff(
            "t", model="gemini/gemini-4-argon", messages=[],
            max_tokens=64000, temperature=0.3, top_p=0.9))
    assert seen["max_tokens"] == 32768
    assert "temperature" not in seen and "top_p" not in seen
    assert seen["model"] == "gemini/gemini-4-argon"


@pytest.mark.parametrize("model,expect_temp", [("gemini/gemini-4-argon", None),
                                               ("gemini/gemini-3.8-flash", 0.3)])
def test_gemini_translate_batch_request_shape(model, expect_temp) -> None:
    """The request Libyx actually submits: Argon carries no temperature and the
    32 768 cap (one request above it refuses the whole batch at create); 3.8
    Flash is unchanged."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import app.batch_providers as bp

    created = {}

    def _create(model, src, config=None):
        created["src"] = src
        return SimpleNamespace(name="batches/x")

    client = MagicMock()
    client.batches.create.side_effect = _create
    with patch.object(bp, "_gemini_client", return_value=client):
        bp._submit_gemini(model, [{"chapter_id": "c", "marked_text": "<p>x</p>"}],
                          "Swedish", None, "k", temperature=0.3)
    cfg = created["src"][0].config
    assert cfg.temperature == expect_temp
    assert cfg.max_output_tokens == (32768 if "argon" in model else 64000)


@pytest.mark.parametrize("model,cap", [("gemini-4-carbon", 32768), ("gemini-helium", 64000)])
def test_carbon_and_helium_ride_argons_adapter(model: str, cap: int) -> None:
    """D-732: asked by level, never above the model's ceiling, no sampling."""
    from app.batch_providers import _BATCH_MAX_TOKENS_BY_MODEL, _gemini_thinking_config
    from app.translator import (_extraction_thinking_kwargs, _translate_thinking_kwargs,
                                gemini_ignores_sampling, model_output_ceiling)
    full = f"gemini/{model}"
    low = {"thinkingConfig": {"thinkingLevel": "low"}}
    assert _translate_thinking_kwargs(full) == _extraction_thinking_kwargs(full) == low
    assert _BATCH_MAX_TOKENS_BY_MODEL[model] == cap <= model_output_ceiling(full)
    assert gemini_ignores_sampling(full)
    assert str(_gemini_thinking_config(full).thinking_level).lower().endswith("low")


def test_only_helium_is_capped_in_the_reviewer(monkeypatch) -> None:
    """D-733: Helium defaults to `high` and thinking shares the reviewer's
    8 192-token cap. Read off the real call; every other model stays uncapped."""
    import asyncio

    from app import translator as T
    from app.models import MODELS

    low = {"thinkingConfig": {"thinkingLevel": "low"}}
    # Mistral Large 4 cannot stop reasoning, so it is held to low here too (D-737).
    assert {m.id for m in MODELS if T.critic_thinking_kwargs(m.id)} == {
        "gemini/gemini-helium", "mistral/mistral-large-latest"}

    class Seen(Exception):
        pass

    doc = ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
           + "<p>A sentence of made-up prose for the reviewer to read.</p>" * 200
           + "</body></html>").encode()
    for model, want in (("gemini/gemini-helium", low), ("gemini/gemini-4-carbon", {})):
        sent: dict = {}

        async def fake(**kw):
            sent.update(kw)
            raise Seen

        monkeypatch.setattr(T, "_acompletion_with_backoff", fake)
        try:
            asyncio.run(T.critic_chapter(doc, doc, None, "Swedish", model))
        except Seen:
            pass
        assert sent["_caller"] == "critic_chapter"
        assert {k: v for k, v in sent.items() if k == "thinkingConfig"} == want
