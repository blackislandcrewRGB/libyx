"""DeepSeek provider wiring — the parts that are NOT covered by the generic
registry sweep in tests/test_model_registry_completeness.py.

Everything asserted here was measured against the real API on 2026-08-11; the
numbers in the docstrings are from that run and are reproducible with the probes
described in docs/DEEPSEEK_PROVIDER_INVESTIGATION.md §9.

The theme of the file: DeepSeek breaks three assumptions that hold for every
other built-in provider, and each break is silent.

  1. The reasoning off-lever cannot travel as a normal parameter — litellm drops
     it — so it rides in `extra_body`.
  2. `json_schema` is refused with wording no existing marker matches.
  3. `response.model` echoes the BARE id, so the prefixed id alone prices at $0.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.batch_providers import get_api_key, supports_batch
from app.llm_cache import _cache_min_chars, _is_deepseek_model
from app.models import MODELS, default_glossary_model_for
from app.pricing import PRICING, compute_cost_usd, normalize_model_name
from app.term_pass import TERM_PASS_MAX_TOKENS
from app.translator import (
    _DEEPSEEK_THINKING_OFF,
    _extraction_max_tokens,
    _extraction_thinking_kwargs,
    _apply_json_object_downgrade,
    _downgrade_response_format,
    _provider_from_model,
    _refuses_json_schema,
    _schema_downgrade_eligible,
    _sends_reasoning_lever,
    _translate_thinking_kwargs,
)
from app.usage_aggregator import UsageRecord

_ROOT = Path(__file__).resolve().parents[1]
FLASH = "deepseek/deepseek-v4-flash"
PRO = "deepseek/deepseek-v4-pro"
BOTH = (FLASH, PRO)

# DeepSeek's 400, verbatim off the wire.
DEEPSEEK_JSON_SCHEMA_400 = (
    'litellm.BadRequestError: DeepseekException - {"error":{"message":"This '
    'response_format type is unavailable now","type":"invalid_request_error",'
    '"param":null,"code":"invalid_request_error"}}'
)


# ── 1. The reasoning off-lever ──────────────────────────────────────────────


@pytest.mark.parametrize("model", BOTH)
def test_the_off_lever_rides_in_extra_body_and_says_disabled(model: str) -> None:
    """MEASURED: the plain `thinking={"type":"disabled"}` kwarg does nothing.

    litellm 1.91.3's DeepSeekChatConfig.map_openai_params pops `thinking` and
    re-adds it ONLY when the value is {"type":"enabled"} — so the kwarg form is
    dropped before the request is built and DeepSeek applies its default, which
    is thinking ON at effort "high". On the real API that arm burned 668
    reasoning tokens (Flash) / 842 (Pro); the extra_body arm burned 0.

    Asserting the VALUE, not just the key: a lever that arrives saying
    "enabled" is worse than no lever, and `"thinking" in kw` would pass for it.
    """
    kw = _translate_thinking_kwargs(model)
    assert kw.get("extra_body", {}).get("thinking") == {"type": "disabled"}, (
        f"{model} must carry the off-lever inside extra_body — litellm drops "
        f"the plain `thinking` kwarg for DeepSeek. Got: {kw!r}"
    )
    # And it must NOT also be sent the way that does not work, which would look
    # like belt-and-braces and is really just a confusing no-op.
    assert "thinking" not in kw
    assert "reasoning_effort" not in kw, (
        "reasoning_effort must never be sent to DeepSeek: litellm converts it "
        "into thinking={'type':'enabled'} and DROPS the effort value, so asking "
        "for 'low' turns thinking ON at DeepSeek's default of high. Measured: "
        "1576 reasoning tokens vs 860 for sending nothing at all."
    )


@pytest.mark.parametrize("model", BOTH)
def test_the_glossary_path_gets_the_same_off_lever(model: str) -> None:
    """Extraction prompts are short, so a constant-size chain of thought
    dominates them — the same argument the Gemini `none` measurement made.
    DeepSeek's reasoning IS constant-size per request (325-1576 tokens across
    seven measurements, uncorrelated with payload size)."""
    kw = _extraction_thinking_kwargs(model)
    assert kw.get("extra_body", {}).get("thinking") == {"type": "disabled"}


def test_the_off_lever_merges_into_an_existing_extra_body() -> None:
    """A future caller with its own extra_body must not have it overwritten.

    Assignment instead of merge is the D-240 shape: silent, and only visible
    once someone else needs the field.
    """
    kw = {"extra_body": {"something_else": 1}}
    kw.setdefault("extra_body", {}).update(_DEEPSEEK_THINKING_OFF)
    assert kw["extra_body"]["something_else"] == 1
    assert kw["extra_body"]["thinking"] == {"type": "disabled"}
    # And the real function must use that idiom, not `kw["extra_body"] = ...`.
    src = (_ROOT / "app" / "translator.py").read_text(encoding="utf-8")
    body = src.split("def _translate_thinking_kwargs", 1)[1].split("\ndef ", 1)[0]
    assert 'setdefault("extra_body"' in body, (
        "_translate_thinking_kwargs must merge into extra_body, not assign it"
    )


def test_other_providers_off_levers_are_untouched() -> None:
    """The DeepSeek arm must not change what the other three send."""
    assert _translate_thinking_kwargs("claude-sonnet-5") == {
        "thinking": {"type": "disabled"}}
    assert _translate_thinking_kwargs("gemini/gemini-3.6-flash") == {
        "reasoning_effort": "low"}
    assert _translate_thinking_kwargs("gpt-5.4") == {}
    assert _translate_thinking_kwargs("mistral/mistral-large-latest") == {}


@pytest.mark.parametrize("model", BOTH)
def test_deepseek_needs_no_litellm_reasoning_registration(model: str) -> None:
    """extra_body bypasses litellm's supports_reasoning() gate entirely.

    _sends_reasoning_lever answering True would make register_missing_model_costs
    write a supports_reasoning entry that nothing reads. It must answer False —
    and this is a property of the transport, not an oversight.
    """
    assert _sends_reasoning_lever(model) is False


def test_the_litellm_gap_this_workaround_exists_for_is_still_open() -> None:
    """Pin the upstream bug, so the day it is fixed shows up as a red test
    rather than as two levers doing the same job.

    If this starts failing, litellm has learned to forward
    thinking={"type":"disabled"} — at which point the extra_body workaround can
    be reconsidered (and MUST be, because sending both is undefined).
    """
    litellm = pytest.importorskip("litellm")
    from litellm.utils import get_optional_params

    out = get_optional_params(
        model="deepseek-v4-flash",
        custom_llm_provider="deepseek",
        thinking={"type": "disabled"},
    )
    assert "thinking" not in out, (
        "litellm now forwards thinking={'type':'disabled'} for DeepSeek. The "
        "extra_body workaround in _translate_thinking_kwargs was written "
        "because it did not — revisit it before removing this test."
    )
    # And the second half of the same gap: reasoning_effort='low' turns thinking
    # ON rather than lowering it, which is why we never send it.
    out_low = get_optional_params(
        model="deepseek-v4-flash",
        custom_llm_provider="deepseek",
        reasoning_effort="low",
    )
    assert out_low.get("thinking") == {"type": "enabled"}
    assert "reasoning_effort" not in out_low


@pytest.mark.parametrize("model", BOTH)
def test_extra_body_survives_all_the_way_into_the_request_body(model: str) -> None:
    """Not just through the param mapper — into what is actually sent."""
    pytest.importorskip("litellm")
    from litellm.llms.deepseek.chat.transformation import DeepSeekChatConfig
    from litellm.utils import get_optional_params

    bare = model.split("/", 1)[1]
    opts = get_optional_params(
        model=bare, custom_llm_provider="deepseek", max_tokens=16000,
        **_translate_thinking_kwargs(model),
    )
    body = DeepSeekChatConfig().transform_request(
        model=bare, messages=[{"role": "user", "content": "hi"}],
        optional_params=opts, litellm_params={}, headers={},
    )
    assert body["extra_body"]["thinking"] == {"type": "disabled"}


# ── 2. json_schema is refused, and the refusal must be recognised ───────────


def test_deepseeks_refusal_wording_is_recognised() -> None:
    """DeepSeek says "unavailable", every pre-existing marker says
    "unsupported"/"does not support". The refusal was real and the recovery was
    unreachable — this is the half of the fix that lives in the marker list."""
    assert _refuses_json_schema(DEEPSEEK_JSON_SCHEMA_400) is True


@pytest.mark.parametrize("model", BOTH)
def test_deepseek_is_eligible_for_the_json_object_downgrade(model: str) -> None:
    """The other half. Recognising the wording is useless while the rewrite is
    gated to custom endpoints — BOTH had to change, and a test covering only
    one of them goes green while the glossary still dies."""
    assert _schema_downgrade_eligible(model) is True


def test_the_downgrade_is_not_open_to_everyone() -> None:
    """The gate is per-provider on purpose: the rewrite moves the schema into
    the last user message, which on a provider whose json_schema works would be
    a silent prompt change."""
    for model in ("claude-sonnet-4-6", "gpt-5.4", "gemini/gemini-3.6-flash",
                  "mistral/mistral-large-latest"):
        assert _schema_downgrade_eligible(model) is False


def test_a_deepseek_json_schema_400_actually_triggers_a_retry() -> None:
    """End to end over both halves: the exception a real call raised, against
    the kwargs a real glossary call sends."""
    schema = {
        "type": "object",
        "properties": {"names": {"type": "array", "items": {"type": "string"}}},
        "required": ["names"],
    }
    kwargs = {
        "model": FLASH,
        "messages": [{"role": "user", "content": "Extract the names."}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "g", "schema": schema}},
    }

    class _BadRequest(Exception):
        status_code = 400

    assert _downgrade_response_format(
        _BadRequest(DEEPSEEK_JSON_SCHEMA_400), kwargs) is True
    # The rewrite: json_object, and the schema restated in the prompt. Measured
    # on the real API — json_object WITHOUT the schema in the prompt produced a
    # model-invented shape 3/3 times, WITH it conformed 3/3.
    assert kwargs["response_format"] == {"type": "json_object"}
    assert "names" in kwargs["messages"][-1]["content"]
    assert json.dumps(schema, ensure_ascii=False) in kwargs["messages"][-1]["content"]


def test_the_downgrade_never_touches_the_system_message() -> None:
    """The system message is what carries cache_control on the providers that
    have it, and it is what DeepSeek's automatic prefix cache keys on. Writing
    there would move a cached prefix on every call."""
    kwargs = {
        "model": FLASH,
        "messages": [
            {"role": "system", "content": "SYSTEM PROMPT"},
            {"role": "user", "content": "do it"},
        ],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "g", "schema": {"a": 1}}},
    }
    assert _apply_json_object_downgrade(kwargs) is True
    assert kwargs["messages"][0]["content"] == "SYSTEM PROMPT"


# ── 3. Cost accounting: the bare-id echo and the cache shape ────────────────


@pytest.mark.parametrize("model", BOTH)
def test_the_bare_id_deepseek_echoes_back_is_priced(model: str) -> None:
    """MEASURED: response.model is "deepseek-v4-flash", not the prefixed id.

    With only the prefixed key in _ALIAS_MAP, a real call logged "has no pricing
    entry" and the whole run accounted at $0.00.
    """
    bare = model.split("/", 1)[1]
    assert normalize_model_name(bare) == model
    assert normalize_model_name(model) == model
    assert model in PRICING


def test_the_unversioned_flash_id_is_priced() -> None:
    """MEASURED 2026-09-10: the bare echo changed under us.

    DeepSeek renamed the model to an unversioned `deepseek-flash` and stopped
    listing `deepseek-v4-flash`. The old id still routes, so the only visible
    symptom was that every Flash call echoed a name no alias covered, resolved
    to "unknown", and priced at $0.00 — the same trap as the sibling test above,
    sprung by a rename rather than by a missing alias.

    Both spellings resolve to the one Flash row; see the comment in pricing.py
    for why this is an alias and not a second row.
    """
    flash = "deepseek/deepseek-v4-flash"
    for echoed in ("deepseek-flash", "deepseek/deepseek-flash"):
        assert normalize_model_name(echoed) == flash
    assert PRICING[flash].input_per_mtok > 0


def test_the_disk_cache_is_promoted_and_subtracted() -> None:
    """DeepSeek reports prompt_cache_hit_tokens; litellm lifts it into
    prompt_tokens_details.cached_tokens and leaves cache_read_input_tokens
    ABSENT — the OpenAI/Mistral shape. Real numbers from a measured response.

    Without _is_deepseek_model in _inclusive_provider the whole cached prefix
    pays full input rate: that call priced 20.6x too high.
    """
    @dataclass
    class _Details:
        cached_tokens: int = 1664

    @dataclass
    class _Usage:
        prompt_tokens: int = 1702        # INCLUSIVE of the 1664 cached
        completion_tokens: int = 6
        prompt_tokens_details: object = None

    @dataclass
    class _Resp:
        model: str = "deepseek-v4-flash"   # the bare form, as DeepSeek sends it
        usage: object = None

    rec = UsageRecord.from_response(_Resp(usage=_Usage(prompt_tokens_details=_Details())))
    assert rec is not None
    assert rec.cache_read_input_tokens == 1664, "cached count was not promoted"
    assert rec.prompt_tokens == 1702 - 1664, "cached count was not subtracted"

    bucket = {
        "calls": 1,
        "prompt_tokens": rec.prompt_tokens,
        "completion_tokens": rec.completion_tokens,
        "cache_read_input_tokens": rec.cache_read_input_tokens,
    }
    correct = compute_cost_usd({"deepseek-v4-flash": bucket})
    naive = compute_cost_usd({"deepseek-v4-flash": {
        "calls": 1, "prompt_tokens": 1702, "completion_tokens": 6,
        "cache_read_input_tokens": 0,
    }})
    # Pin the SIZE of the error, not just its direction: a "simplification" that
    # is only roughly right must not slip through.
    assert naive / correct > 15, (
        f"the cache normalisation should be worth >15x here, got {naive / correct:.1f}x"
    )


@pytest.mark.parametrize("model", BOTH)
def test_no_cache_padding_for_deepseek(model: str) -> None:
    """DeepSeek's on-disk prefix cache has no size threshold to clear — measured
    engaging at 97.8% on a ~1700-token prefix with no padding. Padding would be
    tokens bought for nothing, billed as ordinary input."""
    assert _cache_min_chars(model) is None


@pytest.mark.parametrize("model", BOTH + ("deepseek-v4-flash", "deepseek-v4-pro"))
def test_deepseek_ids_classify_as_deepseek(model: str) -> None:
    """Both the prefixed and the echoed bare form, everywhere it matters."""
    assert _is_deepseek_model(model) is True
    assert _provider_from_model(model) == "deepseek"


def test_non_deepseek_ids_are_not_captured() -> None:
    for model in ("claude-sonnet-4-6", "gpt-5.4", "gemini/gemini-3.6-flash",
                  "mistral/mistral-large-latest", "custom/deepseek-v4-flash"):
        assert _is_deepseek_model(model) is False or model.startswith("custom/")
        assert _provider_from_model(model) != "deepseek"


# ── 4. Batch is closed, in both languages ───────────────────────────────────


def test_deepseek_cannot_batch() -> None:
    """DeepSeek's first-party API has no batch endpoint. This is the
    authoritative gate; the frontend one below only saves a failed job."""
    assert supports_batch("deepseek") is False
    for other in ("mistral", "anthropic", "openai", "google"):
        assert supports_batch(other) is True


def test_the_frontend_greys_out_batch_for_deepseek() -> None:
    """providerOfModel falls back to "openai" for anything it does not know, so
    without an explicit branch a DeepSeek model reads as OpenAI and the Batch
    radio stays ENABLED — the user gets a failed job instead of a grey button.
    """
    src = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    fn = src.split("function providerOfModel", 1)[1].split("\n}", 1)[0]
    assert 'deepseek/"' in fn or "deepseek/'" in fn, (
        "providerOfModel has no deepseek branch — DeepSeek models would answer "
        '"openai" via its fallback'
    )
    gate = src.split("function batchBlockReasonFor", 1)[1].split("\n}", 1)[0]
    assert "batch.notSupportedDeepSeek" in gate

    en = json.loads(
        (_ROOT / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))
    assert "batch.notSupportedDeepSeek" in en, "the block reason has no en.json string"


def test_deepseek_key_is_read_from_its_own_env_var() -> None:
    import os
    old = os.environ.get("DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = "sk-test"
    try:
        assert get_api_key("deepseek") == "sk-test"
    finally:
        if old is None:
            os.environ.pop("DEEPSEEK_API_KEY", None)
        else:
            os.environ["DEEPSEEK_API_KEY"] = old


# ── 5. Registry coherence specific to this provider ─────────────────────────


def test_the_registry_carries_exactly_the_two_models_deepseek_sells() -> None:
    """DeepSeek's own /models endpoint returns exactly these two ids. A third
    entry here would be a model that does not exist."""
    ids = {m.id for m in MODELS if m.provider == "deepseek"}
    assert ids == {FLASH, PRO}


def test_the_glossary_inherits_the_cheap_deepseek_model() -> None:
    assert default_glossary_model_for(PRO) == FLASH
    assert default_glossary_model_for(FLASH) == FLASH


def test_glossary_fallback_agrees_with_the_frontend() -> None:
    """Mirrors tests/test_glossary_default_parity.py's concern for the new row:
    this map decides which model the run BILLS, the TS one decides which model
    the ESTIMATE prices."""
    src = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    block = src.split("const GLOSSARY_FALLBACK_MODEL", 1)[1].split("};", 1)[0]
    m = re.search(r'deepseek:\s*"([^"]+)"', block)
    assert m, "GLOSSARY_FALLBACK_MODEL has no deepseek row"
    assert m.group(1) == default_glossary_model_for(PRO)


def _model_cards(html: str) -> list[str]:
    """Every `<label class="model-card"> … </label>` block, whole.

    Written as its own function after the first version of the test below
    SURVIVED its mutation: splitting the file on `value="<id>"` finds the
    <option> in a dropdown long before it finds the card, so the region examined
    was hundreds of lines wide and contained OTHER cards' badges. The assertion
    passed while the badge it claimed to check was gone.
    """
    return re.findall(
        r'<label class="model-card">.*?</label>', html, re.DOTALL)


@pytest.mark.parametrize("radio", ("model-radio", "polish-model-radio"))
@pytest.mark.parametrize("model", BOTH)
def test_the_beta_marker_is_shown_where_the_models_are_chosen(
    model: str, radio: str,
) -> None:
    """The models are unmeasured for literary translation (§9.4). The label is
    the honest form of that, and it has to be on the cards themselves — a user
    picking from the tier view never sees the provider tab."""
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    cards = [c for c in _model_cards(html)
             if f'name="{radio}" value="{model}"' in c]
    assert len(cards) == 1, (
        f"expected exactly one {radio} card for {model}, found {len(cards)}"
    )
    assert "beta-badge" in cards[0], f"{model}'s {radio} card carries no Beta marker"


def test_no_other_model_card_claims_to_be_beta() -> None:
    """The marker means something only while it is scarce."""
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    badged = [c for c in _model_cards(html) if "beta-badge" in c]
    assert len(badged) == 4, (
        f"{len(badged)} cards carry a Beta badge; expected 4 (two DeepSeek "
        f"models x translate + polish). Either a provider left beta without "
        f"the label being removed, or a new one arrived without this count "
        f"being updated."
    )
    for card in badged:
        assert "deepseek/" in card


def test_the_beta_marker_has_a_string_and_a_tooltip() -> None:
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    en = json.loads(
        (_ROOT / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))
    assert "model.beta.title" in en
    # Every badge must carry the explanatory title, not just the word "Beta".
    for badge in re.findall(r'<span class="beta-badge"[^>]*>', html):
        assert "model.beta.title" in badge, (
            f"a Beta badge has no tooltip explaining what beta means: {badge}"
        )


# ── 6. The user-selectable reasoning level (Advanced → DeepSeek reasoning) ──
#
# DeepSeek is the only provider whose thinking defaults ON, so Libyx sends an
# explicit instruction on every call and this setting is what it says. The
# tests below are mostly about the DEFAULT and the failure directions: the wrong
# answer here spends the user's money, so every unknown input must resolve to
# off rather than to reasoning switched on.

from app.translator import (  # noqa: E402
    _DEEPSEEK_EFFORTS,
    _deepseek_thinking_body,
    deepseek_effort,
    set_deepseek_effort,
)


@pytest.fixture(autouse=True)
def _reset_effort():
    """Every test in this file starts pinned to `off` unless it says otherwise.

    Pinned to a LITERAL, not to `_DEEPSEEK_DEFAULT_EFFORT`: a ContextVar set by
    one test would otherwise leak into the next, and a fixture that tracked the
    default would make any assertion about the default circular. Which is why
    `test_the_default_is_high` below reads the constant and the resolver rather
    than the ambient value this fixture installs."""
    token = set_deepseek_effort("off")
    yield
    try:
        from app.translator import _deepseek_effort as _cv
        _cv.reset(token)
    except ValueError:      # token from a different context — already clean
        pass


def test_the_default_is_high() -> None:
    """A judgement, and labelled as one — the maintainer reads the finished
    books as better at High. It was `off` until session 267, defended there as
    "a finding", but what had been measured was thinking on an EXTRACTION prompt
    (D-166 on Gemini, and the table in `_extraction_thinking_kwargs`); no
    side-by-side of the levels over a translated book exists in either
    direction.

    Read from the constant and the resolver, never from the ambient ContextVar —
    `_reset_effort` pins that to `off`, so an assertion on it would pass for the
    wrong reason.
    """
    from app.translator import _DEEPSEEK_DEFAULT_EFFORT
    assert _DEEPSEEK_DEFAULT_EFFORT == "high"
    set_deepseek_effort(None)
    assert deepseek_effort() == "high"


def test_the_two_defaults_agree() -> None:
    """The level is declared twice and the copies must not drift.

    `DEFAULT_DEEPSEEK_THINKING` (main.ts) decides what a fresh install runs;
    `_DEEPSEEK_DEFAULT_EFFORT` (translator.py) decides what a payload missing the
    field means. They answer different questions, which is why both exist — and
    exactly why a disagreement would be invisible: the UI would show one level
    while a dropped field ran another, and the job record would agree with
    neither surface the user looked at."""
    from app.translator import _DEEPSEEK_DEFAULT_EFFORT
    main_ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    m = re.search(
        r'DEFAULT_DEEPSEEK_THINKING:\s*DeepSeekThinking\s*=\s*"([a-z]+)"', main_ts)
    assert m, "DEFAULT_DEEPSEEK_THINKING is no longer declared as a literal"
    assert m.group(1) == _DEEPSEEK_DEFAULT_EFFORT, (
        f"frontend default {m.group(1)!r} != backend default "
        f"{_DEEPSEEK_DEFAULT_EFFORT!r}"
    )


def test_the_default_ships_with_the_ceilings_that_make_it_safe() -> None:
    """The pairing that keeps `high` survivable, in one assertion so it cannot be
    half-reverted. Reasoning ON against the OLD 16 000 cap is exactly the
    2026-08-11 configuration where two glossary stages returned no JSON at all
    (see the table in `_extraction_thinking_kwargs`); D-387 raised the translate
    ceiling and D-392 the extraction one. If a future change lowers either, the
    default has to move back with it."""
    from app.translator import (
        _DEEPSEEK_DEFAULT_EFFORT,
        _extraction_max_tokens,
        _max_output_tokens_for,
    )
    if _DEEPSEEK_DEFAULT_EFFORT == "off":
        pytest.skip("default is off — the ceilings are not load-bearing for it")
    set_deepseek_effort(_DEEPSEEK_DEFAULT_EFFORT)
    assert _max_output_tokens_for(FLASH) >= 64_000
    # `default` is the pass's own constant, which is what a NON-raised model
    # keeps. Passing the old 16 000 is the point: the raise has to override it.
    assert _extraction_max_tokens(FLASH, 16_000) >= 64_000


@pytest.mark.parametrize("level", ["off", "low", "high", "max"])
def test_every_offered_level_reaches_extra_body(level: str) -> None:
    set_deepseek_effort(level)
    body = _translate_thinking_kwargs(FLASH)["extra_body"]
    if level == "off":
        assert body == {"thinking": {"type": "disabled"}}
        assert "reasoning_effort" not in body
    else:
        assert body["thinking"] == {"type": "enabled"}
        assert body["reasoning_effort"] == level


@pytest.mark.parametrize("bad", [None, "", "  ", "medium", "none", "true", "1", "OFF!"])
def test_an_unrecognised_level_falls_back_to_the_default(bad) -> None:
    """The fallback follows the default rather than opposing it.

    It used to resolve to `off` on the rule that a typo must never turn
    reasoning ON. With `high` shipped as the default that rule inverted: a
    dropped field silently downgrading a run to a level the user never picked is
    now the surprising outcome. The UI sends this field on every payload, so this
    path is reachable only via a hand-edited or malformed value.

    Note `"none"` and `"OFF!"` are in the list deliberately — near-misses for
    "off" must NOT be read as off, or a typo would quietly disable reasoning."""
    set_deepseek_effort(bad)
    assert deepseek_effort() == "high"
    assert _deepseek_thinking_body() == {
        "thinking": {"type": "enabled"}, "reasoning_effort": "high",
    }


def test_case_and_padding_are_normalised() -> None:
    set_deepseek_effort("  HIGH ")
    assert deepseek_effort() == "high"


@pytest.mark.parametrize("level", ["off", "low", "high", "max"])
def test_the_litellm_gate_stays_shut_at_every_level(level: str) -> None:
    """`_sends_reasoning_lever` must answer False whatever the level: the whole
    payload rides in extra_body, which litellm forwards without consulting
    supports_reasoning(). Answering True would make register_missing_model_costs
    write an entry nothing reads."""
    set_deepseek_effort(level)
    assert _sends_reasoning_lever(FLASH) is False
    assert _sends_reasoning_lever(PRO) is False


@pytest.mark.parametrize("level", ["off", "low", "high", "max"])
def test_other_providers_are_untouched_at_every_level(level: str) -> None:
    """The setting is DeepSeek's. A level must not leak into anyone else's
    kwargs — least of all as an `extra_body` a provider would reject."""
    set_deepseek_effort(level)
    assert _translate_thinking_kwargs("claude-sonnet-5") == {
        "thinking": {"type": "disabled"}}
    assert _translate_thinking_kwargs("gemini/gemini-3.6-flash") == {
        "reasoning_effort": "low"}
    assert _translate_thinking_kwargs("gpt-5.4") == {}
    assert _translate_thinking_kwargs("mistral/mistral-large-latest") == {}


@pytest.mark.parametrize("level", ["off", "low", "high", "max"])
def test_the_glossary_path_follows_the_translate_level_with_room(level: str) -> None:
    """Extraction follows the user's level — and only because it now has the
    ceiling that makes doing so survivable.

    This assertion has been reversed twice, so the history is the test. It first
    said the level was followed; on 2026-08-11 a real run at `high` showed two of
    the chain's stages returning nothing at all, and it was flipped to "never
    follows":

        classify_candidates   8 000 /  8 000 tokens → no JSON
        run_term_pass        15 688 / 16 000 tokens → cut off
        run_term_pass retry  16 000 / 16 000 tokens → cut off
        pass1a-ish           24 070 / 26 400 tokens → survived

    Read as a set, those rows are a CEILING failure: each stage died at exactly
    its cap, and the only stage with room lived. Session 265 gave direct DeepSeek
    a 64 000-token extraction ceiling — the same conclusion D-387 reached for the
    same model on the translate side — and restored the level.

    So the pair is what is pinned here, not the level alone: at any level above
    `off` the payload must carry thinking AND the call must have the room. A
    change that restores one without the other rebuilds the 2026-08-11
    configuration, and this fails.
    """
    set_deepseek_effort(level)
    for model in (FLASH, PRO):
        body = _extraction_thinking_kwargs(model)["extra_body"]
        if level == "off":
            assert body == {"thinking": {"type": "disabled"}}
            assert "reasoning_effort" not in body
            continue
        assert body == {"thinking": {"type": "enabled"}, "reasoning_effort": level}
        assert _extraction_max_tokens(model, TERM_PASS_MAX_TOKENS) >= 64000, (
            f"extraction at level {level!r} sends thinking without the raised "
            f"ceiling — that is the 2026-08-11 configuration"
        )


def test_the_offered_levels_match_what_the_ui_offers() -> None:
    """Python's tuple and the <select> are two hand-maintained lists. A level in
    one and not the other is either a dead option or a value the backend
    silently downgrades to off."""
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    block = html.split('id="deepseek-thinking-select"', 1)[1].split("</select>", 1)[0]
    ui = re.findall(r'<option value="([^"]+)"', block)
    assert ui == list(_DEEPSEEK_EFFORTS), (
        f"UI offers {ui}, Python accepts {list(_DEEPSEEK_EFFORTS)}"
    )
    ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    levels = re.search(r"const DEEPSEEK_THINKING_LEVELS = \[([^\]]+)\]", ts)
    assert levels, "DEEPSEEK_THINKING_LEVELS not found in src/main.ts"
    assert re.findall(r'"([^"]+)"', levels.group(1)) == list(_DEEPSEEK_EFFORTS)


def test_every_job_kind_binds_the_level() -> None:
    """The binding must sit inside _run(), once per job kind.

    Inside, not in the handler body: asyncio.create_task copies the context at
    creation, so binding outside would mutate the dispatch loop's own context
    and leak the level into the NEXT command. And on every kind, because the
    glossary can run on DeepSeek while the translation runs on Claude.
    """
    src = (_ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")
    runs = src.count("    async def _run() -> None:\n")
    binds = src.count("        _bind_deepseek_effort(payload)\n")
    assert binds == runs, (
        f"{runs} job tasks but {binds} bind the reasoning level — a job kind "
        f"that does not bind it inherits whatever the previous command left."
    )
    # …and each bind is the FIRST statement of its _run().
    assert src.count(
        "    async def _run() -> None:\n        _bind_deepseek_effort(payload)\n"
    ) == runs


def test_the_rust_command_carries_the_field() -> None:
    """Seven start-command variants can reach a DeepSeek call. A variant without
    the field drops the user's choice silently between the UI and the sidecar."""
    rs = (_ROOT / "src-tauri" / "src" / "sidecar.rs").read_text(encoding="utf-8")
    assert rs.count("deepseek_thinking: Option<String>,") == 7


def _without_preset_snapshot(src: str) -> str:
    """main.ts with the run-preset snapshot cut out.

    A saved preset RECORDS this setting; it does not send it. Counting the
    snapshot as a dispatch site would let this guard stay green while a real
    job-start payload lost the field.
    """
    out = src
    for sig in ("interface PresetSettings {", "function capturePreset("):
        if sig not in out:
            continue
        i = out.index(sig)
        depth, started = 0, False
        for k in range(i, len(out)):
            if out[k] == "{":
                depth += 1
                started = True
            elif out[k] == "}":
                depth -= 1
                if started and depth == 0:
                    out = out[:i] + out[k + 1:]
                    break
    return out


def test_the_frontend_sends_it_on_every_job_start() -> None:
    """Eight invoke() payloads start a job that can reach DeepSeek."""
    ts = _without_preset_snapshot(
        (_ROOT / "src" / "main.ts").read_text(encoding="utf-8"))
    assert ts.count("deepseekThinking,") == 8


def test_the_setting_is_not_persisted_until_save() -> None:
    """The Advanced modal commits on Save and discards on Cancel. A control that
    wrote straight to localStorage on `change` would be the one setting that
    ignores both buttons — and it is the one that costs money."""
    ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    handler = ts.split('deepseekThinkingSelect?.addEventListener("change"', 1)[1]
    handler = handler.split("});", 1)[0]
    assert "saveDeepseekThinking" not in handler, (
        "the change handler persists directly — Cancel would not cancel"
    )
    assert "deepseekThinkingPending" in handler
    # Save must be the thing that commits it.
    save = ts.split("advancedSaveBtn.addEventListener", 1)[1].split("});", 1)[0]
    assert "saveDeepseekThinking" in save


def test_reset_to_defaults_reaches_the_reasoning_level() -> None:
    """It is the one setting in this modal that can quietly cost money if it is
    left raised, so "Reset to defaults" must actually reset it.

    Both halves are asserted, and that is not belt-and-braces: an earlier
    version of this test only looked for `DEFAULT_DEEPSEEK_THINKING` anywhere in
    the handler, and SURVIVED a mutation that reset the <select> but not the
    pending value — the dropdown would snap back to Off while Save committed the
    old raised level. The visible control and the value Save reads are two
    different things and both have to be reset.
    """
    ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    reset = ts.split("advancedResetBtn.addEventListener", 1)[1].split("});", 1)[0]
    assert "deepseekThinkingPending = DEFAULT_DEEPSEEK_THINKING" in reset, (
        "Reset does not clear the pending value — Save would commit the old level"
    )
    assert "deepseekThinkingSelect.value = DEFAULT_DEEPSEEK_THINKING" in reset, (
        "Reset does not update the dropdown — it would still show the old level"
    )


def test_the_cost_note_and_the_pointer_both_exist() -> None:
    """A pointer from the DeepSeek picker to wherever the reasoning setting
    actually lives, and a note on the setting saying what reasoning costs.

    Was `test_the_risk_warning_...` and asserted the literal words "own risk".
    That framing was correct while `off` was the default and everything else was
    untested; with `high` shipped as the default (session 267) warning the user
    off the default would be incoherent. What still has to be said is the
    trade — reasoning is billed as output nobody reads — so that is what is
    pinned, along with the escape hatch being named.

    The two DeepSeek panels point at two different places since the reasoning
    control moved out of Advanced options for translate (an inline box under
    the model picker) but not for polish (no inline box of its own — see
    applyDeepseekInlineOptions in main.ts)."""
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    en = json.loads(
        (_ROOT / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))

    assert html.count('data-i18n="translate.model.deepseekReasoningHintInline"') == 1, (
        "the translate DeepSeek panel must point at the inline options box"
    )
    inline_hint = en["translate.model.deepseekReasoningHintInline"].lower()
    assert "high" in inline_hint, "the inline hint no longer names the default level"
    assert "advanced" not in inline_hint, (
        "translate reaches this setting inline now, not through Advanced options"
    )

    assert html.count('data-i18n="translate.model.deepseekReasoningHint"') == 1, (
        "the polish DeepSeek panel must still point at Advanced options — it "
        "has no inline box of its own"
    )
    hint = en["translate.model.deepseekReasoningHint"].lower()
    assert "high" in hint, "the hint no longer names the default level"
    assert "advanced" in hint, "the hint no longer points at Advanced options"
    risk = en["adv.deepseekThinking.risk"].lower()
    assert "costs more" in risk and "longer" in risk, (
        "the note stopped saying what reasoning costs"
    )
    assert "off" in risk, "the note stopped naming the cheaper way out"
    for key in ("adv.deepseekThinking.tempNote",
                "prose.pop.adv.deepseekThinking.heading"):
        assert key in en


def test_the_inline_deepseek_box_is_wired_end_to_end() -> None:
    """The DeepSeek reasoning / chapters-at-once box that appears under the
    Translation model picker (not the Advanced Options modal) has to exist in
    markup, be reachable from JS, and actually update the committed state —
    each link fails silently on its own: a missing element id makes the box a
    permanent no-op, and a change handler that writes to nothing just drops
    the click on the floor.
    """
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")

    for el in (
        "deepseek-inline-options",
        "deepseek-thinking-inline-select", "deepseek-thinking-inline-temp-note",
        "deepseek-thinking-inline-info-btn", "deepseek-thinking-inline-info-popover",
        "deepseek-thinking-inline-info-close",
        "chapter-concurrency-inline-section", "chapter-concurrency-inline-select",
        "chapter-concurrency-inline-note", "chapter-concurrency-inline-info-btn",
        "chapter-concurrency-inline-info-popover", "chapter-concurrency-inline-info-close",
    ):
        assert f'id="{el}"' in html, el

    # The box sits between the Translation model section and Glossary, not
    # inside the Advanced Options modal — position, not just presence.
    model_end = html.index('<!-- /form-section: Translation model -->')
    glossary_start = html.index('GLOSSARY, NAMES & STYLE')
    box_start = html.index('id="deepseek-inline-options"')
    assert model_end < box_start < glossary_start, (
        "the inline box must sit between the model picker and the glossary "
        "section, not somewhere else on the page"
    )

    # Frontend: the apply function exists, writes straight to the committed
    # variables (no Pending indirection — this box has no Save/Cancel), and
    # is actually called on every translate model change.
    assert "function applyInlineProviderOptions(): void {" in ts
    assert "deepseekThinking = loadDeepseekThinkingFrom(deepseekThinkingInlineSelect.value);" in ts
    assert "saveDeepseekThinking(deepseekThinking);" in ts
    assert "chapterConcurrency = chapterConcurrencyFrom(chapterConcurrencyInlineSelect.value);" in ts
    assert "saveChapterConcurrency(chapterConcurrency);" in ts
    handler = ts.split("function handleModelChange(): void {", 1)[1].split("\n}", 1)[0]
    assert "applyInlineProviderOptions();" in handler, (
        "the box never refreshes when the translate model changes"
    )

    # Each section is gated SEPARATELY, and the box appears when ANY of them
    # applies. Asserted as a property rather than as one literal expression:
    # the first version of this test pinned the exact two-term string and broke
    # the moment a third section (OpenAI reasoning) joined, which is the test
    # being brittle about a fact it does not care about.
    apply_body = ts.split("function applyInlineProviderOptions(): void {", 1)[1]
    apply_body = apply_body.split("\n}\n", 1)[0]

    gated = {
        "deepseekThinkingInlineSection.hidden = !isDeepseek;":
            "DeepSeek reasoning must be gated on DeepSeek, not on the whole box",
        "openaiReasoningInlineSection.hidden = !isOpenaiReasoner;":
            "OpenAI reasoning must be gated on GPT-5.6, not on the whole box",
        "chapterConcurrencyInlineSection.hidden = cap <= 1;":
            "chapters-at-once must be gated on the provider cap",
        "anthropicThinkingInlineSection.hidden = !isAnthropicThinker;":
            "Claude thinking must be gated on Sonnet 5 / Opus 5, not on the "
            "whole box — the other three Anthropic models either reject the "
            "parameter or ignore it",
    }
    for line, why in gated.items():
        assert line in apply_body, why

    box = re.search(r"deepseekInlineBox\.hidden = ([^;]+);", apply_body)
    assert box, "the box's own visibility is never decided"
    expr = box.group(1)
    # Every section's gate has to appear in it, negated — miss one and that
    # section's only provider never sees the box at all.
    for term in ("!isDeepseek", "!isOpenaiReasoner", "cap <= 1"):
        assert term in expr, (
            f"{term!r} is missing from the box gate ({expr!r}) — the provider "
            f"that has only that section would never see the box"
        )
    assert "&&" in expr and "||" not in expr, (
        "the box hides only when EVERY section is inactive"
    )

    # The modal's own copies of these two sections must be suppressed when
    # opened from Translate (origin) — otherwise the same two controls exist
    # twice on screen at once — but left alone for Polish, which has no
    # inline box of its own to fall back on.
    modal_body = ts.split('function openAdvancedModal(origin: "translate" | "polish"): void {', 1)[1]
    modal_body = modal_body.split("\n  }\n", 1)[0]
    assert 'if (origin === "translate") {' in modal_body
    assert "deepseekThinkingSection.hidden = true;" in modal_body
    assert "chapterConcurrencySection.hidden = true;" in modal_body


def test_the_help_text_does_not_still_claim_the_glossary_ignores_the_level() -> None:
    """A string can rot without a test noticing, and this one did.

    `prose.pop.adv.deepseekThinking.p3` said the glossary steps "always run with
    reasoning off, whatever you choose here". True when written; false since
    D-392 (session 265) reconnected extraction to the level. It sat wrong for two
    sessions because nothing read it, and it turned actively misleading the
    moment the default became `high` — a user reading it would not expect the
    glossary to be reasoning at all."""
    en = json.loads(
        (_ROOT / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))
    p3 = en["prose.pop.adv.deepseekThinking.p3"].lower()
    assert "always run with reasoning off" not in p3
    # And the code it describes: extraction reads the job's level.
    set_deepseek_effort("high")
    body = _extraction_thinking_kwargs(FLASH)["extra_body"]
    assert body == {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}


def test_the_control_appears_for_every_pass_it_governs() -> None:
    """The section is shown for the passes the setting actually reaches, and
    only those: translate and polish.

    The two glossary accessors were listed here until the level was found to be
    reaching extraction and destroying it — and the test named here then,
    `test_the_glossary_path_never_follows_the_translate_level`, no longer exists:
    D-392 (session 265) reconnected extraction to the level once the crash was
    re-read as a ceiling failure rather than a verdict on thinking. So extraction
    DOES follow this setting again. The accessors stay off this list anyway, for
    a different reason than before: the control is rendered per translate/polish
    model, and a glossary model picker is not where a user changes the level.
    The reviewer stays excluded as it always was — uncapped by design (D-166).

    Both directions are asserted. A control that is hidden where it bites costs
    the user money silently; a control that is shown where it does nothing costs
    them trust in every other control on the screen.
    """
    ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    fn = ts.split("function deepseekIsInPlay(", 1)[1].split("\n}", 1)[0]
    for accessor in ("getEffectiveModel(", "polishModelSelectEl"):
        assert accessor in fn, (
            f"deepseekIsInPlay does not consult {accessor} — the control would "
            f"be hidden for a run that uses DeepSeek on that pass"
        )
    for absent in ("effectiveGlossaryFastModel(", "effectiveGlossaryStyleModel(",
                   "reviewModel", "review_model"):
        assert absent not in fn, (
            f"deepseekIsInPlay consults {absent}, but this setting does not "
            f"reach that pass — the control would promise a knob that does "
            f"nothing there"
        )
    # And the section is hidden in the markup, so it only appears when shown.
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    section = html.split('id="deepseek-thinking-section"', 1)[1].split(">", 1)[0]
    assert "hidden" in section, (
        "the section must start hidden — it is revealed by applyDeepseekThinkingSection"
    )


def test_the_voice_pass_that_the_control_skips_says_so() -> None:
    """Voice & style is the one DeepSeek pass the reasoning control does not
    reach: it sends no level, so it thinks at DeepSeek's default of High (the
    wire half is pinned in test_glossary_thinking_cap.py). Until D-681 nothing
    on screen said so — a user translating with OpenAI and analysing voice on
    DeepSeek V4 Pro had no control, no note and no thinking in the price.

    Pinned at the three places the claim is made: the note under the voice
    model picker (hidden until a direct DeepSeek model is the effective one),
    and the reasoning popover, which used to say EVERY call states the level."""
    ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    fn = ts.split("function syncVoiceDeepseekNote(", 1)[1].split("\n}", 1)[0]
    assert "effectiveGlossaryStyleModel(" in fn, (
        "the note must follow the EFFECTIVE voice model — '(same as translation "
        "model)' on a DeepSeek translation is the same pass on the same default"
    )
    assert '"deepseek/"' in fn
    assert "syncVoiceDeepseekNote()" in ts.split("function updateTimeEstimate(", 1)[1], (
        "nothing re-syncs the note when the voice or translation model changes"
    )

    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    note = html.split('id="voice-deepseek-thinking-note"', 1)[1].split(">", 1)[0]
    assert "hidden" in note
    sub = html.split('id="deep-analysis-sub"', 1)[1].split("</div>", 1)[0]
    assert 'id="voice-deepseek-thinking-note"' in sub, (
        "the note must live inside the voice sub-panel, or it shows with the toggle off"
    )

    en = json.loads(
        (_ROOT / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))
    p1 = en["prose.pop.adv.deepseekThinking.p1"]
    assert "always states the level" not in p1
    assert "voice" in p1.lower()
