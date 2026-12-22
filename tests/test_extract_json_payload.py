"""Tests for _extract_json_payload — defensive multi-path JSON extraction
from LiteLLM Message objects.

Background: LiteLLM's Anthropic adapter has two output modes for
`response_format=json_schema`. The "json-mode magic" path puts the
payload in `message.content`; the "tool-mode passthrough" path puts it
in `message.tool_calls[0].function.arguments` with `content=None`.
Empirically ~75% of Pass 1b first-attempts on Anthropic models took
the latter path before this fix landed. _extract_json_payload tries
both paths plus a defensive provider_specific_fields fallback.

These tests use SimpleNamespace mocks rather than real LiteLLM types
because the contract is "duck-typed access to .content / .tool_calls /
.function.arguments" — the production code uses getattr/dict-key
access for both attribute-and-dict-style objects, so the test mocks
mirror both shapes.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.glossary import _extract_json_payload, _unwrap_envelope


# ── Path 1: text mode (content has the JSON) ─────────────────────────


def test_text_mode_returns_content() -> None:
    msg = SimpleNamespace(
        content='{"voice_profile": {"tone": "wry"}}',
        tool_calls=None,
    )
    assert _extract_json_payload(msg, "test") == '{"voice_profile": {"tone": "wry"}}'


def test_text_mode_strips_whitespace_only_falls_through() -> None:
    """If content is just whitespace, fall through to tool_calls path."""
    msg = SimpleNamespace(
        content="   \n\t  ",
        tool_calls=[
            SimpleNamespace(
                function=SimpleNamespace(arguments='{"voice_profile": {"tone": "x"}}')
            )
        ],
    )
    result = _extract_json_payload(msg, "test")
    assert result == '{"voice_profile": {"tone": "x"}}'


# ── Path 2: tool_calls mode (Anthropic json_schema fallback) ────────


def test_tool_calls_object_path() -> None:
    """function is an object with .arguments attribute."""
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(
                function=SimpleNamespace(
                    name="json_tool_call",
                    arguments='{"voice_profile": {"tone": "wry"}}',
                )
            )
        ],
    )
    assert _extract_json_payload(msg, "test") == '{"voice_profile": {"tone": "wry"}}'


def test_tool_calls_dict_path() -> None:
    """function is a plain dict — older LiteLLM versions used this."""
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            {
                "function": {
                    "name": "json_tool_call",
                    "arguments": '{"voice_profile": {"tone": "wry"}}',
                }
            }
        ],
    )
    assert _extract_json_payload(msg, "test") == '{"voice_profile": {"tone": "wry"}}'


def test_tool_calls_with_invalid_json_falls_through() -> None:
    """Malformed JSON in tool_calls.arguments is skipped, not returned."""
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(function=SimpleNamespace(arguments="not json {{{"))
        ],
    )
    # All paths fail → returns "{}"
    assert _extract_json_payload(msg, "test") == "{}"


def test_tool_calls_first_valid_wins() -> None:
    """Multiple tool_calls — first one with parseable arguments wins."""
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(function=SimpleNamespace(arguments="not json")),
            SimpleNamespace(function=SimpleNamespace(arguments='{"x": 1}')),
        ],
    )
    assert _extract_json_payload(msg, "test") == '{"x": 1}'


def test_tool_calls_empty_arguments_skipped() -> None:
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(function=SimpleNamespace(arguments="")),
            SimpleNamespace(function=SimpleNamespace(arguments='{"y": 2}')),
        ],
    )
    assert _extract_json_payload(msg, "test") == '{"y": 2}'


def test_tool_calls_none_function_skipped() -> None:
    """A tool_call with no function attribute shouldn't crash the extractor."""
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(function=None),
            SimpleNamespace(function=SimpleNamespace(arguments='{"z": 3}')),
        ],
    )
    assert _extract_json_payload(msg, "test") == '{"z": 3}'


# ── Path 3: provider_specific_fields fallback ───────────────────────


def test_psf_fallback() -> None:
    """provider_specific_fields path fires when content + tool_calls empty."""
    msg = SimpleNamespace(
        content=None,
        tool_calls=None,
        provider_specific_fields={
            "raw_response": '{"voice_profile": {"tone": "psf"}}',
        },
    )
    assert _extract_json_payload(msg, "test") == '{"voice_profile": {"tone": "psf"}}'


def test_psf_invalid_json_skipped() -> None:
    msg = SimpleNamespace(
        content=None,
        tool_calls=None,
        provider_specific_fields={
            "raw_response": "this is not json",
        },
    )
    assert _extract_json_payload(msg, "test") == "{}"


# ── All-paths-fail case ─────────────────────────────────────────────


def test_all_paths_empty_returns_default() -> None:
    """No content, no tool_calls, no PSF — return "{}" so downstream
    Pydantic raises its normal "field required" error and the strict-
    retry cascade kicks in. Should also log the message structure for
    diagnostic visibility."""
    msg = SimpleNamespace(content=None, tool_calls=None)
    assert _extract_json_payload(msg, "test") == "{}"


def test_message_with_no_attributes_at_all() -> None:
    """Defensive: a Message-like object missing all expected fields
    should not crash, just return "{}"."""
    msg = SimpleNamespace()
    assert _extract_json_payload(msg, "test") == "{}"


# ── Integration: realistic Anthropic-via-LiteLLM Message shape ──────


def test_realistic_anthropic_tool_use_message() -> None:
    """Approximation of what LiteLLM produces when its json-mode magic
    misses — full payload buried in tool_calls. This is the exact case
    that was costing us 75% Pass 1b retries."""
    payload_json = (
        '{"voice_profile": {"tone": "warm", "register": "casual",'
        ' "narrator_pov": "first", "sentence_rhythm": "varied"}}'
    )
    msg = SimpleNamespace(
        content=None,
        role="assistant",
        tool_calls=[
            SimpleNamespace(
                id="toolu_abc123",
                type="function",
                function=SimpleNamespace(
                    name="json_tool_call",
                    arguments=payload_json,
                ),
            )
        ],
        function_call=None,
        provider_specific_fields={"citations": None, "thinking_blocks": None},
    )
    assert _extract_json_payload(msg, "build_style_analysis_realtime[strict]") == payload_json


# ── _unwrap_envelope: peel single-key LiteLLM envelopes ──────────────
#
# Regression for the 2026-07-02 Sonnet-5 Pass-1b failure: litellm wrapped the
# StyleAnalysis payload as {"json_value": {...}}, the unwrap only handled
# {"parameter": {...}}, so voice_profile read as "missing" and Pass 1b degraded
# to a fast-only glossary (no character_voices → no N3 gender).


def test_unwrap_json_value_envelope() -> None:
    inner = {"voice_profile": {"tone": "wry"}, "character_voices": []}
    assert _unwrap_envelope({"json_value": inner}) is inner


def test_unwrap_value_envelope() -> None:
    # Sonnet 5 emitted this variant on a retry of the same book that produced
    # {"json_value": ...} on the first attempt (2026-07-02).
    inner = {"voice_profile": {"tone": "wry"}, "character_voices": []}
    assert _unwrap_envelope({"value": inner}) is inner


def test_unwrap_parameter_envelope_still_works() -> None:
    inner = {"names": ["Anna"], "terms": []}
    assert _unwrap_envelope({"parameter": inner}) is inner


def test_unwrap_doubly_wrapped() -> None:
    inner = {"voice_profile": {"tone": "wry"}}
    assert _unwrap_envelope({"json_value": {"parameter": inner}}) is inner


def test_unwrap_leaves_real_payload_untouched() -> None:
    # A genuine payload (multiple keys, or no envelope key) is returned as-is.
    real = {"voice_profile": {"tone": "wry"}, "character_voices": []}
    assert _unwrap_envelope(real) is real
    single_real = {"voice_profile": {"tone": "wry"}}
    assert _unwrap_envelope(single_real) is single_real


def test_unwrap_ignores_non_dict_wrapped_value() -> None:
    # {"json_value": "<str>"} is not a nested object — leave it for the normal
    # decode/validation path rather than unwrapping to a bare string.
    payload = {"json_value": "not-a-dict"}
    assert _unwrap_envelope(payload) is payload


# ── schema-aware tier: novel wrapper keys ────────────────────────────
#
# Regression for the second 2026-07-02 Sonnet-5 Pass-1b failure (The Academy
# of Life → Swedish): the SAME model that produced {"json_value"}/{"value"}
# (handled by the whitelist above) wrapped a complete, valid StyleAnalysis
# payload as {"$PARAMETER_NAME": {...}} on attempt 1 and {"params": {...}}
# on the retry — a NEW key each time, so the whitelist could never keep up.
# The strict path failed twice; the permissive schema (all fields optional)
# then VALIDATED the bare wrapper as an empty object, silently degrading the
# run to a fast-only glossary ("Voice & style: off" despite the toggle on).

_STYLE_KEYS = frozenset(
    {"voice_profile", "character_voices", "style_examples", "cultural_notes"}
)


def test_unwrap_novel_placeholder_envelope() -> None:
    inner = {"voice_profile": {"tone": "wry"}, "character_voices": []}
    assert _unwrap_envelope({"$PARAMETER_NAME": inner}, _STYLE_KEYS) is inner


def test_unwrap_novel_params_envelope() -> None:
    inner = {"voice_profile": {"tone": "wry"}, "character_voices": []}
    assert _unwrap_envelope({"params": inner}, _STYLE_KEYS) is inner


def test_unknown_envelope_needs_expected_keys() -> None:
    # Without schema context the unknown key is left alone — only the
    # whitelist tier applies.
    payload = {"params": {"voice_profile": {"tone": "wry"}}}
    assert _unwrap_envelope(payload) is payload


def test_unknown_key_with_no_shared_fields_not_peeled() -> None:
    # A single unknown key whose contents share nothing with the schema is
    # not an envelope — blind unwrapping would corrupt, so leave it for the
    # normal validation-failure path.
    payload = {"params": {"foo": 1, "bar": 2}}
    assert _unwrap_envelope(payload, _STYLE_KEYS) is payload


def test_expected_single_field_payload_not_peeled() -> None:
    # A legitimate single-field payload whose key IS a schema property must
    # never be mistaken for an envelope.
    payload = {"voice_profile": {"tone": "wry"}}
    assert _unwrap_envelope(payload, _STYLE_KEYS) is payload


def test_unwrap_known_envelope_around_novel_envelope() -> None:
    inner = {"voice_profile": {"tone": "wry"}}
    assert _unwrap_envelope({"json_value": {"params": inner}}, _STYLE_KEYS) is inner
