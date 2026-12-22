"""_fetch_gemini must not join Gemini thought parts into the translation.

A thinking-enabled request can return the model's reasoning as its own part —
`Part(text=…, thought=True)` — and the extraction used to join every part
carrying `.text`, with no filter. All four Gemini models in the registry run
`thinking_level=LOW` in batch and go through this line.

NOT a fix for the self-correction defect in
docs/investigations/GEMINI_SELF_CORRECTION_LEAKAGE.md — that hypothesis was
falsified structurally (parts concatenate in order and cannot interleave; the
observed corrections were mid-clause inside marker blocks). This closes a gap
that has never been observed firing, and the tests below are written against
the SDK's own type definition rather than observed traffic, because Libyx
stores only a post-extraction snapshot (`text_by_custom_id`) and no raw
provider response exists to test against.

The filter is `thought is True` and nothing else. Two ways of writing it are
wrong and both are pinned here:
  * `thought is False` would match nothing — the SDK default is None.
  * `thought_signature` is not the marker — it can ride along on ORDINARY text
    parts, so filtering on it would discard real translation.

Run with: python3 -m pytest tests/test_gemini_thought_part_filter.py -v
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.batch_providers import _fetch_gemini


# ── helpers ──────────────────────────────────────────────────────────────

def _part(text=None, **kw):
    """A response part. Passing no `thought` leaves the attribute ABSENT,
    which is the shape the pre-existing tests already exercise."""
    return SimpleNamespace(text=text, **kw)


def _response(*, cid: str, parts: list, finish_reason: str | None = "STOP"):
    r = SimpleNamespace()
    r.metadata = {"chapter_key": cid}
    r.error = None
    candidate = SimpleNamespace(
        content=SimpleNamespace(parts=parts),
        finish_reason=SimpleNamespace(name=finish_reason) if finish_reason else None,
    )
    r.response = SimpleNamespace(candidates=[candidate], usage_metadata=None)
    return r


def _fetch(responses: list):
    job = SimpleNamespace(dest=SimpleNamespace(inlined_responses=responses))
    client = MagicMock()
    client.batches.get.return_value = job
    with patch("app.batch_providers._gemini_client", return_value=client):
        return _fetch_gemini("fake-batch-id", "fake-key")


def _legacy_join(parts) -> str:
    """The extraction expression EXACTLY as it stood before the filter, kept
    verbatim so the no-thought case can be asserted byte-identical rather than
    inferred from the diff being small."""
    return "".join(
        p.text for p in parts if hasattr(p, "text") and p.text
    ).strip()


# ── 1. byte-identity for the non-thought case ────────────────────────────

# Four production models route through this line; the regression risk is not
# the filter firing, it is the filter changing anything when it should not.
_NO_THOUGHT_CASES = [
    pytest.param([_part("hello")], id="single"),
    pytest.param([_part("a"), _part("b"), _part("c")], id="multi-join"),
    pytest.param([_part("  padded  ")], id="strip-behaviour"),
    pytest.param([_part("a"), _part(""), _part("b")], id="empty-string-part"),
    pytest.param([_part("a"), _part(None), _part("b")], id="none-text-part"),
    pytest.param([_part("a"), SimpleNamespace(), _part("b")], id="no-text-attr"),
    pytest.param([_part("x", thought=None)], id="thought-none"),
    pytest.param([_part("x", thought=False)], id="thought-false"),
    pytest.param([_part("⟦P0⟧svenska⟦/P0⟧\n⟦P1⟧mer⟦/P1⟧")], id="marker-payload"),
    pytest.param([], id="no-parts"),
]


@pytest.mark.parametrize("parts", _NO_THOUGHT_CASES)
def test_non_thought_output_is_byte_identical_to_the_old_expression(parts):
    """No thought part present → the joined text must be byte-for-byte what
    the pre-filter expression produced for the same input."""
    expected = _legacy_join(parts)
    result = _fetch([_response(cid="ch", parts=parts)])
    got = result.text_by_custom_id.get("ch")

    if expected:
        assert got == expected, f"drifted from pre-filter behaviour: {got!r} != {expected!r}"
        # Byte-level, not just equal-as-str.
        assert got.encode("utf-8") == expected.encode("utf-8")
    else:
        # Empty joins were never stored — that path is unchanged too.
        assert got is None
        assert result.failed_count == 1


# ── 2. the filter itself ─────────────────────────────────────────────────

def test_thought_part_is_excluded_and_translation_survives():
    result = _fetch([_response(cid="ch", parts=[
        _part("Let me reconsider — the organ is the brain, not the heart.", thought=True),
        _part("⟦P0⟧Hennes hjärna skymdes av blod.⟦/P0⟧"),
    ])])
    assert result.text_by_custom_id["ch"] == "⟦P0⟧Hennes hjärna skymdes av blod.⟦/P0⟧"


def test_thought_part_between_two_visible_parts_does_not_corrupt_the_join():
    result = _fetch([_response(cid="ch", parts=[
        _part("⟦P0⟧ett⟦/P0⟧"),
        _part("hmm, wait", thought=True),
        _part("⟦P1⟧två⟦/P1⟧"),
    ])])
    assert result.text_by_custom_id["ch"] == "⟦P0⟧ett⟦/P0⟧⟦P1⟧två⟦/P1⟧"


def test_absent_marker_keeps_the_part():
    """The default shape: `thought` not set at all. Must be kept — failing
    safe means keeping text, never dropping it."""
    result = _fetch([_response(cid="ch", parts=[_part("translated")])])
    assert result.text_by_custom_id["ch"] == "translated"


def test_explicit_false_marker_keeps_the_part():
    result = _fetch([_response(cid="ch", parts=[_part("translated", thought=False)])])
    assert result.text_by_custom_id["ch"] == "translated"


def test_none_marker_keeps_the_part():
    """None is what google-genai actually puts on an ordinary text part — NOT
    False. A `thought is False` filter would match nothing; this pins that the
    implementation does not use one."""
    result = _fetch([_response(cid="ch", parts=[_part("translated", thought=None)])])
    assert result.text_by_custom_id["ch"] == "translated"


def test_truthy_non_bool_marker_keeps_the_part():
    """`thought is True` is exact: a stray truthy value is not a thought part
    and must not cost the user a translated block."""
    result = _fetch([_response(cid="ch", parts=[_part("translated", thought="yes")])])
    assert result.text_by_custom_id["ch"] == "translated"


# ── 3. thought_signature must not be used as the marker ──────────────────

def test_signature_does_not_rescue_a_real_thought_part():
    result = _fetch([_response(cid="ch", parts=[
        _part("reasoning", thought=True, thought_signature=b"\x01\x02"),
        _part("⟦P0⟧text⟦/P0⟧"),
    ])])
    assert result.text_by_custom_id["ch"] == "⟦P0⟧text⟦/P0⟧"


def test_signature_on_an_ordinary_part_never_drops_it():
    """thought_signature is an opaque context-preservation token that can ride
    along on ORDINARY text parts. Filtering on it would discard paid
    translation — the fail-unsafe direction this guard exists to avoid. This
    is the test that breaks if someone later switches the predicate."""
    result = _fetch([_response(cid="ch", parts=[
        _part("⟦P0⟧riktig översättning⟦/P0⟧", thought=None, thought_signature=b"\xde\xad"),
    ])])
    assert result.text_by_custom_id["ch"] == "⟦P0⟧riktig översättning⟦/P0⟧"


# ── 4. degenerate: nothing but thought ───────────────────────────────────

def test_only_thought_parts_is_classified_failed_not_silently_empty():
    """Everything filtered → no usable text. It must land in the provider-side
    failure tally so finalize routes the chapter to rescue, NOT be stored as an
    empty translation (which would ship a blank chapter)."""
    result = _fetch([_response(cid="ch", parts=[
        _part("all reasoning, no answer", thought=True),
    ])])
    assert "ch" not in result.text_by_custom_id
    assert result.failed_count == 1
    assert "ch" in result.failed_custom_ids


def test_only_thought_parts_does_not_affect_a_sibling_chapter():
    result = _fetch([
        _response(cid="bad", parts=[_part("reasoning", thought=True)]),
        _response(cid="good", parts=[_part("⟦P0⟧fine⟦/P0⟧")]),
    ])
    assert result.text_by_custom_id == {"good": "⟦P0⟧fine⟦/P0⟧"}
    assert result.failed_custom_ids == ["bad"]


# ── 5. the filter is observable ──────────────────────────────────────────

def test_filtering_emits_a_warning(caplog):
    """A thought part reaching batch output is information we do not currently
    have. It must surface above debug."""
    with caplog.at_level(logging.WARNING, logger="app.batch_providers"):
        _fetch([_response(cid="ch", parts=[
            _part("reasoning", thought=True), _part("text"),
        ])])
    hits = [r for r in caplog.records if "thought part" in r.getMessage()]
    assert hits, "filtering a thought part must be logged at WARNING"
    assert hits[0].levelno >= logging.WARNING
    assert "ch" in hits[0].getMessage()


def test_no_warning_when_nothing_is_filtered(caplog):
    with caplog.at_level(logging.WARNING, logger="app.batch_providers"):
        _fetch([_response(cid="ch", parts=[_part("text")])])
    assert not [r for r in caplog.records if "thought part" in r.getMessage()]


# ── 6. pin the SDK semantics the filter is built on ──────────────────────

def test_sdk_part_still_defaults_thought_to_none_not_false():
    """The filter's correctness rests on google-genai's own type definition:
    `Part.thought` is Optional[bool] defaulting to None. If a future SDK makes
    it default to False, or renames/removes it, this must break LOUDLY rather
    than the filter silently becoming a no-op.

    Asserted against the SDK field definition, not a hand-built stand-in.
    """
    from google.genai import types

    fields = getattr(types.Part, "model_fields", None)
    assert fields is not None, "google-genai Part is no longer a pydantic model"
    assert "thought" in fields, (
        "google-genai Part has no `thought` field — the batch thought filter "
        "in _fetch_gemini is keyed on it and is now a silent no-op"
    )
    assert fields["thought"].default is None, (
        "Part.thought no longer defaults to None. The filter uses "
        "`thought is True` precisely because an ordinary part carries None; "
        "re-check the predicate against the new default."
    )
    assert "thought_signature" in fields, (
        "Part.thought_signature is gone — the test pinning that it must NOT be "
        "used as the filter marker no longer describes the SDK"
    )


def test_sdk_real_part_built_with_text_only_has_thought_none():
    """The concrete shape the filter sees for an ordinary translated block."""
    from google.genai import types

    p = types.Part(text="hello")
    assert p.thought is None
    assert p.thought is not False  # the distinction the predicate depends on


def test_sdk_real_thought_part_round_trips():
    """A real SDK thought part carries BOTH text and thought=True — which is
    why the old `hasattr(p, 'text') and p.text` filter let it through."""
    from google.genai import types

    p = types.Part(text="reasoning", thought=True)
    assert p.text == "reasoning"
    assert p.thought is True


def test_real_sdk_parts_flow_through_the_filter_correctly():
    """End-to-end with genuine SDK objects rather than stand-ins."""
    from google.genai import types

    result = _fetch([_response(cid="ch", parts=[
        types.Part(text="internal reasoning", thought=True),
        types.Part(text="⟦P0⟧Svensk text.⟦/P0⟧"),
    ])])
    assert result.text_by_custom_id["ch"] == "⟦P0⟧Svensk text.⟦/P0⟧"
