"""Tests for _extract_json and _repair_unescaped_quotes in app/translator.py.

Regression for the "Haiku unescaped-quote" bug: small models sometimes emit
dialogue with bare ASCII double-quotes inside JSON string values:

    {"html": ""Hello," she said."}   ← breaks json.loads

This causes json.loads to close the string at the second ", leaving the
dialogue text as an unexpected token.  _repair_unescaped_quotes (4th
fallback in _extract_json) escapes content quotes so the JSON becomes:

    {"html": "\\"Hello,\\" she said."}   ← parses correctly

Observed in production: 66 split-fallback events on a Haiku 4.5 realtime
job (2026-05-21), all due to this issue in chapters with Swedish dialogue.
"""

from __future__ import annotations

import json

import pytest

from app.translator import (
    _extract_json,
    _json_error_context,
    _repair_unescaped_quotes,
    _salvage_json_items,
)


# ── _repair_unescaped_quotes unit tests ─────────────────────────────────────

class TestRepairUnescapedQuotes:
    def test_no_unescaped_quotes_unchanged(self):
        valid = '{"id": 1, "html": "No quotes here."}'
        assert _repair_unescaped_quotes(valid) == valid

    def test_already_escaped_quote_unchanged(self):
        valid = r'{"id": 1, "html": "\"Hello,\" she said."}'
        result = _repair_unescaped_quotes(valid)
        # Already valid JSON — should round-trip cleanly
        assert json.loads(result) == {"id": 1, "html": '"Hello," she said.'}

    def test_opening_dialogue_quote_escaped(self):
        broken = '{"id": 1, "html": ""Hello," she said."}'
        repaired = _repair_unescaped_quotes(broken)
        data = json.loads(repaired)
        assert data["html"] == '"Hello," she said.'

    def test_both_dialogue_quotes_escaped(self):
        broken = '{"id": 1, "html": ""Hello, world!""}'
        repaired = _repair_unescaped_quotes(broken)
        data = json.loads(repaired)
        assert data["html"] == '"Hello, world!"'

    def test_multiple_dialogue_exchanges(self):
        # Two dialogue turns in one html field
        broken = '{"id": 1, "html": ""Hi," said A. "Bye," said B."}'
        repaired = _repair_unescaped_quotes(broken)
        data = json.loads(repaired)
        assert '"Hi," said A.' in data["html"]
        assert '"Bye," said B.' in data["html"]

    def test_html_attribute_quotes_not_lost(self):
        # Attribute quotes in HTML that were already escaped stay escaped
        valid = r'{"id": 1, "html": "<a id=\"anchor\">text</a>"}'
        result = _repair_unescaped_quotes(valid)
        data = json.loads(result)
        assert data["html"] == '<a id="anchor">text</a>'

    def test_swedish_dialogue_quote(self):
        # Exact pattern from the 2026-05-21 Haiku production failure
        broken = (
            '{"translations": [{"id": 131, "html": '
            '""Var god säg till Mr. Krantz att han kan nå mig, ja?" sa Carella."}]}'
        )
        repaired = _repair_unescaped_quotes(broken)
        data = json.loads(repaired)
        assert data["translations"][0]["html"].startswith('"Var god')

    def test_empty_string_unchanged(self):
        assert _repair_unescaped_quotes("") == ""

    def test_no_string_values_unchanged(self):
        obj = "42"
        assert _repair_unescaped_quotes(obj) == obj


# ── _extract_json integration tests ─────────────────────────────────────────

class TestExtractJsonRepairPath:
    """Verify _extract_json triggers quote-repair when all direct attempts fail."""

    def test_plain_valid_json(self):
        raw = '{"translations": [{"id": 1, "html": "Hello."}]}'
        result = _extract_json(raw)
        assert result is not None
        assert result["translations"][0]["html"] == "Hello."

    def test_fenced_valid_json(self):
        raw = '```json\n{"translations": [{"id": 1, "html": "Hello."}]}\n```'
        result = _extract_json(raw)
        assert result is not None
        assert result["translations"][0]["html"] == "Hello."

    def test_unescaped_dialogue_quote_repaired(self):
        # This is the exact pattern that caused the 66 split-fallback events.
        # Before the fix, _extract_json returned None for this input.
        raw = (
            '```json\n'
            '{"translations": [{"id": 65, "html": ""What else?" said Krantz."}]}'
            '\n```'
        )
        result = _extract_json(raw)
        assert result is not None, (
            "_extract_json should repair and return translations, not None"
        )
        assert len(result["translations"]) == 1
        assert '"What else?"' in result["translations"][0]["html"]

    def test_unescaped_quote_in_multiple_translations(self):
        raw = (
            '{"translations": ['
            '{"id": 1, "html": ""Hello," she said."}, '
            '{"id": 2, "html": "Normal text."}'
            ']}'
        )
        result = _extract_json(raw)
        assert result is not None
        assert len(result["translations"]) == 2
        assert '"Hello,"' in result["translations"][0]["html"]

    def test_truncated_json_still_returns_none(self):
        # finish_reason=length — truncated mid-array, no repair can fix this
        raw = '{"translations": [{"id": 1, "html": "Hello'
        result = _extract_json(raw)
        assert result is None


# ── _salvage_json_items: one bad entry must cost one entry ──────────────────

class TestSalvageJsonItems:
    """The list is read object by object when the document as a whole will not.

    `_extract_json` asks whether the WHOLE response is JSON, which is the right
    question for a body batch (there is a rescue path behind it) and the wrong
    one for the table of contents (there is none). One issue's 60 chapter names
    were all lost to a single malformed entry, on a paid call whose answer was
    correct entry for entry.
    """

    @staticmethod
    def _response(count: int = 12) -> str:
        entries = ",\n    ".join(
            f'{{"id": {i}, "html": "Titel {i}"}}' for i in range(count))
        return '{\n  "translations": [\n    ' + entries + '\n  ]\n}'

    def test_a_clean_response_needs_no_salvage(self):
        assert _extract_json(self._response()) is not None

    def test_a_trailing_comma_costs_nothing(self):
        broken = self._response().replace(
            '{"id": 11, "html": "Titel 11"}', '{"id": 11, "html": "Titel 11"},')
        assert _extract_json(broken) is None, "precondition: the document fails"
        assert len(_salvage_json_items(broken)) == 12

    def test_a_missing_comma_costs_nothing(self):
        broken = self._response().replace(
            '{"id": 5, "html": "Titel 5"},', '{"id": 5, "html": "Titel 5"}')
        assert _extract_json(broken) is None
        assert len(_salvage_json_items(broken)) == 12

    def test_a_comment_costs_nothing(self):
        broken = self._response().replace(
            '    {"id": 4', '    // en not om nästa post\n    {"id": 4')
        assert _extract_json(broken) is None
        assert len(_salvage_json_items(broken)) == 12

    def test_an_unterminated_string_costs_the_entries_around_it(self):
        """Not all of them. Recall, never correctness — every candidate is
        handed to json.loads and dropped if it does not parse."""
        broken = self._response().replace(
            '{"id": 6, "html": "Titel 6"}', '{"id": 6, "html": "Titel 6}')
        salvaged = _salvage_json_items(broken)
        ids = {o["id"] for o in salvaged}
        assert ids >= {0, 1, 2, 3, 4, 5}, "the entries before the break survive"
        assert 6 not in ids, "the broken entry is dropped, not guessed at"

    def test_an_object_with_no_id_is_not_a_translation(self):
        assert _salvage_json_items('{"note": "beklagar", "html": "Titel"}') == []

    def test_nothing_is_salvaged_from_prose(self):
        assert _salvage_json_items("Sorry, I cannot translate that.") == []

    def test_a_dialogue_quote_is_repaired_per_object(self):
        """Repairing one object is safer than repairing the whole document."""
        broken = ('{"translations": [{"id": 0, "html": "Titel"},,'
                  ' {"id": 1, "html": ""Hej," sa hon."}]}')
        ids = {o["id"]: o["html"] for o in _salvage_json_items(broken)}
        assert ids[0] == "Titel"
        assert "Hej" in ids[1]


class TestJsonErrorContext:
    """The warning has to name the malformation, not the opening of the file."""

    def test_it_points_at_the_break_not_the_beginning(self):
        broken = ('{"translations": [' +
                  ",".join(f'{{"id": {i}, "html": "Titel {i}"}}' for i in range(40)) +
                  ',,]}')
        message = _json_error_context(broken)
        assert "pos " in message and "Titel 39" in message

    def test_text_that_parses_says_so(self):
        assert "parses on its own" in _json_error_context('{"a": 1}')
