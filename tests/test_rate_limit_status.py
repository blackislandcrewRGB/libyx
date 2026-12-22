"""Rate-limit display normalisation — app/rate_limit_status.py.

The three reset formats are the point of this file. Each provider expresses
"when does the window refill" differently, and the failure mode of getting it
wrong is a countdown on screen that is silently nonsense rather than an
exception anyone would notice.
"""

import pytest

from app.rate_limit_status import parse_reset_seconds, snapshot

NOW = 1_755_000_000.0  # fixed clock; every expectation below is relative to it


# ── parse_reset_seconds ─────────────────────────────────────────────────────

class TestRfc3339:
    """Anthropic's form — the only reset it gives us."""

    def test_future_instant_becomes_a_countdown(self):
        # 2025-08-12T12:40:00Z is NOW + 600 (see the epoch constant above).
        at = "2025-08-12T12:40:00Z"
        got = parse_reset_seconds(at, now=NOW)
        assert got is not None
        # Anchor on the parsed value rather than a hand-computed epoch.
        import datetime as dt
        expected = dt.datetime.fromisoformat(
            at.replace("Z", "+00:00")).timestamp() - NOW
        assert got == pytest.approx(max(0.0, expected))

    def test_offset_form_is_accepted(self):
        assert parse_reset_seconds("2035-01-01T00:00:00+00:00", now=NOW) > 0

    def test_naive_timestamp_is_read_as_utc(self):
        with_tz = parse_reset_seconds("2035-01-01T00:00:00Z", now=NOW)
        naive = parse_reset_seconds("2035-01-01T00:00:00", now=NOW)
        assert naive == with_tz

    def test_past_instant_clamps_to_zero_not_negative(self):
        # A countdown that runs backwards on screen is worse than one at 0.
        assert parse_reset_seconds("2001-01-01T00:00:00Z", now=NOW) == 0.0


class TestGoDuration:
    """OpenAI's form."""

    @pytest.mark.parametrize("raw,expected", [
        ("1s", 1.0),
        ("6m0s", 360.0),
        ("2h3m4s", 7384.0),
        ("1.5s", 1.5),
        ("750ms", 0.75),
        ("90m", 5400.0),
    ])
    def test_shapes(self, raw, expected):
        assert parse_reset_seconds(raw, now=NOW) == pytest.approx(expected)

    def test_ms_is_not_parsed_as_minutes(self):
        # The regression this guards: a naive `m` match reads "750ms" as
        # 750 minutes — a 12-hour countdown for a sub-second wait.
        assert parse_reset_seconds("750ms", now=NOW) < 1.0

    def test_unparseable_word_is_none(self):
        assert parse_reset_seconds("soon", now=NOW) is None


class TestBareNumbers:
    """OpenRouter's form, plus the plain-seconds case."""

    def test_epoch_milliseconds(self):
        assert parse_reset_seconds(str(int((NOW + 30) * 1000)), now=NOW) == \
            pytest.approx(30.0)

    def test_epoch_seconds(self):
        assert parse_reset_seconds(str(int(NOW + 45)), now=NOW) == \
            pytest.approx(45.0)

    def test_small_number_is_a_duration_not_an_epoch(self):
        # 34 seconds from now, not 1970-01-01 plus 34 seconds.
        assert parse_reset_seconds("34", now=NOW) == pytest.approx(34.0)

    def test_past_epoch_clamps_to_zero(self):
        assert parse_reset_seconds(str(int(NOW - 500)), now=NOW) == 0.0


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_empty_inputs_are_none(raw):
    assert parse_reset_seconds(raw, now=NOW) is None


# ── snapshot ────────────────────────────────────────────────────────────────

class TestSnapshotPerProvider:

    def test_openai_shape(self):
        got = snapshot({
            "x-ratelimit-remaining-requests": "812",
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-tokens": "1400000",
            "x-ratelimit-limit-tokens": "2000000",
            "x-ratelimit-reset-requests": "6m0s",
        }, provider="openai", now=NOW)
        assert got["requests"] == {"remaining": 812, "limit": 1000}
        assert got["tokens"] == {"remaining": 1400000, "limit": 2000000}
        assert got["reset_in_seconds"] == 360.0
        assert got["provider"] == "openai"

    def test_anthropic_dual_naming_from_litellm(self):
        """litellm rewrites limit/remaining AND passes the originals through,
        so the reset header is only available under the anthropic-* name."""
        got = snapshot({
            "x-ratelimit-remaining-requests": "40",          # litellm rewrite
            "x-ratelimit-limit-requests": "1000",            # litellm rewrite
            "anthropic-ratelimit-requests-remaining": "40",  # original
            "anthropic-ratelimit-requests-limit": "1000",
            "anthropic-ratelimit-input-tokens-remaining": "50000",
            "anthropic-ratelimit-input-tokens-limit": "2000000",
            "anthropic-ratelimit-requests-reset": "2035-01-01T00:00:00Z",
        }, provider="anthropic", now=NOW)
        assert got["requests"] == {"remaining": 40, "limit": 1000}
        assert got["tokens"] == {"remaining": 50000, "limit": 2000000}
        assert got["reset_in_seconds"] > 0

    def test_openrouter_bare_pair(self):
        got = snapshot({
            "x-ratelimit-remaining": "5",
            "x-ratelimit-limit": "20",
            "x-ratelimit-reset": str(int((NOW + 12) * 1000)),
        }, provider="openrouter", now=NOW)
        assert got["requests"] == {"remaining": 5, "limit": 20}
        assert got["reset_in_seconds"] == pytest.approx(12.0)
        assert "tokens" not in got

    def test_provider_that_sends_nothing_returns_none(self):
        """DeepSeek and Gemini. None means 'render no widget' — a meter reading
        zero would look like an exhausted quota."""
        assert snapshot({}, provider="deepseek", now=NOW) is None

    def test_headers_without_a_usable_pair_return_none(self):
        # Remaining with no limit is not renderable as a meter.
        assert snapshot({"x-ratelimit-remaining-requests": "5"},
                        provider="openai", now=NOW) is None


class TestTightestAxis:
    """The UI leads with whichever axis will actually stop the run."""

    def test_tokens_can_be_tighter_than_requests(self):
        got = snapshot({
            "x-ratelimit-remaining-requests": "990",
            "x-ratelimit-limit-requests": "1000",     # 99% left
            "x-ratelimit-remaining-tokens": "100000",
            "x-ratelimit-limit-tokens": "2000000",    # 5% left
        }, provider="anthropic", now=NOW)
        assert got["tightest"] == "tokens"

    def test_requests_can_be_tighter_than_tokens(self):
        got = snapshot({
            "x-ratelimit-remaining-requests": "3",
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-tokens": "1900000",
            "x-ratelimit-limit-tokens": "2000000",
        }, provider="anthropic", now=NOW)
        assert got["tightest"] == "requests"

    def test_single_axis_names_itself(self):
        got = snapshot({"x-ratelimit-remaining": "5", "x-ratelimit-limit": "20"},
                       provider="openrouter", now=NOW)
        assert got["tightest"] == "requests"


class TestDefensiveShapes:

    def test_zero_limit_is_dropped_not_divided_by(self):
        got = snapshot({
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-limit-requests": "0",
            "x-ratelimit-remaining-tokens": "10",
            "x-ratelimit-limit-tokens": "100",
        }, provider="openai", now=NOW)
        assert "requests" not in got
        assert got["tokens"] == {"remaining": 10, "limit": 100}

    def test_non_numeric_values_are_skipped(self):
        assert snapshot({"x-ratelimit-remaining-requests": "n/a",
                         "x-ratelimit-limit-requests": "1000"},
                        provider="openai", now=NOW) is None

    def test_unparseable_reset_omits_the_field_and_keeps_the_meter(self):
        got = snapshot({
            "x-ratelimit-remaining-requests": "10",
            "x-ratelimit-limit-requests": "100",
            "x-ratelimit-reset-requests": "whenever",
        }, provider="openai", now=NOW)
        assert "reset_in_seconds" not in got
        assert got["requests"] == {"remaining": 10, "limit": 100}

    def test_float_valued_counts_are_truncated_not_crashed(self):
        got = snapshot({"x-ratelimit-remaining-requests": "812.0",
                        "x-ratelimit-limit-requests": "1000.0"},
                       provider="openai", now=NOW)
        assert got["requests"] == {"remaining": 812, "limit": 1000}
