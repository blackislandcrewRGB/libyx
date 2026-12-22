"""Tests for app.critic.scrub_spans.

scrub_spans validates CriticIssue.span fields in-place against the actual
draft text. Covers:
  a. None spans are left untouched.
  b. Spans shorter than 8 chars are always dropped (too short to anchor).
  c. Exact substring matches are kept unconditionally.
  d. Near-misses with difflib coverage >= 0.50 are kept.
  e. Hallucinated spans with coverage < 0.50 are set to None.
  f. Mixed list: some dropped, some kept.
  g. Empty issue list doesn't raise.
"""

from __future__ import annotations

import pytest

from app.critic import CriticIssue, scrub_spans


# ── Helpers ────────────────────────────────────────────────────────────


def _issue(span: str | None) -> CriticIssue:
    return CriticIssue(
        issue_type="fluency",
        severity="minor",
        explanation="test",
        span=span,
    )


# ── Tests ──────────────────────────────────────────────────────────────


def test_none_span_untouched():
    issues = [_issue(None)]
    scrub_spans(issues, "some draft text that is long enough")
    assert issues[0].span is None


def test_short_span_dropped():
    # < 8 characters — always dropped regardless of match
    issues = [_issue("short")]
    scrub_spans(issues, "short text is here")
    assert issues[0].span is None


def test_span_exactly_7_chars_dropped():
    issues = [_issue("abcdefg")]
    scrub_spans(issues, "abcdefg is in the draft")
    assert issues[0].span is None


def test_span_exactly_8_chars_not_short_dropped():
    # 8 chars passes the length gate; drops only if coverage fails
    # Here it's an exact match so it must be kept
    issues = [_issue("abcdefgh")]
    scrub_spans(issues, "prefix abcdefgh suffix")
    assert issues[0].span == "abcdefgh"


def test_exact_substring_kept():
    draft = "The protagonist walked slowly through the empty corridor."
    span = "walked slowly through the empty"
    issues = [_issue(span)]
    scrub_spans(issues, draft)
    assert issues[0].span == span


def test_near_miss_above_threshold_kept():
    # span differs by one word at the end — long common prefix gives high coverage
    draft = "The quick brown fox jumps over the lazy dog"
    span  = "The quick brown fox jumps over the lazy cat"  # differs only in last word
    # longest common: "The quick brown fox jumps over the lazy " (40 chars), span=43
    # coverage = 40/43 ≈ 0.93 → keep
    issues = [_issue(span)]
    scrub_spans(issues, draft)
    assert issues[0].span == span


def test_hallucinated_span_dropped():
    draft = "She opened the door and stepped into the sunlight."
    span  = "completely fabricated passage that does not appear anywhere"
    issues = [_issue(span)]
    scrub_spans(issues, draft)
    assert issues[0].span is None


def test_low_coverage_span_dropped():
    # Only a short fragment of span appears in draft → coverage < 0.50
    draft = "Rain fell on the quiet street."
    span  = "xyzzy nothing matches here at all whatsoever truly"
    issues = [_issue(span)]
    scrub_spans(issues, draft)
    assert issues[0].span is None


def test_mixed_list_correct_subset_kept():
    draft = "He hesitated at the threshold before entering the room."

    exact    = _issue("hesitated at the threshold")          # exact match → keep
    near     = _issue("hesitated at the threshold before entring")  # typo → near-miss keep
    short    = _issue("abc")                                 # < 8 chars → drop
    halluc   = _issue("totally invented text not in draft at all and never was")  # drop
    none_iss = _issue(None)                                  # None → untouched

    issues = [exact, near, short, halluc, none_iss]
    scrub_spans(issues, draft)

    assert issues[0].span == "hesitated at the threshold"
    assert issues[1].span is not None   # near-miss kept (coverage well above 0.50)
    assert issues[2].span is None       # too short
    assert issues[3].span is None       # hallucinated
    assert issues[4].span is None       # was None, stays None


def test_empty_issues_list_no_error():
    scrub_spans([], "any draft text here")  # must not raise


def test_mutates_in_place_returns_none():
    issues = [_issue("fabricated span that will not be found here")]
    result = scrub_spans(issues, "completely different draft content")
    assert result is None
    assert issues[0].span is None
