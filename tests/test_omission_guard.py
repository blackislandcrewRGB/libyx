"""Unit tests for the silent-omission guard in the translate pass.

`_looks_like_omission` flags a translated block that came back suspiciously
shorter than the source (the model dropped content). It is the mirror of
`_looks_like_hallucination` and is translate-pass only — see backlog #18 and
docs/SILENT_SHRINKAGE_INVESTIGATION.md.
"""
from __future__ import annotations

from app.translator import (
    _OMISSION_MIN_SOURCE_CHARS,
    _OMISSION_RATIO_THRESHOLD,
    _looks_like_omission,
    _omission_ratio,
)


def _block(n: int) -> str:
    """A <p> block whose stripped text has exactly `n` non-whitespace chars."""
    return "<p>" + "x" * n + "</p>"


# ── _looks_like_omission ─────────────────────────────────────────────────────


def test_under_threshold_flags() -> None:
    """Substantial source, translation well under the ratio → flagged."""
    src = _block(300)
    assert _looks_like_omission(src, _block(100))  # ratio 0.33


def test_over_threshold_does_not_flag() -> None:
    """Substantial source, translation above the ratio → not flagged."""
    src = _block(300)
    assert not _looks_like_omission(src, _block(220))  # ratio 0.73


def test_short_source_never_flags() -> None:
    """A source block below the minimum length is exempt — even if the
    translation is empty or near-empty."""
    short = _block(_OMISSION_MIN_SOURCE_CHARS - 1)
    assert not _looks_like_omission(short, _block(1))
    assert not _looks_like_omission(short, "<p></p>")


def test_empty_source_never_flags() -> None:
    assert not _looks_like_omission("<p></p>", "<p></p>")
    assert not _looks_like_omission("", "")


def test_expanded_output_never_flags() -> None:
    """Output longer than the source (ratio > 1) is never an omission —
    that direction is `_looks_like_hallucination`'s job."""
    src = _block(300)
    assert not _looks_like_omission(src, _block(900))  # ratio 3.0


def test_threshold_boundary() -> None:
    """Exactly at the threshold is not flagged (strict <); just below is."""
    src = _block(300)
    at = int(300 * _OMISSION_RATIO_THRESHOLD)  # ratio == 0.60
    assert not _looks_like_omission(src, _block(at))
    assert _looks_like_omission(src, _block(at - 1))


def test_tags_and_whitespace_excluded() -> None:
    """Ratio is computed on tag-stripped, whitespace-free text — inline
    markup and spacing must not skew it."""
    src = "<p>" + "word " * 60 + "</p>"          # 240 non-ws chars
    full = "<p><em>" + "ord " * 60 + "</em></p>"  # 180 non-ws chars, ratio 0.75
    assert not _looks_like_omission(src, full)
    gutted = "<p>" + "ord " * 20 + "</p>"          # 60 non-ws chars, ratio 0.25
    assert _looks_like_omission(src, gutted)


# ── _omission_ratio ──────────────────────────────────────────────────────────


def test_ratio_none_for_short_source() -> None:
    assert _omission_ratio(_block(_OMISSION_MIN_SOURCE_CHARS - 1), _block(10)) is None


def test_ratio_value_for_substantial_source() -> None:
    assert _omission_ratio(_block(300), _block(150)) == 0.5
