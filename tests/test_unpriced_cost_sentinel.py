"""Unpriced runs must record `None`, not a false `$0.00` (P1).

A model id with no `PRICING` entry prices through `PRICING["unknown"]`, an
all-zero row — so `compute_cost_usd` legitimately returns 0.0 for it. Writing
that number into `production_summary.json` made an unpriced run
indistinguishable from a genuinely free one, and three downstream consumers
believed it:

  * the colophon printed "Cost: $0.00" into the delivered EPUB;
  * `db.rs` took the priced branch, so the book landed in `avg_cost_usd`,
    won `cheapest_book` outright, and skipped the `books_unpriced` counter
    that exists for exactly this case;
  * the preview split subtracted a priced glossary cost from it.

`has_unpriced_usage()` already existed for the read side (H5) — these tests
pin the write side to the same policy. Observed in production on three real
OpenRouter runs whose responses echoed back the upstream model id
(`qwen/qwen3-8b-04-28` etc.), which is in no alias map.
"""

from __future__ import annotations

from app.colophon import _get_l10n, _render_summary_section
from app.jobs import _build_run_stats

_PRICED = "claude-haiku-4-5-20251001"
# Shape of a real response echo from an OpenRouter run — bare upstream id,
# no alias entry, so normalize_model_name() returns "unknown".
_UNPRICED = "qwen/qwen3-8b-04-28"

_BUCKET = {
    "calls": 20,
    "prompt_tokens": 122_853,
    "completion_tokens": 98_849,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
}


def _state(**over):
    base = {
        "model": _PRICED,
        "mode": "standard",
        "glossary_mode": "",
        "intensity": "",
        "started_at": 1.0,
        "total_chapters": 14,
        "total_translatable_chapters": 14,
        "skipped_chapter_names": [],
    }
    base.update(over)
    return base


# ── _build_run_stats: the write side ────────────────────────────────────────


def test_fully_priced_usage_still_writes_a_float() -> None:
    """Regression guard: the common path must be untouched."""
    stats = _build_run_stats(
        _state(), "translate", usage_by_model={_PRICED: dict(_BUCKET)},
    )
    assert isinstance(stats["cost_usd"], float)
    assert stats["cost_usd"] > 0.0
    assert isinstance(stats["cache_savings_usd"], float)


def test_unpriced_bucket_writes_none() -> None:
    stats = _build_run_stats(
        _state(model=f"openrouter/{_UNPRICED}"), "translate",
        usage_by_model={_UNPRICED: dict(_BUCKET)},
    )
    assert stats["cost_usd"] is None
    assert stats["cache_savings_usd"] is None
    # The token tally itself is measured, not priced — it must survive.
    assert stats["usage_by_model"][_UNPRICED]["prompt_tokens"] == 122_853


def test_mixed_priced_and_unpriced_writes_none() -> None:
    """A priced glossary model alongside an unpriced translate model still
    has no honest total — a partial sum would understate real spend."""
    stats = _build_run_stats(
        _state(), "translate",
        usage_by_model={_PRICED: dict(_BUCKET), _UNPRICED: dict(_BUCKET)},
    )
    assert stats["cost_usd"] is None


def test_absent_usage_preserves_zero() -> None:
    """No usage at all is a real $0.00 (nothing was spent), not an unknown.
    has_unpriced_usage({}) is False, so this arm must be unchanged."""
    for usage in ({}, None):
        stats = _build_run_stats(_state(), "translate", usage_by_model=usage)
        assert stats["cost_usd"] == 0.0
        assert stats["cache_savings_usd"] == 0.0


def test_unpriced_bucket_with_no_tokens_is_not_unknown() -> None:
    """A failed call leaves an unknown bucket with zero tokens — no spend
    happened, so the total is a genuine 0.0, not an unknown."""
    stats = _build_run_stats(
        _state(), "translate",
        usage_by_model={_UNPRICED: {"calls": 1, "prompt_tokens": 0,
                                    "completion_tokens": 0}},
    )
    assert stats["cost_usd"] == 0.0


# ── colophon: the render side ───────────────────────────────────────────────


def _stats_for_colophon(cost_usd, *, model=_PRICED, bucket_key=_PRICED):
    return {
        "kind": "translate",
        "model": model,
        "model_label": "Claude Haiku 4.5",
        "started_at": 1.0, "finished_at": 100.0,
        "total_chapters": 14, "translatable_chapters": 14,
        "skipped_chapters": [],
        "usage_by_model": {bucket_key: dict(
            _BUCKET, cache_read_input_tokens=5_000,
        )},
        "cost_usd": cost_usd,
        "cache_savings_usd": None if cost_usd is None else 0.42,
    }


def test_colophon_omits_cost_row_when_unpriced() -> None:
    html = _render_summary_section(
        _stats_for_colophon(None, model=f"openrouter/{_UNPRICED}",
                            bucket_key=_UNPRICED),
        None, _get_l10n("English"),
    )
    assert "Cost:" not in html
    assert "$0.00" not in html
    # Measured facts still render: tokens and the cache read/written line.
    assert "Tokens:" in html
    # Non-breaking space — the formatter groups digits with \xa0.
    assert "122\xa0853" in html
    assert "Cache:" in html
    # ...but not the priced parenthetical inside it.
    assert "saved" not in html


def test_colophon_still_renders_cost_row_when_priced() -> None:
    """Regression guard for the same render path."""
    html = _render_summary_section(
        _stats_for_colophon(0.62), None, _get_l10n("English"),
    )
    assert "Cost:" in html
    assert "$0.62" in html
    assert "saved" in html


def test_colophon_omission_holds_across_locales() -> None:
    """The row is dropped structurally, not by string match, so every one of
    the 43 locales behaves the same. Spot-check four scripts, including two
    whose punctuation is not ASCII (Japanese uses a fullwidth colon, French a
    narrow space before it) — a fix that keyed off ":" would miss them."""
    for language, cost_label in (
        ("Swedish", "Kostnad:"),
        ("German", "Kosten:"),
        ("Japanese", "費用："),
        ("French", "Coût :"),
    ):
        l10n = _get_l10n(language)
        # Guard the fixture itself: a wrong label would make the assert vacuous.
        assert l10n["cost"] == cost_label, f"{language} label drifted"

        unpriced = _render_summary_section(
            _stats_for_colophon(None, model=f"openrouter/{_UNPRICED}",
                                bucket_key=_UNPRICED),
            None, l10n,
        )
        priced = _render_summary_section(
            _stats_for_colophon(0.62), None, l10n,
        )
        assert cost_label not in unpriced, f"{language} rendered a cost row"
        assert cost_label in priced, f"{language} lost its cost row"
        # The section itself must survive — only the one row goes.
        assert unpriced.strip(), f"{language} rendered an empty section"


def test_colophon_missing_key_still_treated_as_zero() -> None:
    """Back-compat: a pre-cost-tracking record has NO cost_usd key at all.
    That must keep contributing 0.0 and keep rendering, unlike an explicit
    None — otherwise the fix would silently blank old books' colophons."""
    stats = _stats_for_colophon(0.0)
    del stats["cost_usd"]
    del stats["cache_savings_usd"]
    html = _render_summary_section(stats, None, _get_l10n("English"))
    assert "Cost:" in html
    assert "$0.00" in html
