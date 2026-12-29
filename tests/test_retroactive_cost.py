"""Retroactive cost rendering — colophon `Sammanfattning` block + the
`compute_cache_savings_usd` helper.

These tests cover the view-side of B1+B2+B3:
  - colophon rendering of cost / token-breakdown / cache-savings rows
  - graceful fallback when usage_by_model is missing (old jobs)
  - multi-model breakdown for polish runs that combine Haiku + Mistral
  - cache-savings formula correctness

The Files & Jobs cost-row rendering is verified manually (template-only
change; no logic that benefits from a unit test that would essentially
re-render the same template). compute_cost_usd itself is covered in
tests/test_pricing.py.
"""

from __future__ import annotations

from app.colophon import _render_summary_section, _get_l10n

_L10N = _get_l10n("English")
from app.pricing import compute_cache_savings_usd


# ── 1. compute_cache_savings_usd — net savings formula ──────────────────────


def test_cache_savings_positive_when_reads_dominate() -> None:
    """A typical batch run with lots of cache hits and modest creation
    saves real money. Sonnet 4.6: input $3, write 1h $6.00, read $0.30.

    1M cache_read     × ($3.00 − $0.30) = $2.70  saved
    100k cache_create × ($3.00 − $6.00) = −$0.30  lost  (1h TTL overhead)
                                          ──────────
                                          $2.40   net
    """
    usage = {
        "claude-sonnet-4-6": {
            "cache_read_input_tokens": 1_000_000,
            "cache_creation_input_tokens": 100_000,
        },
    }
    expected_usd = 2.40
    actual = compute_cache_savings_usd(usage)
    assert abs(actual - expected_usd) < 1e-6


def test_cache_savings_negative_when_only_writes() -> None:
    """A one-shot batch that paid creation but never re-read paid MORE
    than it would have without caching. Negative savings is real and the
    helper must return it as such — the colophon caller decides whether
    to render the parenthetical (it doesn't, when net ≤ 0).

    Epyx uses ttl="1h" (2× input rate = $6.00/Mtok for Sonnet), so the
    overhead per write is ($3 − $6) = −$3/Mtok, not the 5m ($3 − $3.75).
    """
    usage = {
        "claude-sonnet-4-6": {
            "cache_creation_input_tokens": 200_000,
            # cache_read = 0
        },
    }
    # 200k × ($3 − $6.00) = −$0.60  (1h rate)
    expected_usd = -0.60
    actual = compute_cache_savings_usd(usage)
    assert abs(actual - expected_usd) < 1e-6
    assert actual < 0


def test_mistral_cache_savings_uses_10_percent_rate() -> None:
    """Mistral Large 4 auto-caches at 10% of input ($0.07/M vs $0.70/M).
    The savings on a cache hit is the difference between the would-be
    full-input cost and the actual cache_read cost.

      1M cache_read × ($0.70 − $0.07) = $0.63 saved

    Mistral has no explicit cache-write directive (cache_creation_per_mtok = 0),
    so cache_creation_input_tokens isn't populated by Mistral responses.
    """
    usage = {
        "mistral/mistral-large-latest": {
            "cache_read_input_tokens": 1_000_000,
            # cache_creation_input_tokens absent — Mistral never reports it
        },
    }
    expected_usd = 0.63
    actual = compute_cache_savings_usd(usage)
    assert abs(actual - expected_usd) < 1e-6


# ── 2. Colophon rendering — cost rows present when usage_by_model populated ─


def _make_stats(
    *,
    kind: str = "translate",
    model: str = "claude-haiku-4-5-20251001",
    model_label: str = "Claude Haiku 4.5",
    usage_by_model: dict | None = None,
    cost_usd: float = 0.0,
    cache_savings_usd: float = 0.0,
) -> dict:
    """Minimal stats dict matching what _build_run_stats produces."""
    return {
        "kind": kind,
        "model": model,
        "model_label": model_label,
        "started_at": 1.0, "finished_at": 100.0,
        "total_chapters": 20, "translatable_chapters": 20,
        "skipped_chapters": [],
        "usage_by_model": usage_by_model or {},
        "cost_usd": cost_usd,
        "cache_savings_usd": cache_savings_usd,
    }


def test_colophon_renders_cost_and_tokens_for_single_model_run() -> None:
    """A translate-only run with one model produces:
        Cost: 0.62 €
        Tokens: 87 225 in / 82 640 out
    plus the existing runtime / chapter rows.
    """
    stats = _make_stats(
        usage_by_model={
            "claude-haiku-4-5-20251001": {
                "calls": 5,
                "prompt_tokens": 87_225,
                "completion_tokens": 82_640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
        cost_usd=0.62,
    )
    html = _render_summary_section(stats, None, _L10N)
    assert "Cost:" in html
    assert "$0.62" in html
    assert "Tokens:" in html
    # Non-breaking space — the helper inserts \xa0 between digit groups.
    assert "87 225" in html
    assert "82 640" in html
    assert " in / " in html and " out" in html


def test_colophon_omits_cost_section_when_usage_by_model_missing() -> None:
    """Backwards-compatibility for jobs from before B1+B2: usage_by_model
    not present in stats → no cost rows, no token rows, no crash. The
    rest of the section (runtime, chapter counts) renders as before.
    """
    stats = _make_stats(usage_by_model={}, cost_usd=0.0)
    # Drop the field entirely to mimic an old production_summary.json.
    del stats["usage_by_model"]
    del stats["cost_usd"]
    del stats["cache_savings_usd"]
    html = _render_summary_section(stats, None, _L10N)
    assert "Cost:" not in html
    assert "Tokens" not in html
    # Existing runtime + chapter rows still render.
    assert "Total runtime" in html
    assert "Chapters translated" in html


def test_colophon_omits_cost_section_when_usage_dict_is_empty() -> None:
    """Same backward-compat path, but usage_by_model is present-but-empty.
    Nothing was tracked → no rows. Distinguishes "data missing" from
    "data zero" — both render the same way (omit).
    """
    stats = _make_stats(usage_by_model={}, cost_usd=0.0)
    html = _render_summary_section(stats, None, _L10N)
    assert "Cost:" not in html
    assert "Tokens" not in html


def test_colophon_multi_model_breaks_down_per_model() -> None:
    """Polish runs that mix Haiku (glossary) + Mistral (chapters) get one
    Tokens row per model so the colophon shows where the spend went.
    Single-line "Kostnad" stays as the total.
    """
    polish_stats = _make_stats(
        kind="polish",
        model="mistral/mistral-large-latest",
        model_label="Mistral Large",
        usage_by_model={
            "claude-haiku-4-5-20251001": {
                "prompt_tokens": 103_035,
                "completion_tokens": 3_176,
            },
            "mistral/mistral-large-latest": {
                "prompt_tokens": 1_139,
                "completion_tokens": 56,
            },
        },
        cost_usd=1.34,
    )
    # Translate stats from a previous run, with its own model_label so
    # _model_label_for_id can resolve "claude-haiku-4-5-20251001" cleanly.
    translate_stats = _make_stats(
        kind="translate",
        model="claude-haiku-4-5-20251001",
        model_label="Claude Haiku 4.5",
        usage_by_model={},  # already counted above; keep this empty so
                            # the test asserts only on polish_stats' usage
        cost_usd=0.0,
    )
    html = _render_summary_section(translate_stats, polish_stats, _L10N)
    # One total cost line.
    assert "Cost:" in html
    assert "1.34" in html
    # Per-model rows present.
    assert "Tokens (Claude Haiku 4.5)" in html
    assert "Tokens (Mistral Large)" in html
    # Token counts rendered with NBSP thousand separator.
    assert "103 035" in html  # Haiku prompt
    assert "1 139" in html    # Mistral prompt


def test_colophon_renders_cache_row_with_savings_when_positive() -> None:
    """A run that exercised Anthropic 5-min caching shows the cache-row
    plus the "(0.30 € sparat)" parenthetical when net savings ≥ 0.01 €.
    """
    stats = _make_stats(
        usage_by_model={
            "claude-sonnet-4-6": {
                "prompt_tokens": 1_000,
                "completion_tokens": 500,
                "cache_creation_input_tokens": 8_000,
                "cache_read_input_tokens": 80_000,
            },
        },
        cost_usd=0.62,
        cache_savings_usd=0.30,
    )
    html = _render_summary_section(stats, None, _L10N)
    assert "Cache:" in html
    assert "80 000" in html  # cache_read count
    assert "8 000" in html   # cache_creation count
    assert "read" in html and "written" in html
    assert "0.30" in html
    assert "saved" in html


def test_colophon_omits_savings_parenthetical_when_savings_below_threshold() -> None:
    """Tiny jobs round savings to ~0.00 €. Rendering "(0.00 € sparat)"
    looks broken, so the parenthetical is suppressed when savings < 0.01 €.
    The cache row itself still renders — the cache activity is a real
    fact even if the savings were negligible.
    """
    stats = _make_stats(
        usage_by_model={
            "claude-sonnet-4-6": {
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 200,
            },
        },
        cost_usd=0.001,
        cache_savings_usd=0.0001,  # well below 0.01 €
    )
    html = _render_summary_section(stats, None, _L10N)
    assert "Cache:" in html
    assert "saved" not in html, (
        "below-threshold savings must not render the parenthetical — "
        "the colophon would show '(0.00 € sparat)' which looks like a bug"
    )


def test_colophon_omits_savings_parenthetical_when_savings_negative() -> None:
    """A one-shot batch that paid for cache creation but never read it
    has negative net savings. Don't render "(-0.05 € sparat)" — that's
    confusing UX. The cache row still appears (creation happened) but
    without the savings tag.
    """
    stats = _make_stats(
        usage_by_model={
            "claude-sonnet-4-6": {
                "cache_creation_input_tokens": 50_000,
                # cache_read = 0
            },
        },
        cost_usd=0.50,
        cache_savings_usd=-0.04,  # paid 1.25× input; never re-read
    )
    html = _render_summary_section(stats, None, _L10N)
    assert "Cache:" in html
    assert "saved" not in html
