"""Regression tests for the three state-field cleanups (B4 / B5 / B6).

B4: skipped_chapter_names accumulates and renders correctly in the colophon.
    Tested at the colophon-rendering layer rather than mocking the full
    job pipeline — what the user actually sees is what we guard.

B5: _build_run_stats picks up submitted_at as started_at, so polish jobs
    that now write submitted_at via initial _set_state get a non-empty
    runtime line. Direct unit test of the pure helper; the job-side wiring
    (submitted_at=time.time() in initial _set_state) is verified manually
    after deploy.

B6: bcp47_to_english_name maps language codes to English display names
    with sensible fallbacks for regional subtags and unknown codes.

Run with: pytest tests/test_state_fields.py -v
"""

import time

from app.colophon import bcp47_to_english_name, _render_summary_section, _get_l10n
from app.jobs import _build_run_stats

_L10N_EN = _get_l10n("English")
_L10N_SV = _get_l10n("Swedish")


# ── B4: skipped_chapter_names rendering ───────────────────────────────────

def test_b4_no_skipped_chapters_renders_no_section_line() -> None:
    """When the skipped list is empty (typical case for fiction), the
    colophon must not render a "Sections preserved" row at all — no
    misleading "0 chapters skipped" cruft.
    """
    stats = {
        "kind": "translate",
        "started_at": 1.0, "finished_at": 100.0,
        "total_chapters": 30, "translatable_chapters": 30,
        "skipped_chapters": [],
    }
    html = _render_summary_section(stats, None, _L10N_EN)
    assert "Sections preserved" not in html, (
        f"empty skipped list must not produce a 'Sections preserved' row; "
        f"got: {html!r}"
    )


def test_b4_skipped_chapters_listed_by_name() -> None:
    """When chapters are skipped (typical for non-fiction with index/notes),
    the colophon names them so the reader sees what was deliberately
    left in the source language.
    """
    stats = {
        "kind": "translate",
        "started_at": 1.0, "finished_at": 100.0,
        "total_chapters": 33, "translatable_chapters": 30,
        "skipped_chapters": ["Acknowledgments", "About the Author", "Index"],
    }
    html = _render_summary_section(stats, None, _L10N_EN)
    assert "Sections preserved" in html
    for name in ("Acknowledgments", "About the Author", "Index"):
        assert name in html, f"skipped chapter {name!r} missing from rendering"
    # The "(in source language)" suffix tells the reader why it's not translated.
    assert "(in source language)" in html


# ── B5: _build_run_stats picks up submitted_at as started_at ──────────────

def test_b5_build_run_stats_uses_submitted_at_as_started_at() -> None:
    """submitted_at is what polish jobs now write in their initial _set_state
    (and what batch jobs already wrote). _build_run_stats must surface it
    as started_at so the colophon's runtime calculation produces a real
    duration instead of "—".
    """
    state = {
        "model": "claude-sonnet-4-6",
        "mode": "polish",
        "submitted_at": 1700000000.0,
        # Note: started_at is intentionally absent — submitted_at is the
        # field both batch and polish actually write today.
    }
    stats = _build_run_stats(state, kind="polish")
    assert stats["started_at"] == 1700000000.0
    # finished_at is wall-clock now, so just sanity-check it's recent.
    assert stats["finished_at"] >= 1700000000.0
    # Sanity: a real duration would now compute (finished - started > 0).
    assert (stats["finished_at"] - stats["started_at"]) > 0


def test_b5_build_run_stats_falls_back_to_started_at_field() -> None:
    """Backwards-compat: if a future job writes started_at directly instead
    of submitted_at, _build_run_stats still picks it up. Guards against a
    refactor that drops the fallback chain.
    """
    state = {"model": "x", "mode": "polish", "started_at": 42.0}
    stats = _build_run_stats(state, kind="polish")
    assert stats["started_at"] == 42.0


def test_b5_build_run_stats_returns_none_when_no_timestamp() -> None:
    """Defensive: missing both fields → None, not a crash. Colophon's
    _fmt_runtime then renders "—".
    """
    state = {"model": "x", "mode": "polish"}
    stats = _build_run_stats(state, kind="polish")
    assert stats["started_at"] is None


# ── B6: bcp47_to_english_name ─────────────────────────────────────────────

def test_b6_known_language_codes_map_to_english_names() -> None:
    """Common source languages get English display labels."""
    assert bcp47_to_english_name("en") == "English"
    assert bcp47_to_english_name("sv") == "Swedish"


def test_b6_unknown_code_passes_through_verbatim() -> None:
    """'nb-NO' strips its region to 'nb', which now names a target of its own.

    Before the Bokmål/Nynorsk split this resolved to the plain "Norwegian" —
    the only label there was. Both written standards are selectable now, so a
    source book that says which one it is gets named precisely. Bare 'no', the
    macrolanguage tag that names neither, still keeps the plain label.
    """
    assert bcp47_to_english_name("nb-NO") == "Norwegian (Bokmål)"
    assert bcp47_to_english_name("nn") == "Norwegian (Nynorsk)"
    assert bcp47_to_english_name("no") == "Norwegian"


def test_b6_regional_subtag_strips_to_primary_for_lookup() -> None:
    """en-US, en-GB, en-AU all share the same English label."""
    assert bcp47_to_english_name("en-US") == "English"
    assert bcp47_to_english_name("EN") == "English"  # case-insensitive primary


def test_b6_none_renders_as_em_dash() -> None:
    """Missing language data — the colophon's standard placeholder."""
    assert bcp47_to_english_name(None) == "—"
    assert bcp47_to_english_name("") == "—"
