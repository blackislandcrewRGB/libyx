"""A book's untranslated-block count must reach disk for BOTH run modes.

`count_untranslated_blocks` had exactly one call site — inside
`finalize_batch_job` — writing to `batch_state`. A realtime run creates no batch
row, so its gaps were invisible to every surface in the app: the Library chip
derives from that row, and nothing else ever read the count.

Recording it in `production_summary.json` covers both modes with one code path
and lands it in the file the Library scan and the Details panel already read.
"""

from __future__ import annotations

import json

from app.jobs import _save_production_summary
from app.storage import BookPaths, safe_id

_STAMPED = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    '<p>översatt stycke</p>'
    '<p data-epyx-untranslated="true" data-epyx-block-id="3">'
    '<!-- EPYX-UNTRANSLATED-3 -->still in English</p>'
    '</body></html>'
)
_CLEAN = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    '<p>översatt stycke</p></body></html>'
)
# A stamp on a scene break. count_untranslated_blocks excludes it on purpose —
# there is nothing to translate, and counting it would make a finished book
# show gaps forever (D-164).
_STAMPED_PUNCTUATION = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    '<p data-epyx-untranslated="true" data-epyx-block-id="0">'
    '<!-- EPYX-UNTRANSLATED-0 -->…</p></body></html>'
)


def _book(tmp_path, chapters: dict[str, str]) -> BookPaths:
    paths = BookPaths(epub_id="gapbook", root=tmp_path / "gapbook")
    paths.chapters.mkdir(parents=True, exist_ok=True)
    for name, xhtml in chapters.items():
        (paths.chapters / f"{safe_id(name)}.xhtml").write_text(xhtml, encoding="utf-8")
    return paths


def _saved(paths) -> dict:
    return json.loads(paths.production_summary.read_text(encoding="utf-8"))


def _stats(**over) -> dict:
    base = {
        "kind": "translate", "model": "claude-sonnet-4-6", "mode": "standard",
        "usage_by_model": {"claude-sonnet-4-6": {"calls": 3, "prompt_tokens": 10}},
        "cost_usd": 0.5, "total_chapters": 2, "translatable_chapters": 2,
    }
    base.update(over)
    return base


def test_realtime_summary_records_the_gap_count(tmp_path) -> None:
    """The case that had nowhere to go before: no batch row, so no count."""
    paths = _book(tmp_path, {"ch1": _STAMPED, "ch2": _CLEAN})
    _save_production_summary(paths, _stats())
    assert _saved(paths)["untranslated_blocks"] == 1


def test_clean_book_records_zero(tmp_path) -> None:
    """0 is a real observation — "we looked and found none" — and must be
    distinguishable from the null a pre-field summary carries."""
    paths = _book(tmp_path, {"ch1": _CLEAN, "ch2": _CLEAN})
    _save_production_summary(paths, _stats())
    assert _saved(paths)["untranslated_blocks"] == 0


def test_punctuation_only_stamps_are_not_counted(tmp_path) -> None:
    """Scene-break stamps carry the marker but hold nothing translatable.
    Counting them would show permanent phantom gaps — measured on a real book
    where 133 of 138 stamps were ellipses."""
    paths = _book(tmp_path, {"ch1": _STAMPED_PUNCTUATION, "ch2": _CLEAN})
    _save_production_summary(paths, _stats())
    assert _saved(paths)["untranslated_blocks"] == 0


def test_count_reflects_disk_even_on_a_zero_call_resume(tmp_path) -> None:
    """A resume where every chapter was already on disk fires no LLM call, and
    _preserve_resume_accounting restores the PREVIOUS run's cost figures. The
    gap count is derived from disk, not from this run's usage, so it must be
    recomputed rather than inherited — otherwise a book whose gaps were since
    repaired would keep reporting the old number."""
    paths = _book(tmp_path, {"ch1": _STAMPED, "ch2": _CLEAN})
    _save_production_summary(paths, _stats())
    assert _saved(paths)["untranslated_blocks"] == 1

    # Repair the gap on disk, then re-save with an empty usage snapshot — the
    # shape of a resume that did nothing.
    (paths.chapters / f"{safe_id('ch1')}.xhtml").write_text(_CLEAN, encoding="utf-8")
    _save_production_summary(paths, _stats(usage_by_model={}, cost_usd=0.0))
    saved = _saved(paths)
    assert saved["untranslated_blocks"] == 0
    # ...while the accounting preservation it rides alongside still fired.
    assert saved["cost_usd"] == 0.5


def test_unreadable_chapters_dir_does_not_break_the_save(tmp_path) -> None:
    """Best-effort: a diagnostic count must never cost the user their summary."""
    paths = BookPaths(epub_id="nodir", root=tmp_path / "nodir")
    paths.root.mkdir(parents=True, exist_ok=True)  # chapters/ deliberately absent
    _save_production_summary(paths, _stats())
    assert paths.production_summary.exists()
    assert _saved(paths)["cost_usd"] == 0.5
