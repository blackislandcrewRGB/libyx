"""The preflight has to notice if Batch and Realtime stop agreeing.

`assess_unreachable_prose` asks one question — does the REALTIME selector find
any block in this chapter — and a book could pass it while the BATCH extractor
reached almost none of it. That was true of Umbra, whose markup nests `<p>`
inside `<p>`: realtime reached 100 %, batch 0 %, and nothing warned.

Both halves of that gap are now closed in the extractor itself
(`tests/test_batch_extractor_coverage.py`), and with them the divergence: over
the 1 000-book library every single book now measures 1.000. So
`batch_reachable_ratio` is no longer a live alarm — it is the guard that says
so if the two definitions ever drift apart again, which is why the drift is
simulated below rather than found in a real book.

docs/STRANDED_TEXT_INVESTIGATION.md.
"""

from __future__ import annotations

import pytest

import app.batch_marker as batch_marker
from app.translatability import (
    _BATCH_REACH_RED_RATIO,
    _BATCH_REACH_WARN_RATIO,
    _scan_translatable_content,
)

SEVERITY_RED = "red"
SEVERITY_YELLOW = "yellow"

PROSE = ("The kitchen smelled of coffee and the radio was talking to nobody. "
         "She read the same paragraph four times without taking any of it in. ")


def doc(body: str) -> tuple[str, str, bytes]:
    xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head>'
        f"<body>{body}</body></html>"
    )
    return ("c1", "c1.xhtml", xhtml.encode("utf-8"))


def ratio(body: str, **kw) -> float:
    return _scan_translatable_content([doc(body)], **{"skipped": set(), **kw}).batch_reachable_ratio


# ── the shapes that used to diverge, and no longer do ────────────────────────

def test_ordinary_paragraphs_agree():
    assert ratio(f"<p>{PROSE * 3}</p>" * 4) == 1.0


def test_the_ubik_shape_now_agrees():
    # An outer <p> holding an empty inner <p>. Batch used to reject the outer
    # one for having a translatable descendant and reach nothing at all.
    assert ratio(f'<p><span>{PROSE * 3}</span><span><p/></span></p>' * 4) == 1.0


def test_aside_and_figcaption_now_agree():
    assert ratio(f"<p>{PROSE * 8}</p><aside>{PROSE}</aside>"
                 f"<figcaption>{PROSE}</figcaption>") == 1.0


def test_a_cell_wrapping_a_div_is_not_counted_twice():
    # The realtime selector matches `td[not(.//p)]` AND the `<div>` inside it,
    # so a naive sum counts that text twice and reports batch as losing half the
    # book. Measured before the de-nesting filter: The Eternal Braid inflated
    # 1.99x and read as 0.499 — a false alarm, not a finding.
    assert ratio(f"<table><tr><td>{PROSE * 2}<div>{PROSE}</div></td></tr></table>") == 1.0


# ── the guard itself ─────────────────────────────────────────────────────────

def test_drift_between_the_two_definitions_is_caught(monkeypatch):
    # Simulated, because no book in the library produces divergence any more.
    # This used to drop `aside` from the batch tag set — but since D-563 a tag
    # that is not a leaf is a container whose text gets wrapped as a stranded
    # run, so dropping a tag strands nothing and the ratio stays 1.0. Take the
    # blocks away from the batch side outright instead.
    find_leaves = batch_marker._find_leaves
    monkeypatch.setattr(
        batch_marker, "_find_leaves",
        lambda root: [el for el in find_leaves(root)
                      if el.tag.split("}")[-1] != "aside"],
    )
    r = ratio(f"<p>{PROSE * 8}</p><aside>{PROSE * 3}</aside>")
    assert r < _BATCH_REACH_WARN_RATIO


def test_empty_book_does_not_divide_by_zero():
    assert ratio("<p>   </p>") == 1.0


def test_skipped_chapters_are_not_counted():
    docs = [doc(f"<p>{PROSE * 3}</p>"), doc(f"<p>{PROSE}</p>")]
    assert _scan_translatable_content(docs, skipped={1}).batch_reachable_ratio == 1.0


@pytest.mark.parametrize(
    "value,expected",
    [(0.0, SEVERITY_RED), (0.2, SEVERITY_RED), (0.6, SEVERITY_YELLOW),
     (0.94, SEVERITY_YELLOW)],
)
def test_signal_severity_follows_the_thresholds(value, expected):
    assert (SEVERITY_RED if value < _BATCH_REACH_RED_RATIO else SEVERITY_YELLOW) == expected


def test_thresholds_are_where_a_reader_would_care():
    # Not corpus-derived any more, and the comment in the module says so: with
    # the extractor fixed nothing in 1 000 books falls below 1.0, so these mark
    # where a *future* divergence would start mattering to someone paying for a
    # run — degraded at 5 %, not worth running at all below half.
    assert _BATCH_REACH_WARN_RATIO == 0.95
    assert _BATCH_REACH_RED_RATIO == 0.50
