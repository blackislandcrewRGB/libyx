"""A realtime run says what it is doing before the first chapter lands.

Between pressing Start and the first progress event the screen carried the word
"Starting…" and nothing else: no elapsed and no spend (both are latched to the
first event on purpose — realtime's clock measures work, and no work has
happened), and a solitary "Done" pill at the top of an empty panel, because the
chapter grid renders its post-boxes before it has any chapters to put in front
of them. That gap lasts as long as chapter one takes on the chosen model, and it
is the moment a reader most wants to know whether their book has left the
machine.

The batch timeline has answered that since it was built — one plain sentence per
station, `grid.blurb.*`. Realtime now reads from the same catalogue.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


def _fn(sig: str) -> str:
    i = TS.index(sig)
    depth, start = 0, TS.index("{", i)
    for k in range(start, len(TS)):
        if TS[k] == "{":
            depth += 1
        elif TS[k] == "}":
            depth -= 1
            if depth == 0:
                return TS[i:k + 1]
    raise AssertionError(f"unbalanced braces after {sig!r}")


def test_the_pre_first_event_window_is_covered() -> None:
    """`null` is the phase during the longest stretch this line is on screen.

    The app renders its own optimistic "Starting…" the moment Start is pressed,
    with no phase at all; the sidecar's first `starting` event arrives later.
    Handling only the named phases left the line blank for exactly the wait it
    exists to explain — which is how it was first shipped, and caught.
    """
    fn = _fn("function realtimePhaseBlurb(")
    head = fn[:fn.index('case "starting"')]
    assert "case null:" in head, \
        "the window before the sidecar's first event has no blurb again"


def test_the_blurb_reuses_the_journey_catalogue() -> None:
    """Not a second set of strings. Two sentences for one phase is how the two
    modes end up describing the same work differently — and the batch wording is
    the one that has been read by users."""
    fn = _fn("function realtimePhaseBlurb(")
    keys = set(re.findall(r't\("(grid\.blurb\.[\w.]+)"\)', fn))
    assert keys, "the realtime blurb no longer reads grid.blurb.*"
    journey = set(re.findall(r't\("(grid\.blurb\.[\w.]+)"\)', _fn("function journeyBlurb(")))
    stray = keys - journey
    assert not stray, \
        f"realtime invented blurb keys the stations do not use: {sorted(stray)}"
    missing = [k for k in keys if k not in EN]
    assert not missing, f"blurb keys missing from en.json: {missing}"


def test_the_preparing_blurb_still_says_nothing_has_been_sent() -> None:
    """The one claim that makes this line worth showing at all. If the station
    wording ever loses it, realtime inherits a sentence that answers a different
    question than the one the reader is asking."""
    assert "Nothing has been sent anywhere yet" in EN["grid.blurb.preparing"], \
        ("grid.blurb.preparing no longer states that nothing has been sent — "
         "the realtime start screen leans on that clause")


def test_the_blurb_yields_once_there_is_something_better() -> None:
    """A batch run has the journey, whose stations carry their own; a realtime
    run with chapters has the grid and its counts."""
    fn = _fn("function renderPhaseBlurb(")
    assert "currentJobIsBatch" in fn, "the batch journey would get a second blurb"
    assert "gridChapters.length > 0" in fn, \
        "the blurb outlives the first chapter and competes with the grid"


def test_the_grid_hides_until_it_has_chapters() -> None:
    """Otherwise the post-boxes render alone, and the only thing on a
    just-started run's panel is a pill reading "Done"."""
    fn = _fn("function renderChapterGrid(")
    assert "gridShowChapters && gridChapters.length === 0" in fn, \
        "a realtime run with no chapters yet draws a solitary Done pill again"
    # And it must come back: hiding without a matching un-hide is the bug one
    # step later, on the first event that carries a chapter count.
    assert "gridElement.hidden = false;" in fn, \
        "the grid is hidden with nothing to show it again"
