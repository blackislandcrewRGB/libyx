"""The library search box may not re-render the shelf on every keystroke.

`applyLibraryControls` rebuilds the whole shelf synchronously. Measured on the
real 107-entry `list_library` payload, replayed through the built bundle: 6 ms
at 4 books, 104 ms at 115, 449 ms at 400, 1055 ms at 1000 — about 1.05 ms per
book once past a hundred. Wired straight to `input`, that is the cost of every
character typed, and a 400-book shelf answered the keyboard at roughly four
frames a second. The comment at the wiring site called that shape "affordable";
nobody had measured it.

So the search box goes through a trailing debounce and the shelf renders once,
when the typing stops. This test pins the three things that make that true and
would each fail silently:

  1. `input` is bound to the DEBOUNCED function. Rebinding it to
     `applyLibraryControls` restores the per-keystroke cost and changes nothing
     visible on a small shelf — the only symptom is on a library nobody
     developing the app has.
  2. The debounce is TRAILING: it clears a pending timer and schedules a new
     one that calls `applyLibraryControls`. A leading-edge variant renders the
     first character and drops the rest, leaving a shelf that shows a filter
     the box does not say — which reads as missing books, not as lag.
  3. It coalesces on `setTimeout`, never `requestAnimationFrame`. D-514
     measured rAF firing ZERO times in this webview family (and
     `_libScheduleSweep` is built on a timer for exactly that reason), so a
     debounce on rAF would not render late — it would never render at all.

And one thing that must NOT change: the chips and the sort select each fire
once per click. Debouncing those would add 140 ms of lag to a single
interaction for no burst to coalesce, so they keep calling
`applyLibraryControls` directly.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN_TS = ROOT / "src" / "main.ts"

DEBOUNCED = "applyLibraryControlsDebounced"


def _src() -> str:
    return MAIN_TS.read_text(encoding="utf-8")


def _listener_target(element_id: str, event: str, src: str) -> str:
    """The handler `element_id` passes to addEventListener for `event`."""
    m = re.search(
        r'getElementById\("' + re.escape(element_id) + r'"\)\s*'
        r'\??\.addEventListener\("' + re.escape(event) + r'",\s*([^)]+)\)',
        src,
    )
    assert m, f'no addEventListener("{event}") found for #{element_id}'
    return m.group(1).strip()


def test_search_input_goes_through_the_debounce() -> None:
    assert _listener_target("library-search", "input", _src()) == DEBOUNCED


def test_the_debounce_is_trailing_and_calls_the_real_render() -> None:
    src = _src()
    m = re.search(
        r"function " + DEBOUNCED + r"\(\): void \{(.*?)\n\}", src, re.S,
    )
    assert m, f"{DEBOUNCED} not found"
    body = m.group(1)
    # Trailing: an in-flight timer is cancelled before a new one is scheduled.
    assert "clearTimeout" in body, "debounce does not cancel the pending timer"
    assert "setTimeout" in body, "debounce does not schedule a trailing render"
    assert body.index("clearTimeout") < body.index("setTimeout"), (
        "the new timer is scheduled before the old one is cancelled — that is "
        "a throttle with a leak, not a debounce"
    )
    # …and what it eventually runs is the real render, not a partial one.
    assert "applyLibraryControls()" in body


def test_the_debounce_does_not_ride_on_requestanimationframe() -> None:
    """D-514: rAF fires zero times in this webview. A rAF debounce renders never."""
    src = _src()
    m = re.search(
        r"function " + DEBOUNCED + r"\(\): void \{(.*?)\n\}", src, re.S,
    )
    assert m
    assert "requestAnimationFrame" not in m.group(1)


def test_single_click_controls_stay_immediate() -> None:
    """One click is not a burst; debouncing it would only add lag."""
    src = _src()
    assert _listener_target("library-sort", "change", src) == "applyLibraryControls"
    # The status chips are built in renderLibraryChips and call the render
    # directly from their own click handler.
    chips = re.search(r"function renderLibraryChips\(\): void \{(.*?)\n\}", src, re.S)
    assert chips
    assert "applyLibraryControls();" in chips.group(1)
    assert DEBOUNCED not in chips.group(1)
