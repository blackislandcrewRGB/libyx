"""The Library has to hold at three hundred books, and these are the four
mechanisms that make that true rather than the layout that makes it look true.

None of them is visible in a screenshot of twelve books, which is why each is
pinned here:

  * **Jackets are fetched when they come near the screen, not when they are
    drawn.** Every cover is one IPC round trip that reads a file and base64s it;
    the whole shelf asked at once, which on the reference library is 98 files
    and 31 MB the moment the tab opens.
  * **The sweep does not trust the scroll event.** Measured through the dev
    harness, `window.scrollY` moved from 0 to 15000 while listeners on
    `window`, `document` and `body` counted zero scroll events between them.
    That is the third signal this webview family has failed to deliver to a
    lazy loader (D-514: `IntersectionObserver` fires no callbacks at all,
    `requestAnimationFrame` never fires). So the position is polled.
  * **The shelf and the row read one status.** A shelf that disagreed with the
    row about a book's state would be worse than the silent shelf it replaced.
  * **The shelf's row height is arithmetic, not a guess.** The board is a
    repeating gradient on a fixed grid row, so a taller card silently draws
    itself over the board it is standing on.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
STYLES = (REPO / "src/styles.css").read_text(encoding="utf-8")


def _fn_body(src: str, header: str) -> str:
    """Body of a `function name(` declaration, by brace matching."""
    start = src.index(header)
    i = re.search(r"\{[ \t]*\r?\n", src[start:]).start() + start
    depth, j = 0, i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return src[i:j]


def _rule(selector: str) -> str:
    """The declaration block of a rule whose selector STARTS a line.

    Anchored, because a bare `index()` finds `.library-sheet.is-loading
    .library-shelf-grid` before the rule that actually sizes the shelf — and
    then reports that the shelf has lost a property it never had."""
    m = re.search(r"^" + re.escape(selector) + r"\s*\{", STYLES, re.M)
    assert m, f"no rule for {selector}"
    return STYLES[m.start():STYLES.index("}", m.start())]


# ── the jackets ─────────────────────────────────────────────────────────────

def test_a_drawn_jacket_does_not_fetch_itself():
    """`_libCover` runs once per row per render, and a render runs on every
    keystroke in the search box. Fetching from inside it is what made a 113-book
    shelf fire 113 round trips per character typed (D-516 fixed that with a
    cache); fetching all three hundred on the first paint is the half the cache
    could not fix."""
    body = _fn_body(MAIN_TS, "function _libCover(")
    assert 'invoke<string | null>("get_book_cover"' not in body, (
        "the jacket asks for its cover while it is being drawn, instead of "
        "queueing for the sweep"
    )
    assert "_libCoverQueue.push(wrap)" in body, "the jacket is not queued at all"


def test_only_the_pane_asks_at_once():
    """One jacket, always in view: queueing it would only make it late. Every
    other caller takes the default."""
    assert "function _libCover(b: LibraryEntry, cls: string, eager = false)" in MAIN_TS, (
        "the eager path is no longer opt-in, so a caller gets it by accident"
    )
    eager = re.findall(r'_libCover\([^)]*,\s*true\)', MAIN_TS)
    assert len(eager) == 1, f"expected exactly one eager jacket, found {len(eager)}"
    assert '_libCover(b, "lib-cover-pane", true)' in MAIN_TS, \
        "the eager jacket is no longer the pane's"


def test_the_sweep_polls_the_scroll_position():
    """The listener is not enough and that is measured, not assumed — see the
    module docstring. A poll that reads `window.scrollY` cannot be starved by an
    event that never arrives."""
    body = _fn_body(MAIN_TS, "function _libWatchScroll(")
    assert "window.scrollY" in body, \
        "the watcher no longer reads the scroll position for itself"
    assert "setInterval" in body, "the watcher is back to waiting for an event"
    assert "clearInterval" in body and "_libCoverQueue.length === 0" in body, (
        "the watcher never stops — it must end itself when there is nothing "
        "left queued, or it runs for the life of the app"
    )


def test_the_sweep_reads_the_cache_where_the_node_is_real():
    """Queueing a cached jacket looks like waste and is the fix. At queue time
    the element is attached to nothing, so painting it there is the silent
    no-op D-515 is about; the sweep runs after the rows are in the document."""
    body = _fn_body(MAIN_TS, "function _libSweepCovers(")
    assert "_libCovers.get(b.epub_id)" in body, \
        "the sweep no longer checks the cache before spending a round trip"
    assert "wrap.isConnected" in body, \
        "the sweep paints jackets a later render has already replaced"


# ── one status, three surfaces ──────────────────────────────────────────────

def test_the_row_and_the_shelf_read_one_status():
    for surface in ("function _libStatusChip(", "function _libShelfMark("):
        assert "_libStatusRead(b)" in _fn_body(MAIN_TS, surface), (
            f"{surface} works out a book's state for itself — the row and the "
            "shelf can now disagree about the same book"
        )


def test_the_shelf_never_shows_a_colour_without_a_word():
    """§4: the accent — and by the same rule every state colour — is never the
    only carrier of meaning. The bar and the word are set in one branch so they
    cannot come apart."""
    body = _fn_body(MAIN_TS, "function _libShelfMark(")
    marked = body.index('bar.classList.add("is-marked"')
    word = body.index('word.classList.add("is-marked"')
    text = body.index("word.textContent = read.label")
    early = body.index("return { bar, word }")
    assert early < marked < word < text, (
        "the bar can be marked without the word being written, which leaves a "
        "colour saying something on its own"
    )


def test_the_shelf_is_silent_about_a_book_that_went_fine():
    """A shelf where nine jackets in ten say DONE has told the reader nothing."""
    body = _fn_body(MAIN_TS, "function _libShelfMark(")
    assert 'b.status === "completed" && !b.recoverable' in body, (
        "the shelf marks finished books too, which drowns the marks that matter"
    )


# ── the headings ────────────────────────────────────────────────────────────

def test_every_sort_but_one_has_landmarks():
    """Title A–Z was the order a reader scanning for a name would pick, and the
    only order with no headings at all."""
    body = _fn_body(MAIN_TS, "function _libGroupLabel(")
    assert 'if (sort === "cost") return null;' in body, \
        "the cost sort now groups, or the ungrouped sort is a different one"
    for sort in ('"title"', '"author"'):
        assert f"sort === {sort}" in body, f"the {sort} sort lost its heading"


def test_a_heading_is_computed_from_the_sort_key():
    """D-516's rule, which is why a month heading cannot repeat itself: the
    value grouped on is the value ordered on. The letter comes from the title
    and the name from the author for exactly the same reason."""
    body = _fn_body(MAIN_TS, "function _libGroupLabel(")
    assert "b.title" in body and "b.author" in body and "_libMonthLabel(b)" in body, (
        "a heading is being derived from something other than the sort key"
    )


def test_the_heading_carries_its_count():
    body = _fn_body(MAIN_TS, "function _libGroupHeading(")
    assert "String(count)" in body, "the heading no longer says how big its group is"
    rule = _rule(".library-month")
    assert "position: sticky" in rule, \
        "the heading stopped sticking, so a long group is unnamed while you are in it"
    assert "background: var(--surface)" in rule, (
        "a sticky bar must be opaque (§10.9) — rows will show through it"
    )


# ── the loading convention ──────────────────────────────────────────────────

def test_the_view_says_when_it_is_working():
    """The app's first `aria-busy`. §9.3 recorded that there was no loading
    convention anywhere; this is the one, and it has to end on both paths."""
    body = _fn_body(MAIN_TS, "async function loadLibrary(")
    assert body.count("_libSetLoading(true)") == 1, \
        "the view no longer announces that it is loading"
    assert body.count("_libSetLoading(false)") == 2, (
        "the busy state is cleared on one path only — the error path leaves the "
        "list dimmed and aria-busy forever"
    )


def test_a_reload_keeps_what_it_has():
    """Replacing a true-but-stale list with placeholders is a downgrade dressed
    as feedback."""
    body = _fn_body(MAIN_TS, "function _libSetLoading(")
    assert "if (!on || _libraryBooks.length > 0) return;" in body, (
        "a reload now draws placeholders over rows it could have kept"
    )


def test_the_placeholder_holds_still_under_reduced_motion():
    """§7's rule, and the reset at styles.css:463 cannot reach an animation that
    must be CANCELLED rather than sped up."""
    i = STYLES.index(".library-row.is-placeholder {")
    tail = STYLES[i:i + 3000]
    assert "prefers-reduced-motion" in tail and "animation: none" in tail, (
        "the loading breath keeps breathing for a reader who asked for stillness"
    )


# ── the shelf's arithmetic ──────────────────────────────────────────────────

def test_the_board_stays_under_the_books():
    """The board is a repeating gradient on a fixed grid row, so nothing stops a
    taller card from drawing itself over the shelf it is standing on. The
    numbers below are the card's own, read out of the same stylesheet."""
    grid = _rule(".library-shelf-grid")
    row_h = int(re.search(r"--shelf-row-h:\s*(\d+)px", grid).group(1))
    board_top = row_h - int(re.search(r"calc\(var\(--shelf-row-h\) - (\d+)px\)", grid).group(1))

    jacket = int(re.search(r"height:\s*(\d+)px", _rule(".lib-cover-shelf")).group(1)) \
        if ".lib-cover-shelf {" in STYLES else 122
    bar = int(re.search(r"height:\s*(\d+)px", _rule(".library-book-bar")).group(1))
    cap = _rule(".library-book-title")
    cap_h = int(re.search(r"height:\s*(\d+)px", cap).group(1))
    cap_gap = float(re.search(r"margin-top:\s*([\d.]+)rem", cap).group(1)) * 14
    word = _rule(".library-book-state")
    word_h = int(re.search(r"min-height:\s*(\d+)px", word).group(1))
    word_gap = float(re.search(r"margin-top:\s*([\d.]+)rem", word).group(1)) * 14

    # The word is allowed a second line: "Ready to recover" does not fit on one
    # at 86px, and that is the case this margin exists for.
    tallest = jacket + bar + cap_gap + cap_h + word_gap + word_h * 2
    assert tallest <= board_top, (
        f"a card can reach {tallest:.0f}px and the board starts at {board_top}px — "
        "raise --shelf-row-h or shorten the card"
    )


def test_the_shelf_fills_the_width_it_is_given():
    """Six to a board was a constant, and it left 446 of every 1050px empty on
    the one mode whose reason to exist is density."""
    grid = _rule(".library-shelf-grid")
    assert "auto-fill" in grid, "the shelf is back to a fixed number of books per row"
    assert "const PER_SHELF" not in MAIN_TS, \
        "the TS is chunking the shelf again, which fixes the count to one width"


# ── state is not action ─────────────────────────────────────────────────────

def test_the_pressed_filter_is_not_dressed_as_the_action():
    """§4. The one solid accent fill on this view belongs to the pane's primary
    action; a pressed chip and a pressed view toggle are state."""
    for sel in (".library-chip.is-on", ".library-view-btn.is-on"):
        rule = _rule(sel)
        assert "background: var(--accent-soft)" in rule, (
            f"{sel} is filled with the accent again, which is the treatment the "
            "one real action on the view uses"
        )
    assert "background: var(--accent);" in _rule(".lib-d-btn.is-primary"), \
        "the pane's primary action gave up the accent fill"


def test_a_grade_is_not_a_selection():
    """The same correction `.model-card-stars` took on the Translate view: a
    rating is a judgement, and in the accent it competes with the marks that say
    which row is chosen."""
    rule = _rule(".rating-badge.rating-good")
    assert "var(--accent)" not in rule, \
        "the middle grade is painted in the marking colour again"
