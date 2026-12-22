"""Choose chapters — the skip vocabularies (R1) and the picker chrome (R2-R4).

docs/CHOOSE_CHAPTERS_UX_INVESTIGATION.md. The R1 half is polarity testing: a
skip rule is only as good as the things it DOESN'T catch, and this repo has the
receipts for that — bare "discover" was scanned, caught 22 real chapters of a
Brenson travelogue ("...Rediscovering America"), and was rejected. The hyphenated
form is what shipped, and the rejected one is pinned below so it cannot creep
back.
"""
from __future__ import annotations

import json
import pathlib
import re

from app.epub import (
    _BOILERPLATE_FILENAME_SUBSTRINGS,
    _BOILERPLATE_TITLE_STEMS,
    chapter_is_non_translatable,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src" / "styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _page(title_html: str = "", body: str = "Some prose.") -> bytes:
    return (f"<html><body>{title_html}<p>{body}</p></body></html>").encode()


def _classify(*, toc_title=None, filename=None, body="Some prose."):
    return chapter_is_non_translatable(
        _page(body=body), landmark_type=None, filename=filename,
        toc_title=toc_title, skip_boilerplate=True)


# ── R1a. The stems catch what the scan said they catch ──────────────────────

def test_a_type_less_copyright_page_is_skipped_by_its_title():
    """The reported bug: `copyright-page` is in NON_TRANSLATABLE_EPUB_TYPES, but
    that route needs the publisher to have tagged the page. Untagged, nothing
    looked — and the book's legal text went to the model while the picker's own
    summary claimed the apparatus was being skipped."""
    for title in ("COPYRIGHT", "Copyright", "Copyright Page", "copyright notice",
                  "Copyright Information"):
        skip, reason = _classify(toc_title=title)
        assert skip, f"a page titled {title!r} is still translated"
        assert "copyright" in reason.lower()


def test_publisher_house_ads_are_skipped_by_title():
    for title in ("About the Publisher", "Discover More", "Newsletter", "Back Ad",
                  "An Invitation from the Publisher"):
        skip, _r = _classify(toc_title=title)
        assert skip, f"a page titled {title!r} is still translated"


def test_the_filename_route_works_without_any_title():
    """Load-bearing on its own: the house-ad page in the report that started
    this carries no TOC title AND no heading — the filename is the only thing
    that identifies it."""
    skip, reason = _classify(filename="Text/discover-page_pre.xhtml")
    assert skip, "the house-ad page is still translated"
    assert "discover-page" in reason
    for name in ("Text/copyright.xhtml", "OEBPS/imprint.xhtml",
                 "signup_back.xhtml", "newsletter.xhtml", "backad.xhtml"):
        assert _classify(filename=name)[0], f"{name} is still translated"


# ── R1b. Polarity: what these rules must NEVER catch ────────────────────────

def test_bare_discover_never_comes_back_as_a_filename_rule():
    """The measured near-miss. Bare "discover" matched inside ordinary words —
    41 hits, median 2,161 words, 22 of them real chapters of a Brenson
    travelogue whose own title is "...Rediscovering America". A rule that is
    mostly wrong, not marginally wrong."""
    assert "discover" not in _BOILERPLATE_FILENAME_SUBSTRINGS, \
        "bare 'discover' is back — it eats chapters of any book with " \
        "'discovering' in its title"
    assert "discover-page" in _BOILERPLATE_FILENAME_SUBSTRINGS, \
        "the hyphenated form that actually shipped is gone"


def test_a_real_chapter_of_the_book_that_exposed_it_still_translates():
    """The concrete regression, spelled out rather than described: these are the
    filenames that Brenson EPUB really uses."""
    for name in ("Text/A_walk_in_the_pines_rediscoveri_split_006.html",
                 "Text/A_walk_in_the_pines_rediscoveri_split_019.html"):
        skip, reason = _classify(filename=name, body="We were in the living room.")
        assert not skip, f"{name} would be dropped from the book (reason={reason})"


def test_a_chapter_merely_titled_about_copyright_still_translates():
    """The stems are exact-match-after-normalize for exactly this reason. A book
    ABOUT copyright has chapters, and they are not rights pages."""
    for title in ("The Copyright Wars", "Copyright and Its Discontents",
                  "Chapter 3: Copyright in the Digital Age", "Copyrighting Culture"):
        skip, reason = _classify(toc_title=title, body="A long argument follows.")
        assert not skip, f"a chapter titled {title!r} would be dropped ({reason})"


def test_every_shipped_stem_is_exact_match_only():
    """A substring rule here is the same failure as bare 'discover', one field
    over: 'copyright' as a substring would eat 'The Copyright Wars'."""
    skip, _r = _classify(toc_title="Copyright Wars: A History")
    assert not skip, "the stem list is matching on substrings"


def test_calibre_split_files_stay_exempt_from_the_filename_rules():
    """Calibre's auto-split parts inherit the input stem, so a book whose source
    file was named copyright*.html would lose every chapter."""
    skip, _r = _classify(filename="copyright_history_split_014.html",
                         body="Chapter fourteen begins.")
    assert not skip, "a Calibre split part is being caught by a filename rule"


# ── R2. Both bulk actions, always present ───────────────────────────────────

def _fn(src: str, sig: str) -> str:
    i = src.index(sig)
    depth, j = 0, src.index("{", i)
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError(f"unbalanced braces after {sig!r}")


def test_the_section_header_offers_both_bulk_actions():
    """One relabelling toggle meant the only route to "skip everything" on a
    partly-ticked section was to press "Translate all" FIRST — ticking the rows
    the defaults exist to keep out — and then press again."""
    fn = _fn(TS, "function buildChapterModalBody(")
    assert 'mkBulk("chapterModal.translateAll", true)' in fn
    assert 'mkBulk("chapterModal.skipAll", false)' in fn
    assert "bulkOn" in fn and "bulkOff" in fn


def test_neither_bulk_button_relabels_itself():
    """The relabelling IS the bug: the reader had to work out what a button
    would do from what the section currently looked like."""
    fn = _fn(TS, "function buildChapterModalBody(")
    refresh = fn[fn.index("const refreshBulk"):]
    refresh = refresh[:refresh.index("bulkRefreshers.push")]
    assert "textContent" not in refresh, \
        "the bulk buttons are relabelling themselves again"
    assert "disabled" in refresh, "the no-op state is no longer marked"


def test_a_disabled_bulk_button_is_visibly_dead():
    assert ".csp-bulk:disabled" in CSS, "a disabled bulk button looks clickable"
    assert ".csp-bulk:hover:not(:disabled)" in CSS, \
        "a dead button still lights up under the cursor"


# ── R3. The skipping list admits when it is not the whole list ──────────────

def test_the_skipping_list_states_how_many_it_left_out():
    fn = _fn(TS, "function chapterSelectionSummary(")
    assert "chapterSelection.skippingMore" in fn, \
        "the reason list truncates at three again, silently"
    assert "skipped.size - named.length" in fn, "the remainder is not counted"
    assert "{{count}}" in EN["chapterSelection.skippingMore"]
    assert "{{reasons}}" in EN["chapterSelection.skippingMore"]


def test_the_short_case_does_not_say_plus_zero_more():
    """Three or fewer reasons must read exactly as before — the fix is for the
    truncated case only."""
    fn = _fn(TS, "function chapterSelectionSummary(")
    assert "rest > 0" in fn, "the +N clause is not conditional"
    assert "chapterSelection.skipping" in fn, "the un-truncated wording is gone"


def test_the_fresh_summary_is_built_from_the_catalogue():
    """It used to assemble raw English ("19 of 22", "skipping ...") inline,
    which no i18n sweep could see."""
    fn = _fn(TS, "function chapterSelectionSummary(")
    assert "${sel} of ${chapters.length}" not in fn, \
        "the summary is back to constructing English"
    for key in ("chapterSelection.fresh", "chapterSelection.skipping",
                "chapterSelection.skippingMore"):
        assert key in EN, f"{key} missing from the catalogue"


# ── R4. Every row states its size ───────────────────────────────────────────

def test_skipped_rows_show_their_word_count_too():
    """The size used to be an either/or with the reason pill, which put it on
    exactly the wrong half: a ticked row is already decided, an unticked row is
    the one being weighed."""
    fn = _fn(TS, "function buildChapterModalBody(")
    tail = fn[fn.index("const reason = friendlyReason"):]
    assert "!entry.default_skip && entry.words > 0" not in tail, \
        "the word count is gated on the row being included again"
    assert "if (entry.words > 0)" in tail, "the word count lost its own gate"


def test_the_word_count_is_a_catalogue_string():
    """It was `${n.toLocaleString()} words` — an English literal in a 42-language
    app."""
    fn = _fn(TS, "function buildChapterModalBody(")
    assert "} words`" not in fn, "the word count is a hardcoded English literal"
    assert 't("chapterModal.words"' in fn
    assert "{{count}}" in EN["chapterModal.words"]


def test_zero_word_rows_stay_bare():
    """Cover plates and image dividers have no size worth stating."""
    fn = _fn(TS, "function buildChapterModalBody(")
    assert re.search(r"if \(entry\.words > 0\)", fn), \
        "a 0-word row would now render '0 words'"
