"""Tests for `find_chapters_with_unreachable_prose` and
`UnreachableProseError` — Step 1 of the EPUB-library hardening pass.

The selector matches leaf text-<div> (see `app.translator._BLOCK_SELECTOR_NS`),
so bare-<div> books — the original motivating case (Ajahn Charn's *Grain for the
Heart*, 107/124 chapters in bare <div>) — are REACHABLE. Since D-563 so is
loose text in <section>/<body>: `app.stranded_runs` wraps every stranded run
in an inline span the selector matches, which was this file's fixture for
"genuinely unreachable" until then. What the wrapper deliberately leaves alone
is a <pre> that reads as a code listing (symbol-dense) and text inside
<svg>/<math> — so the fixtures below use a code <pre>, and two tests lock in
that <div> and code-<pre> text are no longer flagged.
"""

from __future__ import annotations

import pytest

from app.epub import (
    UNREACHABLE_PROSE_REFUSE_RATIO,
    UnreachableProseError,
    assess_unreachable_prose,
    find_chapters_with_unreachable_prose,
)


_LOREM = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
    "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
    "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris "
    "nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in "
    "reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla "
    "pariatur. Excepteur sint occaecat cupidatat non proident, sunt in "
    "culpa qui officia deserunt mollit anim id est laborum. "
    "Curabitur pretium tincidunt lacus. Nulla gravida orci a odio. "
    "Nullam varius, turpis et commodo pharetra, est eros bibendum elit, "
    "nec luctus magna felis sollicitudin mauris."
)  # ~640 chars — comfortably above the 500-char preflight threshold

# A code listing: what a <pre> holds when it is NOT a novel. The stranded-run
# wrapper reconstructs paragraphs from a <pre> only when it reads as prose
# (<= 20 symbol characters per 1 000); this sits at ~300, like real code.
_CODE = (
    "def route(request, registry={}):\n"
    "    if request.path == '/':\n"
    "        return {'ok': True, 'items': [1, 2, 3], 'n': len(registry)};\n"
    "    for key, handler in registry.items():  # first match wins\n"
    "        if request.path.startswith(key) and handler(request) != None:\n"
    "            return {'ok': True, 'via': key, 'code': (200 | 0) >> 0};\n"
    "    raise KeyError(f\"no handler for {request.path!r} ({len(registry)})\");\n"
    "\n"
    "assert route(Request('/')) == {'ok': True, 'items': [1, 2, 3], 'n': 0};\n"
    "print([route(Request(p)) for p in ('/a', '/b/c')], file=sys.stderr);\n"
)  # ~560 chars, above the threshold


def _xhtml(body_inner: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body>{body_inner}</body>\n'
        '</html>\n'
    ).encode("utf-8")


# ── helper tests ──────────────────────────────────────────────────────────


def test_bare_div_prose_now_reachable() -> None:
    """Regression lock: bare-<div> prose (the *Food for the Mind* mode) is now
    a first-class block — the selector reaches it, so it must NOT be flagged.
    This is the reverse of the pre-div-fix assertion."""
    content = _xhtml(f"<div>{_LOREM}</div>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_loose_section_prose_now_reachable() -> None:
    """Loose text in <section> — this file's fixture for "unreachable" until
    D-563 — is wrapped by `app.stranded_runs` into a span the selector
    matches, so it must NOT be flagged any more."""
    content = _xhtml(f"<section>{_LOREM}</section>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_code_listing_chapter_flagged() -> None:
    """A chapter that is one code-shaped <pre> is what stays genuinely
    unreachable: the wrapper refuses to reconstruct paragraphs from code, so
    the text sits in no block and must be flagged."""
    content = _xhtml(f"<pre>{_CODE}</pre>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert len(out) == 1
    cid, name, chars = out[0]
    assert cid == "ch1"
    assert name == "html/ch1.xhtml"
    assert chars >= 500


def test_normal_paragraph_chapter_not_flagged() -> None:
    """A chapter with <p> prose is the normal case — must not be flagged."""
    content = _xhtml(f"<p>{_LOREM}</p>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_chapter_with_h1_not_flagged() -> None:
    """A chapter whose only translatable block is a heading still has
    something for the selector to translate — must not be flagged.

    Guards against accidentally narrowing the preflight to require <p>."""
    body = f"<h1>{_LOREM}</h1>"  # >500 chars in a heading
    content = _xhtml(body)
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_short_unreachable_chapter_not_flagged() -> None:
    """A short chapter of unreachable prose (under the 500-char threshold) is
    legitimate (about-the-author stub, section break, etc.) — must not
    trigger the preflight."""
    content = _xhtml("<pre>print(about_the_author);</pre>")
    doc_items = [("ch1", "html/about.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_image_only_chapter_not_flagged() -> None:
    """An image-only chapter has no text content past the threshold;
    `<body><img src="cover.jpg"/></body>` must not be flagged."""
    content = _xhtml('<img src="cover.jpg" alt="Cover"/>')
    doc_items = [("ch1", "html/cover.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_landmarks_non_translatable_chapter_skipped() -> None:
    """A chapter the publisher has marked as <index>/<copyright-page>/
    etc. should be skipped — those chapters are passed through verbatim
    and the bare-<div> diagnostic doesn't apply.

    Reproduces the case where a copyright page (landmark_type='copyright-page')
    happens to hold unreachable prose."""
    content = _xhtml(f"<pre>{_CODE}</pre>")
    doc_items = [("copyright_id", "front/copyright.xhtml", content)]
    landmarks_map = {"copyright_id": "copyright-page"}
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map)
    assert out == []


def test_filename_heuristic_skipped() -> None:
    """A chapter named endnotes.xhtml is filename-classified as
    non-translatable; even if its body is unreachable prose with 500+ chars,
    the preflight should skip it (the pipeline already passes it through).

    This case used to use `back/index.xhtml`, back when a bare "index" in the
    basename was enough on its own. It no longer is — see E1 and the
    companion test below — so the case now rides a substring that still
    classifies unconditionally."""
    content = _xhtml(f"<pre>{_CODE}</pre>")
    doc_items = [("nts", "back/endnotes.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_index_named_prose_is_scanned_not_skipped() -> None:
    """The E1 counterpart. `index.xhtml` holding prose is a translatable
    chapter now, so the unreachable-prose preflight has to look at it —
    otherwise the two fixes would cancel out and code-<pre> text in a
    converted single-file book would still slip through unnoticed."""
    content = _xhtml(f"<pre>{_CODE}</pre>")
    doc_items = [("idx", "index.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert len(out) == 1
    assert out[0][0] == "idx"


def test_multiple_chapters_collected_in_spine_order() -> None:
    """Spine-order: when multiple chapters are unreachable, they must
    appear in the order they were passed in. The job-level error should
    list them in reading order so the user can act on the first one."""
    bad1 = _xhtml(f"<pre>{_CODE}</pre>")
    good = _xhtml(f"<p>{_LOREM}</p>")
    bad2 = _xhtml(f"<pre>{_CODE}\n{_CODE}</pre>")
    doc_items = [
        ("a", "html/a.xhtml", bad1),
        ("b", "html/b.xhtml", good),
        ("c", "html/c.xhtml", bad2),
    ]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert [cid for cid, _n, _c in out] == ["a", "c"]


def test_threshold_boundary_below() -> None:
    """Chapter whose text equals exactly 499 chars is under the default
    threshold and must not be flagged."""
    text = ("x=" * 250)[:499]     # symbol-dense, so the <pre> stays a listing
    content = _xhtml(f"<pre>{text}</pre>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_threshold_boundary_at_500() -> None:
    """500 chars is the inclusive threshold — should be flagged.

    Use "x="*250 (no spaces) so whitespace collapsing in `_body_text_chars`
    can't shave the count below the threshold; the `=` keeps the <pre>
    symbol-dense enough to stay a listing.
    """
    text = "x=" * 250  # exactly 500 chars, unaffected by whitespace collapse
    content = _xhtml(f"<pre>{text}</pre>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(
        doc_items, landmarks_map={}, min_text_chars=500
    )
    assert len(out) == 1


def test_td_only_prose_not_flagged() -> None:
    """<td> was added to the translatable-block set in D-095. A chapter
    whose body prose lives exclusively in bare <td> cells is now reachable
    and must NOT be flagged as unreachable."""
    content = _xhtml(f"<table><tr><td>{_LOREM}</td></tr></table>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert len(out) == 0, (
        f"td-only chapter must be reachable after D-095; flagged: {out}"
    )


def test_malformed_xhtml_skipped_gracefully() -> None:
    """An unparseable chapter shouldn't crash the preflight. The
    translation loop will hit the same parse failure later; surfacing
    that error is its job, not the preflight's."""
    content = b"<not xml at all"
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert out == []


def test_empty_doc_items() -> None:
    """Empty input → empty output, not a crash."""
    assert find_chapters_with_unreachable_prose([], landmarks_map={}) == []


# ── exception tests ───────────────────────────────────────────────────────


def test_error_message_lists_chapters_and_workaround() -> None:
    """The error message must (a) include each affected chapter's href and
    char count, and (b) suggest the Calibre workaround. Users will see
    this in the UI as a failure message and need to know what to do."""
    chapters = [
        ("a", "html/Chapter01.xhtml", 1234),
        ("b", "html/Chapter02.xhtml", 5678),
    ]
    err = UnreachableProseError(chapters)
    msg = str(err)
    assert "html/Chapter01.xhtml" in msg
    assert "html/Chapter02.xhtml" in msg
    assert "1234" in msg
    assert "5678" in msg
    assert "Calibre" in msg
    assert "<pre>" in msg       # names the genuinely-unreachable container
    assert "<p>" in msg         # the wrap-in-<p> workaround


def test_error_preserves_chapter_list_attribute() -> None:
    """Programmatic callers (e.g. structured logging in jobs.py) read
    `err.chapters` to surface the list in JSON. Verify attribute exists."""
    chapters = [("a", "html/Chapter01.xhtml", 1234)]
    err = UnreachableProseError(chapters)
    assert err.chapters == chapters


def test_error_chapter_count_in_message() -> None:
    """First line of the message states how many chapters are affected,
    so the user can gauge severity at a glance."""
    chapters = [("a", "html/x.xhtml", 1000)] * 3
    err = UnreachableProseError(chapters)
    assert "3 chapter(s)" in str(err)


# ── toc_title / skip_boilerplate threading (BUG A) ──────────────────────────


def test_toc_title_boilerplate_unreachable_chapter_not_flagged() -> None:
    """A front-matter page whose ONLY skip-signal is its TOC title
    ("Acknowledgments") and whose prose is unreachable (a code <pre>) must
    not be flagged once toc_map is threaded — the run loop skips it, so the
    preflight must too. Without toc_map it would refuse the whole book.

    This is the BUG A mechanism: the preflight previously classified
    boilerplate more weakly than the run loop (jobs.py:1606).
    """
    content = _xhtml(f"<pre>{_CODE}</pre>")
    doc_items = [("ack", "text/part0003.xhtml", content)]
    toc_map = {"text/part0003.xhtml": "Acknowledgments"}
    # Without toc_map → flagged (legacy behavior).
    assert len(find_chapters_with_unreachable_prose(doc_items, {})) == 1
    # With toc_map → skipped as boilerplate, not flagged.
    out = find_chapters_with_unreachable_prose(doc_items, {}, toc_map=toc_map)
    assert out == []


def test_skip_boilerplate_false_keeps_unreachable_chapter_flagged() -> None:
    """When skip_boilerplate=False the run loop translates the page, so the
    unreachable-prose preflight must keep flagging its code-<pre> text."""
    content = _xhtml(f"<pre>{_CODE}</pre>")
    doc_items = [("ack", "text/part0003.xhtml", content)]
    toc_map = {"text/part0003.xhtml": "Acknowledgments"}
    out = find_chapters_with_unreachable_prose(
        doc_items, {}, toc_map=toc_map, skip_boilerplate=False
    )
    assert len(out) == 1


# ── proportional refuse decision (BUG B) ────────────────────────────────────


def test_assess_no_unreachable_does_not_refuse() -> None:
    content = _xhtml(f"<p>{_LOREM}</p>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    unreachable, reach, unreach, refuse = assess_unreachable_prose(doc_items, {})
    assert unreachable == []
    assert refuse is False
    assert reach > 0 and unreach == 0


def test_assess_whole_book_unreachable_refuses() -> None:
    """Every chapter unreachable (a code <pre>) → reachable≈0 → ratio≈1.0
    → refuse."""
    doc_items = [
        ("a", "html/a.xhtml", _xhtml(f"<pre>{_CODE}</pre>")),
        ("b", "html/b.xhtml", _xhtml(f"<pre>{_CODE}\n{_CODE}</pre>")),
    ]
    unreachable, reach, unreach, refuse = assess_unreachable_prose(doc_items, {})
    assert len(unreachable) == 2
    assert reach == 0 and unreach > 0
    assert refuse is True


def test_assess_negligible_tail_does_not_refuse() -> None:
    """A huge reachable book + one tiny bare-<div> tail page (the Sherlock /
    Truth / footnotes case): unreachable is a negligible fraction → proceed,
    but the chapter is still listed so the caller can warn."""
    big_p = "<p>" + (_LOREM + " ") * 60 + "</p>"  # ~40k reachable chars
    doc_items = [
        ("body", "html/body.xhtml", _xhtml(big_p)),
        ("tail", "html/footnotes.xhtml", _xhtml(f"<pre>{_CODE}</pre>")),
    ]
    # Note: filename "footnotes" would normally skip it; use a neutral name
    # so we exercise the ratio logic, not the filename heuristic.
    doc_items[1] = ("tail", "html/back01.xhtml", _xhtml(f"<pre>{_CODE}</pre>"))
    unreachable, reach, unreach, refuse = assess_unreachable_prose(doc_items, {})
    assert len(unreachable) == 1
    assert reach > unreach
    assert (unreach / (reach + unreach)) < UNREACHABLE_PROSE_REFUSE_RATIO
    assert refuse is False


def test_assess_ratio_boundary_refuses_at_threshold() -> None:
    """Exactly at the refuse ratio (>=) must refuse. Construct reachable and
    unreachable volumes so unreach/(reach+unreach) sits just at 0.30."""
    # ~700 chars unreachable, ~1400 reachable → 700/2100 = 0.333 ≥ 0.30
    reach_body = "<p>" + ("xy " * 470) + "</p>"   # ~1410 chars reachable
    unreach_body = f"<pre>{'a=1; ' * 141}</pre>"  # ~705 chars unreachable
    doc_items = [
        ("r", "html/r.xhtml", _xhtml(reach_body)),
        ("u", "html/u.xhtml", _xhtml(unreach_body)),
    ]
    _u, reach, unreach, refuse = assess_unreachable_prose(doc_items, {})
    ratio = unreach / (reach + unreach)
    assert ratio >= UNREACHABLE_PROSE_REFUSE_RATIO
    assert refuse is True


def test_assess_custom_refuse_ratio_respected() -> None:
    """A caller-supplied refuse_ratio overrides the default."""
    doc_items = [
        ("body", "html/body.xhtml", _xhtml("<p>" + ("xy " * 5000) + "</p>")),
        ("tail", "html/back01.xhtml", _xhtml(f"<pre>{_CODE}</pre>")),
    ]
    # Default 0.30 → proceed; a draconian 0.0001 → refuse.
    assert assess_unreachable_prose(doc_items, {})[3] is False
    assert assess_unreachable_prose(doc_items, {}, refuse_ratio=0.0001)[3] is True


# ── E4: content-free blocks must not count as "reachable" ────────────────


def test_spacer_p_does_not_hide_unreachable_prose() -> None:
    """Bug-hunt finding E4. Only the <div> arm of the block selector carries
    a normalize-space() predicate; the <p> arm is bare `//x:p`. So a single
    decorative scene-break spacer made body_blocks non-empty, the whole
    chapter's char count was booked as reachable, and this preflight — the
    hard-refuse guard built for exactly the no-block case — returned
    nothing. The prose then shipped in the source language, uncounted and
    without an EPYX-UNTRANSLATED marker."""
    content = _xhtml(f'<p class="sep">&#160;</p><pre>{_CODE}</pre>')
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
    assert len(out) == 1, "spacer <p> masked the unreachable prose"
    assert out[0][0] == "ch1"


def test_br_only_and_empty_cell_spacers_do_not_hide_prose() -> None:
    """The same hole via the other content-free shapes the selector reaches:
    a <p> holding only a <br/>, and an empty table cell."""
    for spacer in ('<p><br/></p>', '<table><tr><td></td></tr></table>'):
        content = _xhtml(f"{spacer}<pre>{_CODE}</pre>")
        doc_items = [("ch1", "html/ch1.xhtml", content)]
        out = find_chapters_with_unreachable_prose(doc_items, landmarks_map={})
        assert len(out) == 1, f"{spacer} masked the unreachable prose"


def test_a_real_paragraph_still_marks_a_chapter_reachable() -> None:
    """The filter must not swing the other way: one paragraph with actual
    text is still reachable prose, however much sits loose beside it. This
    preflight hard-refuses the book, so a false positive is expensive."""
    content = _xhtml(f'<p class="sep">&#160;</p><p>{_LOREM}</p>')
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    assert find_chapters_with_unreachable_prose(doc_items, landmarks_map={}) == []


def test_inline_markup_inside_a_block_counts_as_text() -> None:
    """itertext(), not .text: prose wrapped in <em>/<strong> lives in the
    child, and the paragraph would otherwise read as content-free."""
    content = _xhtml(f"<p><em>{_LOREM}</em></p>")
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    assert find_chapters_with_unreachable_prose(doc_items, landmarks_map={}) == []
