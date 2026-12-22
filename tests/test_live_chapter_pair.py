"""The live side-by-side view's data path, end to end across three languages.

docs/LIVE_TRANSLATION_VIEW_INVESTIGATION.md §2. The view needs both halves of
one chapter while the run is still going. The translated half is already on
disk; the source half is inside `source.epub`, and digging it out means
resolving container.xml → OPF → spine and re-deriving `safe_id` — in Rust,
beside the Python that already owns both. So Python stashes it instead, exactly
as the preview already stashes `preview/source_chapter.xhtml`.

The dangerous part is not the feature, it is where the file lands. At least
three places ask "has this book been translated?" with a non-recursive
`chapters.glob("*.xhtml")`, and a `{sid}.source.xhtml` sibling would have been
counted as a chapter by every one of them — doubling the count and inventing
chapters with no spine entry. The first three tests are that hazard, exercised
against the real readers rather than asserted about.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from app.jobs import stash_source_chapter
from app.storage import BookPaths, safe_id

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
JOBS = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
LIB_RS = (REPO / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))

CHAPTER = b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">' \
          b"<body><p>Det var en gang.</p></body></html>"


@pytest.fixture()
def paths(tmp_path: pathlib.Path) -> BookPaths:
    p = BookPaths(epub_id="abcdef123456", root=tmp_path / "work" / "abcdef123456")
    p.chapters.mkdir(parents=True, exist_ok=True)
    return p


def test_stash_writes_the_source_where_the_reader_looks(paths: BookPaths) -> None:
    sid = safe_id("chapter.1")
    stash_source_chapter(paths, sid, CHAPTER)
    # The exact path src-tauri/src/lib.rs::get_live_chapter_pair joins.
    landed = paths.root / "chapters" / "source" / f"{sid}.xhtml"
    assert landed.exists()
    assert landed.read_bytes() == CHAPTER


def test_stash_is_invisible_to_the_translated_check(paths: BookPaths) -> None:
    """`any(chapters.glob("*.xhtml"))` is how cli/sidecar.py's compare decides a
    book has been translated at all. A stash must not answer yes for a book
    whose translation has not started."""
    stash_source_chapter(paths, safe_id("c1"), CHAPTER)
    assert not any(paths.chapters.glob("*.xhtml")), (
        "the stash is visible to the non-recursive chapter glob — every count "
        "of 'how many chapters does this book have' is now wrong"
    )


def test_stash_does_not_inflate_the_chapter_count(paths: BookPaths) -> None:
    """The same hazard from the other side: with real chapters present, the
    stash must not add to them."""
    for cid in ("c1", "c2", "c3"):
        (paths.chapters / f"{safe_id(cid)}.xhtml").write_bytes(CHAPTER)
        stash_source_chapter(paths, safe_id(cid), CHAPTER)
    assert len(list(paths.chapters.glob("*.xhtml"))) == 3


def test_chapter_status_ignores_the_stash(paths: BookPaths) -> None:
    """app/chapter_status.py runs the same glob to decide whether a book has any
    prior run. Exercised through the real function, not restated."""
    from app.chapter_status import compute_chapter_states

    stash_source_chapter(paths, safe_id("c1"), CHAPTER)
    states = compute_chapter_states(
        [("c1", "c1.xhtml", CHAPTER)], chapters_dir=paths.chapters,
    )
    assert states == {}, (
        "compute_chapter_states saw the stash as a prior run — a book that has "
        "never been translated now reports chapter states"
    )


def test_stash_never_raises(paths: BookPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    """A convenience for a view the user may never open must not be able to take
    down a run that has already been paid for. The caller does not check a
    result and there is nothing useful it could do with one."""
    import app.jobs as jobs_mod

    def boom(*_a: object, **_k: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(jobs_mod, "write_bytes_atomic", boom)
    stash_source_chapter(paths, safe_id("c1"), CHAPTER)   # must not raise


def test_stash_is_idempotent_across_a_resume(paths: BookPaths) -> None:
    """A resumed run walks chapters it has already done. Writing the same bytes
    twice is a no-op, not a duplicate or a partial file."""
    sid = safe_id("c1")
    stash_source_chapter(paths, sid, CHAPTER)
    stash_source_chapter(paths, sid, CHAPTER)
    assert (paths.chapters_source / f"{sid}.xhtml").read_bytes() == CHAPTER
    assert len(list(paths.chapters_source.glob("*.xhtml"))) == 1


# ── The cross-language contract ─────────────────────────────────────────────
# Python writes the stems, Rust forwards them, TypeScript reads them. Nothing in
# any one language can see the other two, which is exactly how the batch journey
# froze (see test_batch_journey_stations.py). These are that join.

def test_both_engines_stash_before_announcing_the_chapter() -> None:
    """The state write is what tells the frontend which chapter is running, and
    the live view reads the source the moment it learns that. Stashing after
    would leave a window where the screen has a chapter id and no text for it.

    Both loops: the realtime one in translate_book_job and the batch one in
    finalize, where a queued run's chapters actually land.
    """
    assert JOBS.count("stash_source_chapter(paths, sid, raw_content)") == 2, (
        "expected exactly two call sites (realtime loop + batch reinsert); a "
        "path that writes chapters without stashing shows a blank live view"
    )
    # Ordering, per loop. `current_chapter_sid=sid` is the write that hands the
    # frontend this chapter's stem — the moment the live view will try to read
    # it — so the stash has to appear before it in the same loop body. Anchored
    # on that field rather than on the phase: both loops set their phase once
    # before the loop as well, and slicing to THAT would pass while measuring
    # nothing.
    for loop_head in (
        "async def _run_translate_chapter_loop_and_build",
        "# Re-walk the source EPUB and reinsert",
    ):
        body = JOBS[JOBS.index(loop_head):]
        before_announce = body[:body.index("current_chapter_sid=sid")]
        assert "stash_source_chapter" in before_announce, (
            f"the loop at {loop_head!r} announces the chapter's stem before "
            f"stashing its source — the screen gets an id with no text for it"
        )


def test_the_sid_is_sent_not_recomputed_anywhere() -> None:
    """`safe_id` is a regex plus an MD5 slice (app/storage.py:482). A second
    implementation in Rust or TypeScript diverges the first time a chapter id
    carries punctuation — silently, and only for those books."""
    # Two engines, two writes each. Counted rather than merely found: the batch
    # path and the realtime path publish these independently, and an assertion
    # that only asks "does the string appear anywhere" stays green while one of
    # the two engines goes dark — which is a live view that works on realtime
    # runs and is permanently empty on batched ones.
    assert JOBS.count("current_chapter_sid=sid") == 2, (
        f"expected both engines to publish the running chapter's stem, found "
        f"{JOBS.count('current_chapter_sid=sid')} write(s)"
    )
    assert JOBS.count("chapter_sids=") == 2, (
        f"expected both engines to publish the spine's stems, found "
        f"{JOBS.count('chapter_sids=')} write(s)"
    )
    # Neither of the other two languages may derive it. The tell in Rust is a
    # hashing crate: there is no other reason this app would want one, and the
    # dependency has to be declared before it can be used. (Matched in
    # Cargo.toml rather than in the source, where the word appears in the
    # comment explaining why it is NOT re-derived.)
    cargo = (REPO / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8").lower()
    for crate in ("md-5", "md5", "digest"):
        assert f"\n{crate} " not in cargo and f"\n{crate}=" not in cargo, (
            f"Rust has taken a dependency on {crate} — the only reason it would "
            f"need one is to re-derive safe_id, which sending the stem avoids"
        )
    for hint in ("safeId", "safe_id("):
        assert hint not in TS, f"main.ts derives the chapter stem itself ({hint})"


def test_rust_forwards_both_addressing_fields() -> None:
    for field in ("chapter_sids", "current_chapter_sid"):
        assert f"pub {field}:" in LIB_RS, f"ProgressEvent has no {field}"
        assert f'v.get("{field}")' in LIB_RS, f"{field} is never parsed out of extra"
        assert field in TS, f"main.ts does not declare {field}"


def test_live_view_does_not_use_the_whole_book_command() -> None:
    """`get_polish_comparison` spawns a sidecar and returns every chapter in the
    book — 1.4 MB on a 340-page novel. Correct for a dialog opened once on a
    finished book; ruinous for a surface that repaints every two seconds."""
    live = TS[TS.index("function liveLoadSelected"):]
    live = live[:live.index("function liveShowEmpty")]
    assert "get_live_chapter_pair" in live
    assert "get_polish_comparison" not in live, (
        "the live view loads the whole book on every poll"
    )


def test_live_view_sanitizes_untrusted_book_markup() -> None:
    """The view renders the user's own EPUB markup inside the privileged Tauri
    webview, where injected JS would run with access to the `invoke` IPC API.
    It reaches the DOM through compareParseHost → extractXhtmlBody →
    sanitizeHtmlFragment; going direct to innerHTML would open exactly the hole
    that chain exists to close."""
    live = TS[TS.index("function liveRenderPair"):]
    live = live[:live.index("async function liveLoadSelected")]
    assert "compareParseHost" in live, "the live view parses book markup itself"
    assert "innerHTML" not in live, (
        "the live view assigns innerHTML directly — untrusted chapter markup "
        "must go through sanitizeHtmlFragment"
    )


def test_column_headings_are_translatable() -> None:
    """The preview columns label theirs with CSS `content:`, which cannot be
    translated and has therefore been English on all 42 languages since it
    shipped (styles.css). This view must not repeat that."""
    for key in ("live.col.source", "live.col.target"):
        assert f't("{key}")' in TS, f"{key} is not used by main.ts"
        assert key in EN, f"{key} is missing from en.json"
    css = (REPO / "src" / "styles.css").read_text(encoding="utf-8")
    live_css = css[css.index("/* ── Live side-by-side"):]
    assert 'content: "Original"' not in live_css
    assert 'content: "Translation"' not in live_css


def test_position_decides_before_the_skip_flag() -> None:
    """`skipped_indices` is written once at job start and covers the WHOLE book.

    Testing it before position marked chapter 60 of 65 as "skipped" — and so as
    something that has a file to show — while the loop was still at chapter 3.
    "Follow the run" scans backwards for the newest chapter with a file, so it
    jumped to that unwritten one and reported the run as far further along than
    it was. Position has to win first.
    """
    fn = TS[TS.index("function liveRebuildChapters"):]
    fn = fn[:fn.index("\n}\n")]
    pending_at = fn.index("i > cur")
    skipped_at = fn.index("skipped.has(i)")
    assert pending_at < skipped_at, (
        "the skip flag is tested before position — chapters the loop has not "
        "reached will be reported as having output"
    )


def test_follow_never_selects_a_chapter_with_no_file() -> None:
    """The consequence of the above, asserted where it bites: Follow only ever
    lands on a state that means the file exists."""
    fn = TS[TS.index("function liveFollowTarget"):]
    fn = fn[:fn.index("\n}\n")]
    assert '"pending"' not in fn, "Follow can select a chapter that was never written"
    assert '"done"' in fn and '"skipped"' in fn, (
        "Follow no longer selects on the two states that mean a file exists"
    )


def test_preview_column_headings_are_translatable_too() -> None:
    """The bug this view was written not to repeat, fixed where it actually was.

    `.preview-col-original::before { content: "Original" }` shipped with the
    preview and stayed English on all 42 languages — on the one screen a user
    studies before committing to a whole book. The labels are real elements now,
    reusing the compare dialog's already-translated keys.
    """
    import re

    css = (REPO / "src" / "styles.css").read_text(encoding="utf-8")
    # Comments stripped first — the rule below is about what the browser renders,
    # and an earlier version of this test failed on the comment explaining it.
    live_css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    # The general rule, not a list of the four labels that were wrong: any CSS
    # `content:` carrying a WORD is text no translation can reach. Every
    # legitimate use in this stylesheet is empty or a glyph (✓ ⚠ 🔒 · ▶ ▼ ✎),
    # so "contains a Latin letter" separates them cleanly.
    worded = [m for m in re.findall(r'content:\s*"([^"]*)"', live_css)
              if re.search(r"[A-Za-z]", m)]
    assert not worded, (
        f"CSS renders untranslatable words through `content:` — {worded}. "
        f"Use a real element with t(), as renderPreviewColumns now does."
    )
    render = TS[TS.index("function renderPreviewColumns"):]
    render = render[:render.index("\n}\n")]
    for key in ("compare.side.original", "compare.side.translation",
                "compare.side.polished"):
        assert f't("{key}")' in render, f"renderPreviewColumns does not use {key}"
        assert key in EN


def test_every_live_key_referenced_exists() -> None:
    import re
    used = set(re.findall(r't\("(live\.[a-zA-Z.]+)"', TS))
    assert used, "no live.* keys are referenced at all"
    missing = sorted(k for k in used if k not in EN)
    assert not missing, f"referenced by main.ts but absent from en.json: {missing}"
