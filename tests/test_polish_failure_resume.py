"""Bug-hunt findings F3 + F4 — the realtime polish chapter loop.

Both live in the same `try/except` and compound each other.

**F3** — `polish_chapters/{sid}.xhtml` doubles as the resume marker: its
existence means "already polished, skip". The per-chapter failure branch
wrote the *un-polished draft* to that same path. It has to write something —
for source-aware polish the rebuild's structural shell is the SOURCE-language
EPUB, so a missing file ships source text rather than the translated draft —
but the write made a failed chapter indistinguishable from a finished one. A
503-storm failing chapters 20–30 of 50 left them permanently un-retriable:
the re-run reported "complete, 0 errors, 0 calls" while ten chapters stayed
unpolished, and the only lever was `force_fresh`, which deletes every
polished chapter and every critic result — re-billing the whole book to
repair ten chapters.

**F4** — the same `except Exception` swallowed D-021's fatal class
(auth / permission / budget / dead model id) that translate (`jobs.py:2196`)
and preview (`:5210`) both re-raise. A bad API key therefore failed every
chapter identically, wrote 50 drafts, and ended the job `complete` with an
output EPUB byte-identical to its input. F3 then locked that state in.

The empty-tuple trap has its own test: `_FATAL_TRANSLATION_ERRORS` starts as
`()`, `except ():` matches nothing, and the polish entry point never called
`_ensure_litellm()` — so the fix would have been silently unreachable on a
fresh sidecar.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.storage import safe_id

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


_CHAPTERS = ["ch1", "ch2", "ch3"]


def _draft(cid: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f'<head><title>{cid}</title></head>'
        f'<body><p>Utkast for {cid}.</p></body></html>'
    )


def _polished(cid: str) -> str:
    return _draft(cid).replace("Utkast", "Polerad")


def _setup_book(tmp_path: Path):
    from app.storage import BookPaths

    epub_id = "polish-failure-resume"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks(
            [("bodymatter", f"html/{c}.xhtml", f"Kapitel {c}") for c in _CHAPTERS]
        )
    )
    (book_root / "meta.json").write_text(
        json.dumps({"epub_id": epub_id, "title": "T", "author": "A",
                    "language": "en", "filename": "t.epub"}),
        encoding="utf-8",
    )
    paths = BookPaths(epub_id=epub_id, root=book_root)
    doc_items = [
        (c, f"html/{c}.xhtml", _draft(c).encode("utf-8")) for c in _CHAPTERS
    ]
    return epub_id, paths, book_root / "source.epub", doc_items


def _recording_runner(make_runner):
    """A real runner whose set_state calls are also captured.

    The loop's only channel to the UI is set_state, so recording it is how a
    test can see what the screen would have been told without standing up a
    frontend. Instance-attribute shadowing, not a mock: the underlying write
    still happens, so resume behaviour in the same test stays real.
    """
    runner = make_runner()
    seen: list[dict] = []
    original = runner.set_state

    async def _rec(job_id, **fields):
        seen.append(dict(fields))
        await original(job_id, **fields)

    runner.set_state = _rec  # type: ignore[method-assign]
    return runner, seen


def _run_loop(
    runner, epub_id, paths, source_path, doc_items, polish_side_effect,
    chapter_labels=None,
):
    """Drive the real chapter loop with polish_chapter_blocks stubbed."""
    from app import jobs

    calls: list[str] = []

    async def _fake_polish(*_args, **kwargs):
        xhtml = kwargs["xhtml_bytes"].decode("utf-8")
        cid = xhtml.split("<title>")[1].split("</title>")[0]
        calls.append(cid)
        outcome = polish_side_effect(cid)
        if isinstance(outcome, Exception):
            raise outcome
        return _polished(cid), []

    async def _go():
        await runner.start()
        return await jobs._run_polish_chapter_loop_and_build(
            runner=runner,
            job_id="test-job",
            epub_id=epub_id,
            target_language="svenska",
            intensity="standard",
            model="mistral/mistral-large-latest",
            custom_instructions="",
            glossary_dict=None,
            doc_items=doc_items,
            chapter_labels=chapter_labels,
            source_by_chapter_id=None,
            structural_source_path=source_path,
            landmarks_map={},
        )

    with (
        patch("app.jobs.book_paths", return_value=paths),
        patch("app.jobs.polish_chapter_blocks", side_effect=_fake_polish),
        patch("app.jobs._try_inject_colophon"),
        patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
        patch("app.jobs.epub_safe_write"),
        patch("app.jobs._try_normalize_asterisks", return_value=None),
        patch("app.jobs._post_normalize_finalise", return_value=None),
        patch("app.jobs._save_polish_summary"),
        patch("app.jobs._emit_single_pass_calibration",
              new=AsyncMock(return_value=None)),
    ):
        result = asyncio.run(_go())
    return result, calls


# ── F3: a failed chapter must not read as done ──────────────────────────


def test_failed_chapter_is_stamped_and_re_polished_on_resume(
    tmp_path: Path, make_runner,
) -> None:
    """The whole of F3, end to end: fail one chapter of three, then re-run
    and watch exactly that chapter come back for another attempt."""
    from app import jobs

    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)

    # Run 1 — ch2 fails.
    _res, calls = _run_loop(
        make_runner(), epub_id, paths, source_path, doc_items,
        lambda cid: RuntimeError("503 from provider") if cid == "ch2" else None,
    )
    assert calls == _CHAPTERS, "every chapter should have been attempted"

    # All three have XHTML on disk (the draft is kept so the rebuild works:
    # for source-aware polish a missing file would ship the SOURCE text).
    for cid in _CHAPTERS:
        assert (paths.polish_chapters / f"{safe_id(cid)}.xhtml").exists()
    assert "Utkast" in (paths.polish_chapters / f"{safe_id('ch2')}.xhtml").read_text("utf-8")
    assert "Polerad" in (paths.polish_chapters / f"{safe_id('ch1')}.xhtml").read_text("utf-8")

    # …but only ch2 carries the failure stamp.
    assert jobs._polish_chapter_failed(paths, safe_id("ch2"))
    assert not jobs._polish_chapter_failed(paths, safe_id("ch1"))
    assert not jobs._polish_chapter_failed(paths, safe_id("ch3"))

    # Run 2 — ch2 succeeds this time.
    _res2, calls2 = _run_loop(
        make_runner(), epub_id, paths, source_path, doc_items,
        lambda cid: None,
    )
    assert calls2 == ["ch2"], (
        f"resume should re-polish only the failed chapter, got {calls2}"
    )
    assert "Polerad" in (paths.polish_chapters / f"{safe_id('ch2')}.xhtml").read_text("utf-8")
    assert not jobs._polish_chapter_failed(paths, safe_id("ch2")), (
        "the stamp must be cleared once the chapter polishes cleanly"
    )


def test_a_clean_run_leaves_no_stamps(tmp_path: Path, make_runner) -> None:
    """The stamp must not accumulate on the happy path — a stale one would
    re-bill a chapter that is already correctly polished."""
    from app import jobs

    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    _res, calls = _run_loop(
        make_runner(), epub_id, paths, source_path, doc_items, lambda cid: None,
    )
    assert calls == _CHAPTERS
    assert not any(jobs._polish_chapter_failed(paths, safe_id(c)) for c in _CHAPTERS)
    assert list(paths.polish_chapters.glob("*.failed.json")) == []

    # And a second run does no work at all.
    _res2, calls2 = _run_loop(
        make_runner(), epub_id, paths, source_path, doc_items, lambda cid: None,
    )
    assert calls2 == []


def test_force_fresh_clears_the_stamp(tmp_path: Path, make_runner) -> None:
    """`force_fresh` unlinks .xhtml and .json in polish_chapters/; the stamp
    is `{sid}.failed.json`, whose Path.suffix is '.json', so it goes too. If
    it survived, force_fresh — the documented escape hatch — would re-polish
    the chapter and then still report it failed."""
    from app import jobs

    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    jobs._mark_polish_chapter_failed(paths, safe_id("ch2"), "boom")
    assert jobs._polish_chapter_failed(paths, safe_id("ch2"))

    for f in paths.polish_chapters.iterdir():
        if f.suffix in (".xhtml", ".json"):
            f.unlink(missing_ok=True)

    assert not jobs._polish_chapter_failed(paths, safe_id("ch2"))


# ── the count: how many chapters a re-run will redo ─────────────────────
#
# F3 made a failed chapter re-tryable. It stayed invisible: the draft on disk is
# a valid chapter, so the grid tile went green, the strip counted it among the
# finished sections, and the run ended "Polish ready". The user's own question —
# "how many will I have to run again?" — had no answer anywhere on screen short
# of opening tiles one at a time.


def test_a_failed_chapter_is_reported_to_the_screen_while_the_run_continues(
    tmp_path: Path, make_runner,
) -> None:
    """`failed_indices` is the channel translate has used since D-021 (:2336) —
    Rust struct, change-gate and the grid's red tile were all already there,
    fed by translate only. 0-based, cumulative, re-sent whole."""
    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    runner, seen = _recording_runner(make_runner)

    _res, calls = _run_loop(
        runner, epub_id, paths, source_path, doc_items,
        lambda cid: RuntimeError("503 from provider") if cid == "ch2" else None,
    )
    assert calls == _CHAPTERS

    published = [f["failed_indices"] for f in seen if "failed_indices" in f]
    assert published == [[1]], (
        "ch2 is doc_items[1], so the 0-based index the grid colours is 1; "
        f"got {published}"
    )


def test_the_completion_warning_carries_the_count_and_the_chapter(
    tmp_path: Path, make_runner,
) -> None:
    """Still `complete` — the EPUB is written and every chapter is in it. The
    warning is what says which ones are the translated draft, and it is the
    only place the count survives the strip being hidden at job end.

    The chapter is named the way the SCREEN names it. `chapter_labels` is the
    list the grid tiles are drawn from, so the warning and the red tile always
    say the same word — a warning naming "html/ch2.xhtml" beside a tile saying
    "13" gives the user two names and no way to connect them.
    """
    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    runner, seen = _recording_runner(make_runner)

    _run_loop(
        runner, epub_id, paths, source_path, doc_items,
        lambda cid: RuntimeError("503 from provider") if cid == "ch2" else None,
        chapter_labels=["Prologue", "13", "Afterword"],
    )

    terminal = [f for f in seen if f.get("status") == "complete"]
    assert len(terminal) == 1, "exactly one terminal write"
    final = terminal[0]
    assert final["error_key"] == "error.polishChaptersFailed"
    assert final["error_params"]["count"] == 1
    assert final["error_params"]["names"] == "13", (
        "the label the tile shows, not the href inside the zip"
    )
    # The English fallback must stand on its own — it is what renders until the
    # 42-language sweep runs, and what a pre-D-216 reader would show.
    assert "1 chapter(s) could not be polished" in final["error"]
    assert "reused for free" in final["error"]


def test_a_caller_with_no_labels_still_names_something(
    tmp_path: Path, make_runner,
) -> None:
    """`chapter_labels` is optional — a polish flavour with no TOC map passes
    None. The warning must degrade to the href rather than to an empty list of
    names, which would read as "some chapters failed, good luck"."""
    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    runner, seen = _recording_runner(make_runner)

    _run_loop(
        runner, epub_id, paths, source_path, doc_items,
        lambda cid: RuntimeError("503") if cid == "ch2" else None,
        chapter_labels=None,
    )

    final = [f for f in seen if f.get("status") == "complete"][0]
    assert final["error_params"]["names"] == "html/ch2.xhtml"


def test_a_clean_run_says_nothing(tmp_path: Path, make_runner) -> None:
    """No `failed_indices` event, no warning. A "Failed 0" cell or an empty
    warning on a perfect run is worse than silence — it reads as a fault."""
    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    runner, seen = _recording_runner(make_runner)

    _run_loop(runner, epub_id, paths, source_path, doc_items, lambda cid: None)

    assert not [f for f in seen if "failed_indices" in f]
    terminal = [f for f in seen if f.get("status") == "complete"]
    assert len(terminal) == 1
    assert "error" not in terminal[0]
    assert "error_key" not in terminal[0]


def test_the_count_resets_between_runs(tmp_path: Path, make_runner) -> None:
    """The list is per-run and starts empty, so a chapter that failed last time
    and succeeds now is absent from both the indices and the warning. Without
    this the number would only ever grow across resumes."""
    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)

    _run_loop(
        make_runner(), epub_id, paths, source_path, doc_items,
        lambda cid: RuntimeError("503") if cid == "ch2" else None,
    )
    runner2, seen2 = _recording_runner(make_runner)
    _res2, calls2 = _run_loop(
        runner2, epub_id, paths, source_path, doc_items, lambda cid: None,
    )

    assert calls2 == ["ch2"], "only the stamped chapter is re-attempted"
    assert not [f for f in seen2 if "failed_indices" in f]
    assert "error" not in [f for f in seen2 if f.get("status") == "complete"][0]


def test_the_batch_finalizer_reports_the_same_count(tmp_path: Path) -> None:
    """The batch screen is a journey, not a tile grid, so `failed_indices` has
    nothing to colour there — but the completion warning is exactly where a
    batch user meets the number, and both paths must build it the same way."""
    import inspect

    from app import jobs

    src = inspect.getsource(jobs.finalize_polish_batch_job)
    assert "_chapter_display_name(toc_map, chapter_name, chapter_id)" in src
    assert "toc_map = _build_toc_title_map(book)" in src, (
        "the batch path has no pre-computed labels — it builds the map from the "
        "source EPUB it already has open"
    )
    assert "_polish_failure_warning(failed_chapter_names)" in src

    # The shared builder, exercised directly at both edges.
    assert jobs._polish_failure_warning([]) == {}
    one = jobs._polish_failure_warning(["ch2"])
    assert one["error_params"] == {"count": 1, "names": "ch2"}
    many = jobs._polish_failure_warning([f"ch{i}" for i in range(1, 8)])
    assert many["error_params"]["count"] == 7
    assert many["error_params"]["names"].endswith("(+2 more)"), (
        "long lists are truncated at five names — the count carries the rest"
    )


def test_the_display_name_recipe_matches_the_grid_tiles() -> None:
    """One recipe, three call sites. `chapter_labels` — what the tiles are drawn
    from — is `toc_map.get(name) or chapter_id` (:2897, :6311), so the helper the
    warnings use has to be exactly that, fallback included. If the two drifted,
    a warning could name a chapter the grid has no tile for."""
    import inspect
    import re

    from app import jobs

    assert jobs._chapter_display_name(
        {"text/part0013.xhtml": "13"}, "text/part0013.xhtml", "id14") == "13"
    # No TOC title → the manifest id, which is what the tile falls back to too.
    assert jobs._chapter_display_name({}, "text/part0013.xhtml", "id14") == "id14"
    assert jobs._chapter_display_name(None, "text/part0013.xhtml", "id14") == "id14"
    # An empty title is not a title: "" would render as a blank name.
    assert jobs._chapter_display_name(
        {"text/part0013.xhtml": ""}, "text/part0013.xhtml", "id14") == "id14"

    # And the label lists really are built that way — the assertions above are
    # only meaningful while this holds.
    src = inspect.getsource(jobs)
    assert len(re.findall(r"toc_map\.get\((?:name|chapter_name)\) or chapter_id", src)) == 2


def test_translate_names_failed_chapters_the_same_way(tmp_path: Path) -> None:
    """Translate's warning has named chapters by href since D-021 (:2665) — the
    same defect, older. Both of its failure branches must name the chapter the
    way the grid names it, never by href.

    D-385 collapsed the two call sites into one: the per-chapter coroutine
    resolves the display name once and both failure branches carry it out on the
    outcome. That is strictly stronger than the two calls this test used to
    count — one source of truth cannot disagree with itself — so the assertion
    is on the invariant (resolved via the helper, appended from the outcome)
    rather than on the number of call sites.
    """
    import inspect

    from app import jobs

    src = inspect.getsource(jobs._run_translate_chapter_loop_and_build)
    assert "_chapter_display_name(toc_map, chapter_name, chapter_id)" in src, (
        "the display name must come from the helper the grid labels are built "
        "with, so a warning and its tile can never drift apart"
    )
    # Both failure branches — the chapter that raised and the one that came back
    # untranslated — end in the same append, fed by the resolved name.
    assert 'failed_chapter_names.append(out["display"])' in src
    assert "failed_chapter_names.append(chapter_name)" not in src


def test_the_strip_cell_is_wired_end_to_end() -> None:
    """Four files have to agree for the number to appear, and three of them
    fail silently: a missing i18n key renders as the raw key, a missing element
    id makes runStatCell a no-op, and a cell nothing writes to just stays
    hidden. Same hand-mirroring risk the target-language registry has."""
    import json as _json

    root = Path(__file__).parent.parent
    en = _json.loads((root / "src/i18n/locales/en.json").read_text("utf-8"))
    main_ts = (root / "src/main.ts").read_text("utf-8")
    index_html = (root / "index.html").read_text("utf-8")

    for key in ("job.stat.failed", "job.stat.failedValue",
                "error.polishChaptersFailed"):
        assert key in en, f"{key} missing from en.json"
    assert "{{count}}" in en["job.stat.failedValue"]

    assert 'id="run-stat-failed"' in index_html
    assert 'data-i18n="job.stat.failed"' in index_html
    assert 'runStatCell("run-stat-failed"' in main_ts
    assert "evt.failed_indices) runFailedCount" in main_ts
    assert "runFailedCount  = 0;" in main_ts, "must reset between runs"


# ── F4: fatal provider errors must not be swallowed ─────────────────────


def _auth_error():
    import litellm

    return litellm.AuthenticationError(
        message="invalid x-api-key", llm_provider="anthropic",
        model="claude-sonnet-5",
    )


def test_bad_api_key_fails_the_job_instead_of_completing_it(
    tmp_path: Path, make_runner,
) -> None:
    """F4. Every chapter fails identically on a bad key. The old loop walked
    all of them, wrote drafts, and returned status=complete with an output
    EPUB identical to its input — the user's only signal was the file being
    unchanged."""
    import litellm

    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)

    with pytest.raises(litellm.AuthenticationError):
        _run_loop(
            make_runner(), epub_id, paths, source_path, doc_items,
            lambda cid: _auth_error(),
        )


def test_the_fatal_class_is_populated_before_the_polish_loop_runs() -> None:
    """The trap that would have made the F4 fix a no-op.

    `_FATAL_TRANSLATION_ERRORS` starts as the empty tuple, and `except ():`
    matches nothing. translate only gets away with the identical clause
    because `translate_book_job` calls `_ensure_litellm()` first; the
    source-aware polish entry point did not, so on a fresh sidecar the
    re-raise would never have fired."""
    from app import jobs

    original = jobs._FATAL_TRANSLATION_ERRORS
    try:
        jobs._FATAL_TRANSLATION_ERRORS = ()
        jobs._ensure_litellm()
        assert jobs._FATAL_TRANSLATION_ERRORS, "tuple still empty"
        assert isinstance(_auth_error(), jobs._FATAL_TRANSLATION_ERRORS)
    finally:
        jobs._FATAL_TRANSLATION_ERRORS = original


def test_a_transient_chapter_failure_still_degrades(
    tmp_path: Path, make_runner,
) -> None:
    """The fatal re-raise must stay narrow. A per-chapter failure that is
    genuinely per-chapter still keeps the draft and lets the book finish —
    that resilience is the reason the broad except exists."""
    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    result, calls = _run_loop(
        make_runner(), epub_id, paths, source_path, doc_items,
        lambda cid: ValueError("malformed span") if cid == "ch2" else None,
    )
    assert calls == _CHAPTERS
    assert result.get("status") != "failed"


def test_critic_phase_a_reraises_a_fatal_error(tmp_path: Path, make_runner) -> None:
    """F4's second half. Phase A gathers with return_exceptions=True and maps
    a failure to "no verdict → polish anyway". Correct per chapter, wrong for
    a bad key: it walks the whole critic phase into the same wall before the
    polish loop gets a chance to raise."""
    import litellm

    from app import jobs

    epub_id, paths, source_path, doc_items = _setup_book(tmp_path)
    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    source_by_id = {c: _draft(c).encode("utf-8") for c in _CHAPTERS}

    async def _go():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="test-job", paths=paths,
            doc_items=doc_items, source_by_chapter_id=source_by_id,
            landmarks_map={}, glossary_dict=None, target_language="svenska",
        )

    runner = make_runner()
    with (
        patch("app.jobs.critic_chapter",
              new=AsyncMock(side_effect=_auth_error())),
        patch("app.jobs.load_persisted_critic", return_value=None),
    ):
        with pytest.raises(litellm.AuthenticationError):
            asyncio.run(_go())


# ── the batch twin ──────────────────────────────────────────────────────


def test_batch_finalize_stamps_a_failed_chapter_too(tmp_path: Path) -> None:
    """Not in the F-series, found while fixing it. `finalize_polish_batch_job`
    carries the identical collision one floor down: its resume check is
    `xhtml_path.exists()` (jobs.py:7643) and its failure branch writes the
    draft to that same path. Half-fixing this would leave batch users with
    exactly the permanently-un-retriable chapters F3 describes.

    Unit-level, because driving the whole finalize needs a live provider
    batch: assert the three helpers agree about what a stamped chapter is,
    and that both resume checks are written in terms of them."""
    import inspect

    from app import jobs

    epub_id, paths, _src, _items = _setup_book(tmp_path)
    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    sid = safe_id("ch2")
    (paths.polish_chapters / f"{sid}.xhtml").write_text(_draft("ch2"), "utf-8")

    assert not jobs._polish_chapter_failed(paths, sid)
    jobs._mark_polish_chapter_failed(paths, sid, "provider 500")
    assert jobs._polish_chapter_failed(paths, sid)
    jobs._clear_polish_chapter_failed(paths, sid)
    assert not jobs._polish_chapter_failed(paths, sid)
    # Idempotent: clearing an absent stamp must not raise.
    jobs._clear_polish_chapter_failed(paths, sid)

    # All three resume checks consult the stamp: the realtime loop, the batch
    # submit (so a stamped chapter is re-submitted rather than skipped, which
    # would leave finalize with no blocks to apply), and batch finalize.
    for fn in (
        jobs._run_polish_chapter_loop_and_build,
        jobs.finalize_polish_batch_job,
    ):
        src = inspect.getsource(fn)
        assert "_polish_chapter_failed(paths, sid)" in src, fn.__name__
