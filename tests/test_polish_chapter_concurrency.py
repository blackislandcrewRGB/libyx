"""Chapter-level concurrency in the realtime POLISH loop (D-390).

The polish twin of D-385's translate waves: fill up to N chapters, run them
together, fold every outcome in spine order, then start the next N.

What makes polish the easier half is what these tests are mostly about. D-385
had to invent a fixed style anchor because `prev_summary` chains each chapter to
its predecessor's tail; the polish loop has never had a continuity chain, so
every chapter's prompt is built from its own draft, its own source and its own
critic feedback. There is nothing order-dependent to preserve — which means the
properties worth pinning are the BOOKKEEPING ones, where a wave really can go
wrong:

  * N == 1 goes through the same code with a wave of one, so the serial path
    cannot drift into a second implementation.
  * Outcomes fold in SPINE order however the network finished, so the failed
    indices, the failed names and the book-level diff read the same every run.
  * A cancel reports chapters actually finished, never chapters dispatched.
  * The per-chapter usage binding is made inside each coroutine, or one
    chapter's tokens get billed to another.

Run with: pytest tests/test_polish_chapter_concurrency.py -v
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

_DEEPSEEK = "deepseek/deepseek-v4-pro"
# A model the concurrency gate does NOT admit, so the wave must collapse to one
# chapter at a time. This was `mistral/mistral-large-latest` until Mistral was
# admitted alongside DeepSeek, at which point the test kept its name and stopped
# testing what it said — hence the assertion below rather than a bare constant:
# whoever admits Anthropic next gets told here instead of debugging a wave that
# suddenly runs four wide in a test called "degrades to one".
_SERIAL_MODEL = "claude-sonnet-5"


def _draft(cid: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f'<head><title>{cid}</title></head>'
        f'<body><p>Utkast for {cid}.</p></body></html>'
    )


def _setup_book(tmp_path: Path, n: int):
    from app.storage import BookPaths

    chapters = [f"ch{i}" for i in range(1, n + 1)]
    epub_id = "polish-conc"
    book_root = tmp_path / "work" / epub_id
    # exist_ok: a resume test drives the same book twice in one tmp_path, and
    # the second run must find the first run's polish_chapters/ still there.
    book_root.mkdir(parents=True, exist_ok=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks(
            [("bodymatter", f"html/{c}.xhtml", f"Kapitel {c}") for c in chapters]
        )
    )
    (book_root / "meta.json").write_text(
        json.dumps({"epub_id": epub_id, "title": "T", "author": "A",
                    "language": "en", "filename": "t.epub"}),
        encoding="utf-8",
    )
    paths = BookPaths(epub_id=epub_id, root=book_root)
    doc_items = [
        (c, f"html/{c}.xhtml", _draft(c).encode("utf-8")) for c in chapters
    ]
    return epub_id, paths, book_root / "source.epub", doc_items, chapters


class _Recorder:
    """Stands in for polish_chapter_blocks and records what the loop did.

    Counts entries/exits to measure real overlap, and yields control several
    times per call so concurrent calls interleave instead of each running to
    completion before the next begins.
    """

    def __init__(self, *, fail: set[str] | None = None,
                 raise_on: dict[str, BaseException] | None = None,
                 delays: dict[str, int] | None = None,
                 changed: set[str] | None = None):
        self.calls: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.completed: list[str] = []
        self.usage_ctx: dict[str, object] = {}
        self._fail = fail or set()
        self._raise_on = raise_on or {}
        self._delays = delays or {}
        self._changed = changed

    async def __call__(self, *_args, **kwargs):
        from app.translator import _usage_log_ctx

        xhtml = kwargs["xhtml_bytes"].decode("utf-8")
        cid = xhtml.split("<title>")[1].split("</title>")[0]
        self.calls.append(cid)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        # Read INSIDE the coroutine, after the awaits below have let every
        # sibling start: a binding made in the walk would be shared by the whole
        # wave and this is the only place that can tell.
        try:
            for _ in range(self._delays.get(cid, 3)):
                await asyncio.sleep(0)
            self.usage_ctx[cid] = _usage_log_ctx.get()
            if cid in self._raise_on:
                raise self._raise_on[cid]
            if cid in self._fail:
                raise RuntimeError(f"mock failure for {cid}")
            self.completed.append(cid)
            changes = []
            if self._changed is None or cid in self._changed:
                changes = [_change(cid)]
            return _draft(cid).replace("Utkast", "Polerad"), changes
        finally:
            self.in_flight -= 1


def _change(cid: str):
    from app.critic import PolishBlockChange

    return PolishBlockChange(
        block_id=0,
        before_html=f"<p>Utkast for {cid}.</p>",
        after_html=f"<p>Polerad for {cid}.</p>",
    )


def _drive(tmp_path, make_runner, *, chapters: int, concurrency, rec: _Recorder,
           model: str = _DEEPSEEK, cancel_after: int | None = None):
    """Run the real polish chapter loop. Returns (result, state_writes)."""
    from app import jobs

    epub_id, paths, source_path, doc_items, names = _setup_book(tmp_path, chapters)
    writes: list[dict] = []

    async def _go():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **fields):
            # SNAPSHOT the lists — the loop passes its live accumulators by
            # reference, so holding the reference would show every recorded
            # write the FINAL contents and make an ordering test always pass.
            writes.append({
                k: (list(v) if isinstance(v, list) else v)
                for k, v in fields.items()
            })
            return await original(job_id_, **fields)

        runner.set_state = spy  # type: ignore[method-assign]

        cancelled = {"n": 0}
        real_is_cancelled = runner.is_cancelled

        async def _cancel_spy(job_id_):
            if cancel_after is None:
                return await real_is_cancelled(job_id_)
            cancelled["n"] += 1
            return cancelled["n"] > cancel_after

        runner.is_cancelled = _cancel_spy  # type: ignore[method-assign]

        return await jobs._run_polish_chapter_loop_and_build(
            runner=runner,
            job_id="polish-conc-test",
            epub_id=epub_id,
            target_language="svenska",
            intensity="standard",
            model=model,
            custom_instructions="",
            glossary_dict=None,
            doc_items=doc_items,
            chapter_labels=[f"Kapitel {c}" for c in names],
            source_by_chapter_id=None,
            structural_source_path=source_path,
            landmarks_map={},
            chapter_concurrency=concurrency,
        )

    with (
        patch("app.jobs.book_paths", return_value=paths),
        patch("app.jobs.polish_chapter_blocks", new=rec),
        patch("app.jobs._run_critic_for_all_chapters",
              new=AsyncMock(return_value={})),
        patch("app.jobs._try_inject_colophon"),
        patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
        patch("app.jobs.epub_safe_write"),
        patch("app.jobs._try_normalize_asterisks", return_value=None),
        patch("app.jobs._post_normalize_finalise", return_value=None),
        patch("app.jobs._save_polish_summary"),
        patch("app.jobs._emit_single_pass_calibration",
              new=AsyncMock(return_value=None)),
    ):
        return asyncio.run(_go()), writes, paths


# ── N == 1: unchanged ────────────────────────────────────────────────────────


def test_one_at_a_time_never_overlaps(tmp_path: Path, make_runner) -> None:
    """The default must be untouched: anybody who never opens the control sees
    exactly the loop that shipped."""
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=6, concurrency=1, rec=rec)

    assert rec.max_in_flight == 1
    assert rec.calls == [f"ch{i}" for i in range(1, 7)]


def test_none_means_one(tmp_path: Path, make_runner) -> None:
    """An older frontend sends no field at all; `.get()` yields None."""
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=4, concurrency=None, rec=rec)

    assert rec.max_in_flight == 1


def test_an_unadmitted_model_degrades_to_one(tmp_path: Path, make_runner) -> None:
    """The value is saved per user and travels with the JOB, so it routinely
    meets a model it was not chosen for — and must survive that."""
    from app.translator import _CHAPTER_PARALLEL_PROVIDERS, _provider_from_model

    assert _provider_from_model(_SERIAL_MODEL) not in _CHAPTER_PARALLEL_PROVIDERS, (
        f"{_SERIAL_MODEL} is now an admitted provider, so it no longer proves "
        f"anything here — pick one outside {sorted(_CHAPTER_PARALLEL_PROVIDERS)}"
    )
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=6, concurrency=8, rec=rec,
           model=_SERIAL_MODEL)

    assert rec.max_in_flight == 1


# ── N > 1: the wave ──────────────────────────────────────────────────────────


def test_chapters_really_do_overlap(tmp_path: Path, make_runner) -> None:
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=8, concurrency=4, rec=rec)

    assert rec.max_in_flight == 4
    assert sorted(rec.completed) == sorted(f"ch{i}" for i in range(1, 9))


def test_a_wave_never_exceeds_its_size(tmp_path: Path, make_runner) -> None:
    """Waves, not a pipeline: the point is that an outage can only be hammered
    by at most N-1 siblings, which requires the ceiling to hold exactly."""
    rec = _Recorder(delays={"ch1": 9, "ch5": 9})
    _drive(tmp_path, make_runner, chapters=12, concurrency=3, rec=rec)

    assert rec.max_in_flight == 3


def test_the_last_partial_wave_still_runs(tmp_path: Path, make_runner) -> None:
    """7 chapters at N=4 is one full wave and one of three — the leftover flush
    after the walk is what stops the tail of a book being silently dropped."""
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=7, concurrency=4, rec=rec)

    assert sorted(rec.completed) == sorted(f"ch{i}" for i in range(1, 8))


def test_the_resolved_size_is_published_once(tmp_path: Path, make_runner) -> None:
    """The row carries what the run ACTUALLY did, not what was asked for."""
    rec = _Recorder()
    _res, writes, _paths = _drive(tmp_path, make_runner, chapters=4,
                                  concurrency=2, rec=rec)

    published = [w["chapter_concurrency"] for w in writes
                 if "chapter_concurrency" in w]
    assert published == [2]


def test_a_serial_run_publishes_no_size(tmp_path: Path, make_runner) -> None:
    rec = _Recorder()
    _res, writes, _paths = _drive(tmp_path, make_runner, chapters=4,
                                  concurrency=1, rec=rec)

    assert not [w for w in writes if "chapter_concurrency" in w]


# ── bookkeeping: the part a wave can really break ────────────────────────────


def test_failures_fold_in_spine_order_not_finish_order(
    tmp_path: Path, make_runner,
) -> None:
    """The whole reason `_flush` sorts. ch4 finishes long before ch2, so a fold
    in completion order would list the failures backwards — and `failed_indices`
    drives which grid tiles go red."""
    rec = _Recorder(fail={"ch2", "ch4"}, delays={"ch2": 12, "ch4": 1})
    _res, writes, _paths = _drive(tmp_path, make_runner, chapters=4,
                                  concurrency=4, rec=rec)

    final = [w["failed_indices"] for w in writes if "failed_indices" in w][-1]
    assert final == [1, 3], "0-based spine order, not the order they finished"


def test_failed_names_use_the_labels_in_spine_order(
    tmp_path: Path, make_runner,
) -> None:
    rec = _Recorder(fail={"ch1", "ch3"}, delays={"ch1": 12})
    result, _writes, _paths = _drive(tmp_path, make_runner, chapters=4,
                                     concurrency=4, rec=rec)

    warning = result.get("warning") or {}
    names = warning.get("chapter_names") or warning.get("chapters") or []
    if names:
        assert names == ["Kapitel ch1", "Kapitel ch3"], names


def test_a_failed_chapter_is_stamped_even_inside_a_wave(
    tmp_path: Path, make_runner,
) -> None:
    """F3 must survive the rewrite: the draft lands on the path whose existence
    means 'already polished', so without the stamp a re-run skips it."""
    from app.storage import safe_id

    rec = _Recorder(fail={"ch3"})
    _res, _writes, paths = _drive(tmp_path, make_runner, chapters=6,
                                  concurrency=3, rec=rec)

    assert (paths.polish_chapters / f"{safe_id('ch3')}.failed.json").exists()
    for ok in ("ch1", "ch2", "ch4", "ch5", "ch6"):
        assert not (paths.polish_chapters / f"{safe_id(ok)}.failed.json").exists()


def test_the_book_diff_is_assembled_in_spine_order(
    tmp_path: Path, make_runner,
) -> None:
    """`all_chapter_diffs` is written out as the book-level polish diff, so a
    fold in finish order would shuffle the reader's before/after list."""
    rec = _Recorder(delays={"ch1": 14, "ch2": 8})
    _res, _writes, paths = _drive(tmp_path, make_runner, chapters=4,
                                  concurrency=4, rec=rec)

    diff = (paths.root / "polish_diff.md").read_text("utf-8")
    positions = [diff.find(f"Polerad for ch{i}.") for i in range(1, 5)]
    assert all(p >= 0 for p in positions), positions
    assert positions == sorted(positions), "chapters out of spine order in the diff"


def test_every_chapter_gets_its_own_usage_binding(
    tmp_path: Path, make_runner,
) -> None:
    """`asyncio.gather` copies the context at Task creation, so a binding made
    in the walk would be shared by the whole wave and bill one chapter's tokens
    to another. The recorder reads the contextvar after its siblings have all
    started, which is the only moment the mistake is visible."""
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=6, concurrency=6, rec=rec)

    seen = {cid: ctx[1] for cid, ctx in rec.usage_ctx.items() if ctx}
    assert seen == {f"ch{i}": f"ch{i}" for i in range(1, 7)}, seen


# ── the grid (D-388's lesson, inherited) ─────────────────────────────────────


def test_no_chapter_is_called_done_before_its_file_exists(
    tmp_path: Path, make_runner,
) -> None:
    """THE regression this whole section exists for.

    The grid has two rules and picks by whether `done_indices` arrived. Without
    it, it falls back to one pointer — and `current_chapter` is the chapter
    DISPATCHED, so a wave of N paints its other N-1 members green while they are
    still being polished. Measured on translate before D-388: three tiles green
    one, two and four minutes before their files existed.

    This asserts the engine's side of the contract: at no moment may the
    published done-set name a chapter whose file is not yet on disk.
    """
    from app.storage import safe_id

    seen: list[tuple[list[int], set[str]]] = []
    rec = _Recorder(delays={"ch2": 14, "ch5": 14})

    def _snapshot(paths_, fields):
        if "done_indices" not in fields:
            return
        on_disk = {
            p.stem for p in paths_.polish_chapters.glob("*.xhtml")
        }
        seen.append((list(fields["done_indices"]), on_disk))

    from app import jobs

    epub_id, paths, source_path, doc_items, names = _setup_book(tmp_path, 8)

    async def _go():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **fields):
            _snapshot(paths, fields)
            return await original(job_id_, **fields)

        runner.set_state = spy  # type: ignore[method-assign]
        return await jobs._run_polish_chapter_loop_and_build(
            runner=runner, job_id="grid-test", epub_id=epub_id,
            target_language="svenska", intensity="standard", model=_DEEPSEEK,
            custom_instructions="", glossary_dict=None, doc_items=doc_items,
            chapter_labels=[f"Kapitel {c}" for c in names],
            source_by_chapter_id=None, structural_source_path=source_path,
            landmarks_map={}, chapter_concurrency=4,
        )

    with (
        patch("app.jobs.book_paths", return_value=paths),
        patch("app.jobs.polish_chapter_blocks", new=rec),
        patch("app.jobs._run_critic_for_all_chapters",
              new=AsyncMock(return_value={})),
        patch("app.jobs._try_inject_colophon"),
        patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
        patch("app.jobs.epub_safe_write"),
        patch("app.jobs._try_normalize_asterisks", return_value=None),
        patch("app.jobs._post_normalize_finalise", return_value=None),
        patch("app.jobs._save_polish_summary"),
        patch("app.jobs._emit_single_pass_calibration",
              new=AsyncMock(return_value=None)),
    ):
        asyncio.run(_go())

    assert seen, "the loop never published a done-set"
    stems = [safe_id(c) for c in names]
    for published, on_disk in seen:
        for i in published:
            assert stems[i] in on_disk, (
                f"chapter {names[i]} was called done while its file did not "
                f"exist (published={published}, on disk={sorted(on_disk)})"
            )


def test_the_done_set_holds_every_chapter_that_landed(
    tmp_path: Path, make_runner,
) -> None:
    """Eight chapters, one of which fails: the other seven are on disk and must
    all be in the set, in spine order and with no gaps."""
    rec = _Recorder(fail={"ch3"})
    _res, writes, _paths = _drive(tmp_path, make_runner, chapters=8,
                                  concurrency=4, rec=rec)

    final = [w["done_indices"] for w in writes if "done_indices" in w][-1]
    assert sorted(final) == [0, 1, 3, 4, 5, 6, 7], final
    assert final == sorted(final), "the set is built in spine order"


def test_a_failed_chapter_is_never_in_the_done_set(
    tmp_path: Path, make_runner,
) -> None:
    """The grid refuses to override a failed tile, but the engine must not ask
    it to — a chapter in both lists is a contradiction on the wire."""
    rec = _Recorder(fail={"ch2", "ch6"})
    _res, writes, _paths = _drive(tmp_path, make_runner, chapters=8,
                                  concurrency=4, rec=rec)

    done = set([w["done_indices"] for w in writes if "done_indices" in w][-1])
    failed = set([w["failed_indices"] for w in writes if "failed_indices" in w][-1])
    assert not (done & failed), (done, failed)
    assert failed == {1, 5}, failed


def test_skipped_and_resumed_chapters_reach_the_done_set(
    tmp_path: Path, make_runner,
) -> None:
    """Polish publishes no `skipped_indices`, so a skipped tile has no other way
    to stop being drawn as running. Its draft IS on disk — which is exactly what
    the set means."""
    from app.storage import safe_id

    # Run 1 leaves every chapter on disk; run 2 resumes over all of them.
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=4, concurrency=2, rec=rec)

    rec2 = _Recorder()
    _res, writes, paths = _drive(tmp_path, make_runner, chapters=4,
                                 concurrency=2, rec=rec2)

    assert rec2.calls == [], "run 2 should have resumed, not re-polished"
    final = [w["done_indices"] for w in writes if "done_indices" in w][-1]
    assert sorted(final) == [0, 1, 2, 3], final
    assert all(
        (paths.polish_chapters / f"{safe_id(c)}.xhtml").exists()
        for c in [f"ch{i}" for i in range(1, 5)]
    )


# ── cancel ───────────────────────────────────────────────────────────────────


def test_cancel_reports_chapters_finished_not_dispatched(
    tmp_path: Path, make_runner,
) -> None:
    """`idx - 1` counts the WALK, and the walk leads the finished count whenever
    a wave is part-filled. The cancel must land mid-fill for the two numbers to
    differ at all: at N=3, cancelling on the 6th chapter means one wave of three
    is on disk and two more were walked into `pending` but never dispatched —
    so the honest answer is 3 and `idx - 1` would say 5.

    A cancel on a wave BOUNDARY (say the 4th chapter at N=3) has both numbers
    agreeing, which is why an earlier version of this test could not tell a
    correct loop from a broken one.
    """
    rec = _Recorder()
    result, _writes, _paths = _drive(tmp_path, make_runner, chapters=12,
                                     concurrency=3, rec=rec, cancel_after=5)

    assert result["status"] == "cancelled"
    assert len(rec.completed) == 3, rec.completed
    assert result["chapters_completed"] == 3, result
    # And the row the screen reads agrees with the number the caller returns.
    assert result["chapters_completed"] == len(rec.completed)


# ── fatal errors still kill the job ──────────────────────────────────────────


def test_a_fatal_error_inside_a_wave_ends_the_job(
    tmp_path: Path, make_runner,
) -> None:
    """D-021's fatal class fails every chapter identically, so swallowing it
    per-chapter walks the whole book and ships an EPUB identical to its input.
    `_flush` re-raises what escaped a chapter before folding anything in."""
    from app import jobs

    class _Fatal(Exception):
        pass

    rec = _Recorder(raise_on={"ch2": _Fatal("bad api key")})
    with patch.object(jobs, "_FATAL_TRANSLATION_ERRORS", (_Fatal,)):
        with pytest.raises(_Fatal):
            _drive(tmp_path, make_runner, chapters=8, concurrency=4, rec=rec)
