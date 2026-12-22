"""A paid batch whose SQLite row was never written must not be unreachable.

WHAT THIS PROTECTS. Submit writes the batch in two places: `batch_metadata.json`
on disk (the mirror, written first and deliberately, so a SIGTERM between
submit and bookkeeping cannot lose the provider's batch id) and the
`batch_state` row in SQLite (what the poll loop actually reads). Anything that
lands between them — force-quit, OOM, or `set_batch_state` itself raising on a
locked database or a full disk — leaves a fully-paid whole-book batch recorded
only on disk.

Nothing scans the mirror. `poll_batch_jobs` and `_dispatch_startup_resume` both
read `scan_active_batches()`, which is the table. `finalize_batch_job` does hold
restore-from-mirror logic, but it is dispatched off a row, so a book with no row
never reaches it.

The one code path that DOES read the mirror is the resubmit-skip, and it is the
path a resumed book takes: `runner.start()` turns the orphaned `running` job
into `interrupted`, the user restarts the book, and the skip correctly finds the
mirror and refuses to bill a second batch. It then wrote the *job* row and
returned — telling the UI a batch was in flight while leaving the poller with
nothing to poll. Refusing to re-bill on the mirror's word and refusing to
restore from it in the same breath is the inconsistency these tests close.

WHY THE SKIP AND NOT A STARTUP SCAN. The other direction the sweep offered was
to walk the mirrors at boot. That is unsafe as the mirrors stand: the translate
finalizer writes `status="finalized"` to `batch_state` only (`app/jobs.py`,
`finalize_batch_job`'s terminal write) and never back to disk, so the mirror of
every completed translate book still reads `"status": "submitted"` forever. A
boot scan would resurrect the entire finished library into the poll loop and on
into finalize. It could be guarded on "restore only when no row exists" — which
is precisely the condition the resubmit-skip is already standing on, reached
without a per-book directory walk on every start.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


_TRANSLATED = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>K</title></head>'
    "<body><p>Redan oversatt.</p></body></html>"
).encode("utf-8")


def _book(tmp_path: Path, epub_id: str):
    """A book on disk with one translated chapter, as after a translate run."""
    from app.storage import BookPaths

    root = tmp_path / epub_id
    root.mkdir(parents=True)
    (root / "source.epub").write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Kapitel 1")]),
    )
    (root / "meta.json").write_text(json.dumps({
        "filename": "b.epub", "epub_id": epub_id,
        "uploaded_at": "2026-01-01T00:00:00",
        "output_filename": "A - B (Swedish).epub",
    }))
    paths = BookPaths(epub_id=epub_id, root=root)
    paths.chapters.mkdir(parents=True, exist_ok=True)
    (paths.chapters / "ch1.xhtml").write_bytes(_TRANSLATED)
    return paths


def _strand(paths, *, kind: str, job_id: str, pbid: str = "batch_paid") -> None:
    """Write the mirror a submit leaves behind, and nothing else.

    This is the exact minimal payload the early pre-bookkeeping write emits —
    the one that exists specifically to survive the window this test is about.
    """
    from app.storage import save_batch_metadata

    meta = {
        "epub_id": paths.epub_id,
        "job_id": job_id,
        "provider": "mistral",
        "provider_batch_id": pbid,
        "model": "mistral/mistral-large-latest",
        "target_language": "svenska",
        "custom_id_map": {"c1": "ch1"},
        "status": "submitted",
        "submitted_at": 1_700_000_000.0,
    }
    if kind == "polish":
        meta["kind"] = "polish"
        meta["intensity"] = "light"
    save_batch_metadata(paths, meta)


# ── translate ───────────────────────────────────────────────────────────────

def test_translate_resume_restores_the_row_it_refuses_to_rebill(
        tmp_path: Path, make_runner):
    """The skip must leave the poll loop something to poll."""
    from app import jobs

    paths = _book(tmp_path, "strand-t")
    _strand(paths, kind="translate", job_id="t-job")
    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job",
                   side_effect=AssertionError("must not re-bill a paid batch")):
            result = await jobs.translate_book_batch_job(
                runner, job_id="t-job", epub_id=paths.epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="single",
            )
        return result, await runner.scan_active_batches()

    result, active = asyncio.run(_run())

    assert result.get("skipped_resubmit") is True, "sanity: the skip must fire"
    assert [r["epub_id"] for r in active] == ["strand-t"], (
        "the batch is paid for and recorded on disk, but scan_active_batches — "
        "the only source the poll loop and startup resume read — does not see "
        "it, so nothing will ever fetch it"
    )
    row = active[0]
    assert row["provider_batch_id"] == "batch_paid"
    assert row["status"] == "submitted"
    assert row["job_id"] == "t-job", "finalize dispatch needs the job id"


def test_translate_resume_does_not_disturb_an_existing_row(
        tmp_path: Path, make_runner):
    """Restore is for the missing-row case only.

    A live row carries poll bookkeeping the mirror does not have — `poll_step`,
    `next_check_at`, `batch_progress`, `last_provider_status`. Overwriting it
    from the stale mirror on every resume would reset the backoff ladder and
    drop the counts the progress box reads.
    """
    from app import jobs

    paths = _book(tmp_path, "strand-t2")
    _strand(paths, kind="translate", job_id="t2-job")
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "strand-t2", job_id="t2-job", status="polling", kind="translate",
            provider="mistral", provider_batch_id="batch_paid",
            poll_step=4, next_check_at=99_999.0,
        )
        with patch("app.jobs.book_paths", return_value=paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job",
                   side_effect=AssertionError("must not re-bill a paid batch")):
            await jobs.translate_book_batch_job(
                runner, job_id="t2-job", epub_id=paths.epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="single",
            )
        return dict(await runner.get_batch_state("strand-t2") or {})

    row = asyncio.run(_run())
    assert row["status"] == "polling"
    assert int(row["poll_step"]) == 4, "the backoff ladder was reset"
    assert float(row["next_check_at"]) == 99_999.0


# ── polish ──────────────────────────────────────────────────────────────────

def test_polish_resume_restores_the_row_it_refuses_to_rebill(
        tmp_path: Path, make_runner):
    """Same hole, same shape, on the polish submit-skip."""
    from app import jobs

    paths = _book(tmp_path, "strand-p")
    _strand(paths, kind="polish", job_id="p-job")
    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs._submit_mistral_polish_batch",
                   side_effect=AssertionError("must not re-bill a paid batch")):
            result = await jobs.polish_book_batch_job(
                runner, job_id="p-job", epub_id=paths.epub_id,
                target_language="svenska", intensity="light",
                model="mistral/mistral-large-latest",
            )
        return result, await runner.scan_active_batches()

    result, active = asyncio.run(_run())

    assert result.get("skipped_resubmit") is True, "sanity: the skip must fire"
    assert [r["epub_id"] for r in active] == ["strand-p"]
    assert active[0]["kind"] == "polish", (
        "a restored polish row that says `translate` is worse than no row: "
        "the finalize dispatch would hand it to the translate finalizer, "
        "which skips every already-translated chapter and overwrites the "
        "polish destination with the unpolished draft"
    )


def test_a_mirror_without_a_batch_id_restores_nothing(
        tmp_path: Path, make_runner):
    """Guard the guard: only a mirror naming a real provider batch is money.

    A partial or hand-edited mirror with no `provider_batch_id` must not
    conjure a row for a batch that does not exist at the provider.
    """
    from app import jobs
    from app.storage import save_batch_metadata

    paths = _book(tmp_path, "strand-n")
    save_batch_metadata(paths, {"epub_id": "strand-n", "status": "submitted"})
    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job",
                   side_effect=RuntimeError("stop here")):
            with pytest.raises(Exception):
                await jobs.translate_book_batch_job(
                    runner, job_id="n-job", epub_id=paths.epub_id,
                    target_language="svenska",
                    model="mistral/mistral-large-latest",
                    glossary_mode="single",
                )
        return await runner.scan_active_batches()

    assert asyncio.run(_run()) == []
