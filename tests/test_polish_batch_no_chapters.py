"""Regression: when polish_book_batch_job has nothing to polish, it must stamp
output_path so the frontend download button works.

J-H01: previously status="complete" was stamped without output_path, leaving
the frontend with a completion event and no file to download.

This test exercises the early-return path directly via a patched
_build_polish_chapter_specs → [] with the minimum working fake epub setup.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.job_runner import JobRunner
from app.storage import BookPaths


def _run(coro):
    return asyncio.run(coro)


def _make_runner():
    r = JobRunner(":memory:")
    return r


def _safe_id(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", name) or "chapter"
    suffix = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
    return f"{sanitized}_{suffix}"


def _fake_book(chapter_id: str = "chapter01"):
    """Minimal ebooklib book mock with one ITEM_DOCUMENT item."""
    item = MagicMock()
    item.get_id.return_value = chapter_id
    item.get_name.return_value = f"{chapter_id}.xhtml"
    item.get_content.return_value = b"<html><body><p>source</p></body></html>"

    book = MagicMock()
    book.get_items_of_type.return_value = [item]
    book.spine = []
    book.language = ""
    return book


def test_no_chapters_complete_has_output_path(tmp_path):
    """When all chapters are skipped (empty chapter_specs), status=complete must
    include output_path pointing to the translation output."""

    epub_id = "test-nospec"
    chapter_id = "chapter01"
    root = tmp_path / epub_id
    root.mkdir()
    (root / "source.epub").write_bytes(b"fake")
    (root / "glossary.json").write_text('{"names":[],"terms":[],"idiomatic_phrases":[]}')
    (root / "meta.json").write_text(json.dumps({
        "filename": "test.epub", "epub_id": epub_id, "uploaded_at": "2026-01-01T00:00:00",
        "output_filename": "Author - Test (Swedish).epub",
    }))
    # The name a translate run actually writes: resolve_output_path builds a
    # friendly filename and records it in meta as `output_filename`. This test
    # used to create `output.epub` instead — a name NOTHING in the pipeline has
    # written for a long time — so it proved the lookup worked on an artifact
    # that never exists, while every real book fell through to the non-terminal
    # "skipped" branch.
    output_epub = root / "Author - Test (Swedish).epub"
    output_epub.write_bytes(b"translated")

    fake_paths = BookPaths(epub_id=epub_id, root=root)
    fake_paths.polish_chapters.mkdir(parents=True, exist_ok=True)

    # Create the translated chapter file so _resolve_translated_chapter_path
    # finds it and doc_items is non-empty (needed to pass the pre-spec guard).
    fake_paths.chapters.mkdir(parents=True, exist_ok=True)
    (fake_paths.chapters / f"{_safe_id(chapter_id)}.xhtml").write_bytes(
        b"<html><body><p>translated</p></body></html>"
    )

    async def _inner():
        from app.jobs import polish_book_batch_job

        runner = _make_runner()
        await runner.start()

        with (
            patch("app.jobs.book_paths", return_value=fake_paths),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.safe_read_epub", return_value=_fake_book(chapter_id)),
            patch("app.jobs.read_nav_landmarks", return_value={}),
            patch("app.jobs._run_critic_for_all_chapters", return_value={}),
            patch("app.jobs._build_polish_chapter_specs", return_value=([], [], {})),
            patch("app.jobs.current_aggregator", return_value=None),
        ):
            try:
                await polish_book_batch_job(
                    runner,
                    job_id="job-nospec",
                    epub_id=epub_id,
                    target_language="Swedish",
                    intensity="standard",
                    model="claude-haiku-4-5-20251001",
                )
            except Exception:
                pass

        return await runner.get_state("job-nospec")

    state = _run(_inner())
    assert state, "state must not be empty — set_state was never called"
    # Exactly "complete", not "complete or skipped": the old either-or accepted
    # the outcome this test exists to rule out. "skipped" is absent from
    # is_terminal (src-tauri/src/lib.rs) and from the frontend's terminal check,
    # so a job ending there leaves the progress screen spinning forever.
    assert state.get("status") == "complete", (
        f"Expected complete when a translation output exists; "
        f"got {state.get('status')!r}"
    )
    assert state.get("output_path"), (
        "complete status must include output_path for download button"
    )
    assert str(output_epub) in state.get("output_path", ""), (
        f"output_path should reference the translation output; got {state['output_path']!r}"
    )


def test_no_chapters_copies_to_user_output_path(tmp_path):
    """When the user picked a save destination, the early-complete path
    (nothing to polish) copies the existing output there and reports it.

    Backlog #1: batch-polish previously ignored the user's chosen path.
    """
    epub_id = "test-nospec-copy"
    chapter_id = "chapter01"
    root = tmp_path / epub_id
    root.mkdir()
    (root / "source.epub").write_bytes(b"fake")
    (root / "glossary.json").write_text('{"names":[],"terms":[],"idiomatic_phrases":[]}')
    (root / "meta.json").write_text(json.dumps({
        "filename": "test.epub", "epub_id": epub_id, "uploaded_at": "2026-01-01T00:00:00",
        "output_filename": "Author - Test (Swedish).epub",
    }))
    output_epub = root / "Author - Test (Swedish).epub"
    output_epub.write_bytes(b"translated-bytes")

    fake_paths = BookPaths(epub_id=epub_id, root=root)
    fake_paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    fake_paths.chapters.mkdir(parents=True, exist_ok=True)
    (fake_paths.chapters / f"{_safe_id(chapter_id)}.xhtml").write_bytes(
        b"<html><body><p>translated</p></body></html>"
    )

    # User's chosen destination — outside the work dir, parent does not exist.
    user_dest = tmp_path / "Downloads" / "My Book (Polished).epub"

    async def _inner():
        from app.jobs import polish_book_batch_job

        runner = _make_runner()
        await runner.start()

        with (
            patch("app.jobs.book_paths", return_value=fake_paths),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.safe_read_epub", return_value=_fake_book(chapter_id)),
            patch("app.jobs.read_nav_landmarks", return_value={}),
            patch("app.jobs._run_critic_for_all_chapters", return_value={}),
            patch("app.jobs._build_polish_chapter_specs", return_value=([], [], {})),
            patch("app.jobs.current_aggregator", return_value=None),
        ):
            try:
                await polish_book_batch_job(
                    runner,
                    job_id="job-nospec-copy",
                    epub_id=epub_id,
                    target_language="Swedish",
                    intensity="standard",
                    model="claude-haiku-4-5-20251001",
                    output_path=user_dest,
                )
            except Exception:
                pass

        return await runner.get_state("job-nospec-copy")

    state = _run(_inner())
    assert user_dest.exists(), "polished output must be copied to the user's chosen path"
    assert user_dest.read_bytes() == b"translated-bytes"
    assert state.get("output_path") == str(user_dest), (
        f"output_path must point at the user destination; got {state.get('output_path')!r}"
    )


def _nothing_to_polish_state(tmp_path, epub_id: str, meta_extra: dict,
                             files: dict[str, bytes]):
    """Drive polish_book_batch_job into its empty-chapter_specs branch with the
    given meta fields and root-level files; return the terminal job state."""
    chapter_id = "chapter01"
    root = tmp_path / epub_id
    root.mkdir()
    (root / "source.epub").write_bytes(b"fake")
    (root / "glossary.json").write_text('{"names":[],"terms":[],"idiomatic_phrases":[]}')
    (root / "meta.json").write_text(json.dumps({
        "filename": "test.epub", "epub_id": epub_id,
        "uploaded_at": "2026-01-01T00:00:00", **meta_extra,
    }))
    for name, data in files.items():
        (root / name).write_bytes(data)

    fake_paths = BookPaths(epub_id=epub_id, root=root)
    fake_paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    fake_paths.chapters.mkdir(parents=True, exist_ok=True)
    (fake_paths.chapters / f"{_safe_id(chapter_id)}.xhtml").write_bytes(
        b"<html><body><p>translated</p></body></html>"
    )

    async def _inner():
        from app.jobs import polish_book_batch_job

        runner = _make_runner()
        await runner.start()
        with (
            patch("app.jobs.book_paths", return_value=fake_paths),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.safe_read_epub", return_value=_fake_book(chapter_id)),
            patch("app.jobs.read_nav_landmarks", return_value={}),
            patch("app.jobs._run_critic_for_all_chapters", return_value={}),
            patch("app.jobs._build_polish_chapter_specs", return_value=([], [], {})),
            patch("app.jobs.current_aggregator", return_value=None),
        ):
            try:
                await polish_book_batch_job(
                    runner, job_id=f"job-{epub_id}", epub_id=epub_id,
                    target_language="Swedish", intensity="standard",
                    model="claude-haiku-4-5-20251001",
                )
            except Exception:
                pass
        return await runner.get_state(f"job-{epub_id}")

    return _run(_inner())


def test_nothing_to_polish_and_no_output_ends_terminally(tmp_path):
    """Nothing to polish AND no file to hand back must end the job terminally.

    It used to end at status="skipped", which is absent from is_terminal
    (src-tauri/src/lib.rs) and from the frontend's terminal check — so the
    progress screen spun forever with no result and no way out. Nothing is
    submitted on this path, so failing costs the user nothing.
    """
    state = _nothing_to_polish_state(tmp_path, "nospec-nofile", {}, {})

    assert state.get("status") == "failed", (
        f"expected a terminal status; got {state.get('status')!r}"
    )
    assert state.get("error_key") == "error.polishNothingToDoNoEpub"
    assert "nothing was charged" in (state.get("error") or "")


def test_nothing_to_polish_finds_the_legacy_output_epub(tmp_path):
    """`output.epub` is a name nothing in the pipeline writes any more, but
    books old enough to carry it must still resolve — that is the only reason
    the fallback is kept below the two meta-recorded filenames."""
    state = _nothing_to_polish_state(
        tmp_path, "nospec-legacy", {}, {"output.epub": b"legacy"},
    )

    assert state.get("status") == "complete"
    assert state.get("output_path", "").endswith("output.epub")


def test_polish_no_output_failure_key_exists_in_en_json() -> None:
    """User-facing failure — its i18n key must resolve, or the dialog renders
    the raw key string."""
    en = json.loads(
        (Path(__file__).parent.parent / "src/i18n/locales/en.json")
        .read_text(encoding="utf-8"),
    )
    assert "error.polishNothingToDoNoEpub" in en
