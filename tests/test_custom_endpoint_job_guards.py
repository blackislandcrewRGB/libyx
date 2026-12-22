"""Job-level guards for a custom endpoint: what it may run, and what it may not.

The feature shipped scoped to realtime translate (D-237), and three entry points
refused polish outright. D-258 lifted that: polish and translate share one wire
helper (`translator._post_blocks_to_llm`), so polish asks nothing of an unknown
server that translation does not already ask, and polish writes
`polish_output.epub` alongside the translation rather than over it. See
docs/POLISH_CUSTOM_ENDPOINT_INVESTIGATION.md.

What survives that change is the part that was never about scoping:

  * **Batch still refuses**, and refuses *with the real reason*. A custom id is
    outside `MODELS`, so `find_model() is None` blocks it either way — but
    "Unknown model id: custom/qwen3:8b" reads as a typo, not as "batch discounts
    need a built-in model". Asserted on the message, not just the failure.
  * **Every polish entry point now pre-flights a custom id.** `find_model()`
    returns None for one, so the ordinary liveness check skips it entirely, and a
    local server that is simply not running surfaces as a job that looks hung:
    connection-refused reads as retryable, so each call burns the full 10/30/60 s
    backoff. That is the single most common failure of this feature class, and
    the one-chapter polish preview is the button the local-model warning points
    at — so it is the most likely place to meet it.

Run with: python3 -m pytest tests/test_custom_endpoint_job_guards.py -v
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

_CUSTOM = "custom/qwen3:8b"


@pytest.fixture
def book(tmp_path):
    """A minimal real EPUB on disk under a BookPaths rooted in tmp_path."""
    from app.storage import BookPaths

    epub_id = "guard-book"
    root = tmp_path / epub_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "source.epub").write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", f"html/ch{i}.xhtml", f"Kapitel {i}") for i in (1, 2)
        ]),
    )
    return BookPaths(epub_id=epub_id, root=root)


@pytest.fixture
def polishable(book):
    """`book`, plus the two artifacts source-aware polish requires up front —
    a translated chapter and a glossary. Without them the job fails on those
    checks and never reaches the code under test."""
    book.chapters.mkdir(parents=True, exist_ok=True)
    (book.chapters / "ch1.xhtml").write_text(
        "<html><body><p>Kapitel ett.</p></body></html>", encoding="utf-8")
    book.glossary.write_text("{}", encoding="utf-8")
    return book


def _fail_reason(runner, job_id, book, coro_factory) -> str:
    """Run a job expected to fail; return the error recorded on job state.

    The jobs resolve their own paths through `book_paths(epub_id)`, which reads
    the real WORK_DIR — patched here so the fixture's book is what they find.
    """
    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=book):
            with pytest.raises(RuntimeError):
                await coro_factory()
        return await runner.get_state(job_id)

    state = asyncio.run(_run())
    return str(state.get("error") or "")


def _reaches_preflight(runner, book, coro_factory) -> list:
    """Run a job until `assert_models_live` fires, and return what it was asked
    to check. A sentinel exception is the only honest way to observe this: the
    call sites deliberately fail open, so a stubbed no-op would let a job with
    NO preflight pass this test just as happily as one with a preflight."""
    seen: list = []

    async def _boom(models, **kwargs):
        seen.append(models)
        raise AssertionError("reached preflight")

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=book), \
             patch("app.jobs.assert_models_live", side_effect=_boom):
            with pytest.raises(AssertionError, match="reached preflight"):
                await coro_factory()

    asyncio.run(_run())
    return seen


# ── polish is no longer refused (D-258) ──────────────────────────────────────


def test_preview_polish_on_a_custom_endpoint_runs(book, make_runner):
    """polish_model=None is the reachable case, not a contrived one: the
    preview's polish select defaults to empty ("same as translate model"), so
    the custom id arrives by inheritance. It used to be refused here."""
    from app import jobs

    runner = make_runner()
    seen = _reaches_preflight(
        runner, book,
        lambda: jobs.preview_chapter_job(
            runner, "pv-1", book.epub_id, "Swedish", _CUSTOM,
            enable_glossary=False, enable_polish=True, polish_model=None,
        ),
    )
    assert seen == [[(_CUSTOM, "custom")]]


def test_full_polish_on_a_custom_endpoint_runs_and_is_preflighted(polishable, make_runner):
    """The gate `polish_book_job_source_aware` called "the only authoritative
    place to say no" is gone — and the preflight that replaced it has to name
    the custom provider itself, because find_model() cannot."""
    from app import jobs

    runner = make_runner()
    seen = _reaches_preflight(
        runner, polishable,
        lambda: jobs.polish_book_job_source_aware(
            runner, "po-1", polishable.epub_id, "Swedish", "standard", _CUSTOM,
        ),
    )
    assert seen == [[(_CUSTOM, "custom")]]


def test_the_one_chapter_polish_preview_is_preflighted(polishable, make_runner):
    """The warning tells the user to polish one chapter first, so this is the
    first call a new endpoint gets. It had no preflight of any kind."""
    from app import jobs

    runner = make_runner()
    seen = _reaches_preflight(
        runner, polishable,
        lambda: jobs.polish_preview_job(
            runner, "pp-1", polishable.epub_id, "Swedish", _CUSTOM,
        ),
    )
    assert seen == [[(_CUSTOM, "custom")]]


def test_a_built_in_polish_model_is_not_probed_by_the_preview(polishable, make_runner):
    """The new preflight is custom-only on purpose. A live probe on every
    one-chapter preview would be a request the user never asked for, and
    built-in ids are already covered at the full-run entry points."""
    from app import jobs

    runner = make_runner()
    probed: list = []

    # Records rather than raises. A raising mock cannot prove a call did NOT
    # happen — it only proves the job did not reach it, which every unrelated
    # early failure would satisfy just as well (D-255).
    async def _record(models, **kwargs):
        probed.append(models)
        return []

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=polishable), \
             patch("app.jobs.assert_models_live", side_effect=_record):
            # This minimal fixture has no spine-matched chapter files, so the
            # job fails further down. What it fails on is not the point —
            # whether it probed on the way there is.
            with pytest.raises(RuntimeError):
                await jobs.polish_preview_job(
                    runner, "pp-2", polishable.epub_id, "Swedish",
                    "claude-sonnet-4-6",
                )

    asyncio.run(_run())
    assert probed == []


# ── batch still refuses, and says why ────────────────────────────────────────


def test_batch_translate_names_the_real_reason(book, make_runner):
    from app import jobs

    runner = make_runner()
    reason = _fail_reason(
        runner, "bt-1", book,
        lambda: jobs.translate_book_batch_job(
            runner, job_id="bt-1", epub_id=book.epub_id,
            target_language="Swedish", model=_CUSTOM, glossary_mode="off",
        ),
    )
    assert "Batch discounts are only available on the built-in models" in reason
    assert "Unknown model id" not in reason


def test_batch_polish_still_refuses_a_custom_endpoint(polishable, make_runner):
    """Opening realtime polish must not open the batch door with it — that one
    is a provider-side discount the endpoint genuinely cannot offer."""
    from app import jobs

    runner = make_runner()
    reason = _fail_reason(
        runner, "bp-1", polishable,
        lambda: jobs.polish_book_batch_job(
            runner, "bp-1", polishable.epub_id, "Swedish", "standard", _CUSTOM,
        ),
    )
    assert "Batch discounts are only available on the built-in models" in reason
    assert "Unknown model id" not in reason
