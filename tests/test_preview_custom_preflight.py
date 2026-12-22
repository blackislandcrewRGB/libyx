"""The preview's pre-flight has to cover every pass the preview will run.

D-258 lifted the custom-endpoint block on polish and put a liveness probe on the
preview's *translate* model, for a stated reason: a local server that is simply
not running answers with connection-refused, which reads as retryable, so every
call burns the full 10/30/60 s backoff and a one-chapter preview looks hung
instead of naming the address.

Session 201: the same session made the preview's three secondary selects accept
`custom/…` ids (CUSTOM_SUB_SELECT_IDS in src/main.ts), so polish and the two
glossary models could reach an unprobed endpoint — a built-in translate model
plus a custom polish model was exactly that hole.

Built-in secondaries stay unprobed on purpose: they are covered at the full-run
entry points, and a live request per one-chapter preview is not something the
user asked for. So these tests pin both halves — what is probed AND what is not.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.glossary import FastGlossary  # noqa: E402
from app.translator import ChapterOmissionReport  # noqa: E402

CUSTOM = "custom/local-model"


def _ch(title: str, words: int) -> bytes:
    body = " ".join(f"word{i}" for i in range(words))
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f"<head><title>{title}</title></head><body><p>{body}</p></body></html>"
    ).encode()


def _probed(make_runner, **overrides) -> list[str]:
    """Run a preview and return the model ids handed to assert_models_live."""
    from app.jobs import preview_chapter_job
    from app.storage import new_book

    paths = new_book("test.epub", build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")],
        extra_files={"html/ch1.xhtml": _ch("Chapter 1", 2000)},
    ))
    seen: list[str] = []

    async def fake_assert(pairs, want_batch=False):
        seen.extend(model for model, _provider in pairs)

    kwargs = {
        "target_language": "Swedish",
        "model": "claude-haiku-4-5-20251001",
        "enable_glossary": False,
        **overrides,
    }

    async def _run():
        runner = make_runner()
        await runner.start()
        with (
            patch("app.jobs.assert_models_live", new=fake_assert),
            # Without these the glossary-enabled cases reach litellm for real and
            # spend the full 10/30/60 s retry ladder failing — two minutes of
            # sleeping for a test that only reads the pre-flight's argument.
            patch("app.glossary.build_glossary_fast",
                  new=AsyncMock(return_value=FastGlossary(names=[], terms=[]))),
            patch("app.glossary.build_style_analysis_realtime",
                  new=AsyncMock(side_effect=RuntimeError("Pass 1b not under test"))),
            patch("app.jobs.translate_chapter",
                  new=AsyncMock(return_value=("<p>t</p>", "", ChapterOmissionReport()))),
            patch("app.jobs.polish_chapter_blocks",
                  new=AsyncMock(return_value=(["<p>p</p>"], None))),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._try_inject_colophon"),
            patch("app.jobs._install_usage_aggregator"),
            patch("app.jobs.current_aggregator", return_value=None),
            patch("app.jobs._build_run_stats",
                  return_value={"kind": "translate", "finished_at": 0}),
        ):
            try:
                await preview_chapter_job(
                    runner, job_id="pf", epub_id=paths.epub_id, **kwargs)
            except Exception:
                # What matters is what the pre-flight asked about, and it runs
                # before any model call. A glossary-enabled run then fails on the
                # unmocked extraction call, which is not what these tests assert.
                pass
        return seen

    return asyncio.run(_run())


def test_a_custom_polish_model_is_probed(make_runner) -> None:
    """The hole: a built-in translate model and a custom polish model. Nothing
    probed the endpoint, so a stopped local server surfaced as a hung preview."""
    assert CUSTOM in _probed(make_runner, enable_polish=True, polish_model=CUSTOM)


def test_a_custom_glossary_model_is_probed(make_runner) -> None:
    assert CUSTOM in _probed(
        make_runner, enable_glossary=True, glossary_fast_model=CUSTOM)


def test_a_custom_style_model_is_probed_only_when_pass_1b_runs(make_runner) -> None:
    with_voice = _probed(make_runner, enable_glossary=True,
                         enable_voice_analysis=True, glossary_style_model=CUSTOM)
    without = _probed(make_runner, enable_glossary=True,
                      enable_voice_analysis=False, glossary_style_model=CUSTOM)
    assert CUSTOM in with_voice
    assert CUSTOM not in without, (
        "Pass 1b is skipped, so its model is never called — probing it could fail "
        "a preview over a server it had no need for"
    )


def test_a_disabled_polish_model_is_not_probed(make_runner) -> None:
    seen = _probed(make_runner, enable_polish=False, polish_model=CUSTOM)
    assert CUSTOM not in seen
    # Not vacuous: the pre-flight did run, it just had nothing extra to ask about.
    assert seen == ["claude-haiku-4-5-20251001"]


def test_built_in_secondaries_are_not_probed(make_runner) -> None:
    """Deliberate: they are covered at the full-run entry points, and a probe per
    one-chapter preview is a request the user did not ask for. The translate
    model is the single exception and is probed either way."""
    seen = _probed(make_runner, enable_polish=True,
                   polish_model="claude-sonnet-4-6",
                   enable_glossary=True,
                   glossary_fast_model="claude-haiku-4-5-20251001")
    assert seen == ["claude-haiku-4-5-20251001"], (
        f"expected only the translate model to be probed, got {seen}"
    )


def test_an_existing_glossary_suppresses_the_glossary_probe(make_runner) -> None:
    """_prepare_preview_glossary copies a valid glossary.json and calls no
    glossary model at all (D-056), so probing one would fail a preview over a
    model it was never going to use."""
    from app.jobs import preview_chapter_job          # noqa: F401  (import guard)
    from app.storage import book_paths, new_book, write_text_atomic
    import json

    paths = new_book("test.epub", build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")],
        extra_files={"html/ch1.xhtml": _ch("Chapter 1", 2000)},
    ))
    write_text_atomic(paths.glossary, json.dumps({
        "names": ["Dorcas"], "terms": [], "schema_version": "2.0",
    }), encoding="utf-8")
    assert book_paths(paths.epub_id).glossary.exists()

    seen: list[str] = []

    async def fake_assert(pairs, want_batch=False):
        seen.extend(model for model, _provider in pairs)

    async def _run():
        from app.jobs import preview_chapter_job as job
        runner = make_runner()
        await runner.start()
        with (
            patch("app.jobs.assert_models_live", new=fake_assert),
            patch("app.jobs.translate_chapter",
                  new=AsyncMock(return_value=("<p>t</p>", "", ChapterOmissionReport()))),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._try_inject_colophon"),
            patch("app.jobs._install_usage_aggregator"),
            patch("app.jobs.current_aggregator", return_value=None),
            patch("app.jobs._build_run_stats",
                  return_value={"kind": "translate", "finished_at": 0}),
        ):
            await job(runner, job_id="pf2", epub_id=paths.epub_id,
                      target_language="Swedish",
                      model="claude-haiku-4-5-20251001",
                      enable_glossary=True, glossary_fast_model=CUSTOM)

    asyncio.run(_run())
    assert CUSTOM not in seen
    assert seen == ["claude-haiku-4-5-20251001"]      # not vacuous
