"""The naming policy has to survive from batch submit to batch finalize.

finalize_batch_job re-translates the chapters the batch missed with live calls —
days later, usually after a restart, dispatched either by startup-resume or by
recover_batch (cli/sidecar.py). Neither has the frontend, and
_finalize_batch_job_safe has no name_policy parameter to forward, so the value
cannot be threaded down: it has to be stored with the batch, exactly as the
bilingual params and output_path already are.

Left unstored, a run with Auto-glossary OFF and a policy set carried the
`# NAME POLICY` directive on the chapters the provider translated and not on the
ones the rescue re-did — two naming rules in one book, with nothing saying so.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.batch_providers import BatchFetchResult  # noqa: E402


def _build_book(work_root: Path, epub_id: str):
    from app.storage import BookPaths

    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks([
        ("bodymatter", "html/ch1.xhtml", "Kapitel 1"),
        ("bodymatter", "html/ch2.xhtml", "Kapitel 2"),
    ]))
    return BookPaths(epub_id=epub_id, root=book_root)


def _submit(paths, make_runner, *, name_policy, mirror=False):
    """Run a real batch submit with the provider stubbed."""
    from app import jobs

    runner = make_runner()

    async def _run():
        await runner.start()
        stack = [
            patch("app.jobs.book_paths", return_value=paths),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.submit_batch_job",
                  side_effect=lambda *a, **k: ("stub-batch-id", {})),
        ]
        if not mirror:                      # keep the filesystem mirror for one test
            stack.append(patch("app.jobs.save_batch_metadata"))
        for p in stack:
            p.start()
        try:
            await jobs.translate_book_batch_job(
                runner, job_id="np-job", epub_id=paths.epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="off",        # the configuration that exposed it
                name_policy=name_policy,
            )
        finally:
            for p in reversed(stack):
                p.stop()
        return await runner.get_batch_state(paths.epub_id)

    return asyncio.run(_run())


def test_submit_stores_the_policy_with_the_batch(tmp_path, make_runner) -> None:
    paths = _build_book(tmp_path / "work", "np-store")
    state = _submit(paths, make_runner, name_policy="preserve")
    assert state["name_policy"] == "preserve", (
        "the submit job must store the policy — nothing can pass it to finalize"
    )


def test_it_survives_the_filesystem_mirror_too(tmp_path, make_runner) -> None:
    """finalize falls back to the disk mirror when SQLite has not flushed, so the
    value has to be in both or the fallback path silently loses it."""
    from app.storage import load_batch_metadata

    paths = _build_book(tmp_path / "work", "np-mirror")
    _submit(paths, make_runner, name_policy="domesticate", mirror=True)
    assert (load_batch_metadata(paths) or {}).get("name_policy") == "domesticate"


def test_auto_stores_nothing_to_apply(tmp_path, make_runner) -> None:
    paths = _build_book(tmp_path / "work", "np-auto")
    state = _submit(paths, make_runner, name_policy=None)
    assert state.get("name_policy") is None


# ── the finalize half ───────────────────────────────────────────────────────

class _FakeRunner:
    def __init__(self, meta):
        self._meta = meta
        self.state_calls: list[dict] = []

    async def is_cancelled(self, job_id):
        return False

    async def get_batch_state(self, epub_id):
        return dict(self._meta)

    async def set_state(self, job_id, **kw):
        self.state_calls.append({"job_id": job_id, **kw})

    async def set_batch_state(self, epub_id, **kw):
        pass


def _finalize_policy(tmp_path, meta_policy, *, override=None):
    """Run finalize far enough to see which policy it applied to the glossary
    the rescue will use. Returns what _with_name_policy was handed."""
    from app import jobs

    meta = {
        "provider": "anthropic",
        "provider_batch_id": "msgbatch_x",
        "target_language": "Swedish",
        "model": "claude-haiku-4-5-20251001",
        "custom_id_map": {"ch_0000": "chap_0"},
    }
    if meta_policy is not None:
        meta["name_policy"] = meta_policy

    seen: list = []
    real = jobs._with_name_policy

    def recorder(glossary, name_policy):        # call through, never raise
        seen.append(name_policy)
        return real(glossary, name_policy)

    async def _run():
        with patch.object(jobs, "fetch_batch_results",
                          return_value=BatchFetchResult(
                              text_by_custom_id={"ch_0000": "t"})), \
             patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "_with_name_policy", new=recorder), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "book_paths", return_value=SimpleNamespace(
                 source=tmp_path / "s.epub", chapters=tmp_path / "chapters")), \
             patch.object(jobs, "_read_spine_documents",
                          side_effect=RuntimeError("reached-reinsertion")), \
             patch.object(jobs, "_install_usage_aggregator"):
            kwargs = {"name_policy": override} if override is not None else {}
            await jobs.finalize_batch_job(
                _FakeRunner(meta), "job1", "epub1", **kwargs)

    with pytest.raises(RuntimeError, match="reached-reinsertion"):
        asyncio.run(_run())
    assert seen, "finalize never resolved a glossary — the test proves nothing"
    return seen[0]


def test_finalize_reads_the_stored_policy(tmp_path) -> None:
    assert _finalize_policy(tmp_path, "preserve") == "preserve"


def test_an_explicit_argument_still_wins(tmp_path) -> None:
    """The parameter stays useful for a test asserting on a specific value."""
    assert _finalize_policy(tmp_path, "preserve", override="domesticate") == \
        "domesticate"


def test_a_batch_submitted_before_this_field_existed_gets_none(tmp_path) -> None:
    """Old meta has no such key. That must read as Auto, not crash."""
    assert _finalize_policy(tmp_path, None) is None
