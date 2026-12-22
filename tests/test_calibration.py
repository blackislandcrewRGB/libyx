"""Tests for app/calibration.py — PassUsage diff, schema version, and
backward-compat with old-schema records.

Test cases:
  1. PassUsage.from_snapshot_diff propagates cached_tokens in the delta.
  2. CALIBRATION_SCHEMA_VERSION is 4.
  3. Backward-compat: a schema-2-shaped per_pass_usage dict (without
     cached_tokens) produces a PassUsage with cached_tokens == 0.
  4. from_snapshot_diff propagates prompt_tokens_long / completion_tokens_long.
  5. Backward-compat: a schema-3-shaped dict (without long fields) defaults to 0.
"""

from __future__ import annotations

import json

import pytest

from app.calibration import (
    CALIBRATION_SCHEMA_VERSION,
    PassUsage,
)


# ── 1. cached_tokens propagates through diff ─────────────────────────────


def test_pass_usage_diff_includes_cached_tokens() -> None:
    """from_snapshot_diff must include cached_tokens in the delta.

    Two scenarios in one test:
    (a) both before and after have the field — delta is after − before.
    (b) before is missing the field (schema-2 snapshot) — delta defaults
        before to 0, so result equals after's value.
    """
    before = {
        "gpt-4.1": {
            "calls": 2,
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cached_tokens": 100,   # present in before
        },
    }
    after = {
        "gpt-4.1": {
            "calls": 5,
            "prompt_tokens": 2500,
            "completion_tokens": 500,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cached_tokens": 350,   # present in after
        },
    }
    result = PassUsage.from_snapshot_diff(
        before=before, after=after, model="gpt-4.1", wall_clock_seconds=12.5,
    )
    # (a) delta: 350 - 100 = 250
    assert result.cached_tokens == 250
    assert result.calls == 3
    assert result.input_tokens == 1500
    assert result.output_tokens == 300

    # (b) before field absent — defaults to 0, so delta == after value
    before_no_field = {
        "gpt-4.1": {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            # "cached_tokens" intentionally absent — schema-2 shape
        },
    }
    result2 = PassUsage.from_snapshot_diff(
        before=before_no_field, after=after, model="gpt-4.1", wall_clock_seconds=None,
    )
    assert result2.cached_tokens == 350  # before defaults to 0 → delta = 350


# ── 2. Schema version is 3 ────────────────────────────────────────────────


def test_calibration_schema_version_is_4() -> None:
    """CALIBRATION_SCHEMA_VERSION must be 4 after the long-context bump."""
    assert CALIBRATION_SCHEMA_VERSION == 4, (
        f"Expected schema version 4, got {CALIBRATION_SCHEMA_VERSION}. "
        "If you bumped the version for another reason, update this test and "
        "the changelog comment in calibration.py."
    )


# ── 3. Backward-compat: schema-2 dict loads without exception ────────────


def test_pass_usage_diff_backward_compat_schema_2() -> None:
    """A per_pass_usage dict from a schema-2 record (no cached_tokens field)
    must produce a PassUsage with cached_tokens == 0 without raising.

    Simulates the read path: aggregate_calibration.py calls
    PassUsage.from_snapshot_diff on dicts loaded from old JSON files.
    The dataclass default (= 0) covers the missing field.
    """
    # Schema-2-shaped snapshot: five fields, no cached_tokens.
    schema_2_snapshot = {
        "claude-sonnet-4-6": {
            "calls": 10,
            "prompt_tokens": 50_000,
            "completion_tokens": 12_000,
            "cache_creation_input_tokens": 8_000,
            "cache_read_input_tokens": 40_000,
            # cached_tokens absent — as written by schema-2 code
        },
    }
    empty: dict = {}

    result = PassUsage.from_snapshot_diff(
        before=empty,
        after=schema_2_snapshot,
        model="claude-sonnet-4-6",
        wall_clock_seconds=45.2,
    )
    # No exception, and cached_tokens defaults correctly.
    assert result.cached_tokens == 0
    assert result.input_tokens == 50_000
    assert result.cache_read_tokens == 40_000


# ── 4. Long-context fields propagate through diff ───────────────────────────


def test_pass_usage_diff_includes_long_context_fields() -> None:
    """from_snapshot_diff propagates prompt_tokens_long + completion_tokens_long."""
    before: dict = {}
    after = {
        "gemini/gemini-2.5-pro": {
            "calls": 2,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cached_tokens": 0,
            "prompt_tokens_long": 550_000,
            "completion_tokens_long": 18_000,
        }
    }
    result = PassUsage.from_snapshot_diff(
        before=before,
        after=after,
        model="gemini/gemini-2.5-pro",
        wall_clock_seconds=30.0,
    )
    assert result.prompt_tokens_long == 550_000
    assert result.completion_tokens_long == 18_000


# ── 5. Backward-compat: schema-3 dict (without long fields) defaults to 0 ───


def test_pass_usage_backward_compat_schema_3() -> None:
    """A schema-3 record (no prompt_tokens_long / completion_tokens_long)
    loads cleanly with both fields defaulting to 0."""
    schema_3_snapshot = {
        "gemini/gemini-2.5-pro": {
            "calls": 1,
            "prompt_tokens": 80_000,
            "completion_tokens": 5_000,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cached_tokens": 0,
            # prompt_tokens_long / completion_tokens_long absent — schema-3 shape
        }
    }
    result = PassUsage.from_snapshot_diff(
        before={},
        after=schema_3_snapshot,
        model="gemini/gemini-2.5-pro",
        wall_clock_seconds=None,
    )
    assert result.prompt_tokens_long == 0
    assert result.completion_tokens_long == 0
    assert result.input_tokens == 80_000


# ── 6. Run coverage (docs/DIAGNOSTIC_SPIKE.md defect 4) ──────────────────


def _emit(tmp_path, **kwargs):
    """Emit one record into a scratch book dir and read it back."""
    from app.calibration import emit_calibration_record
    from app.storage import BookPaths

    root = tmp_path / "books" / "cov-book"
    root.mkdir(parents=True, exist_ok=True)
    base = dict(
        paths=BookPaths(epub_id="cov-book", root=root),
        job_id="job-cov",
        job_kind="translate",
        target_language="Swedish",
        mode="realtime",
        models={"translate": "claude-haiku-4-5-20251001"},
        per_pass_usage={"translate": {"model": "claude-haiku-4-5-20251001"}},
        pass1b_attempts=None,
        split_fallback_events=0,
        usage_by_model_full={},
        total_cost_usd=1.0,
        cache_savings_usd=0.0,
        wall_clock_seconds=1.0,
        target_chars=None,
    )
    base.update(kwargs)
    out = emit_calibration_record(**base)
    assert out is not None, "emit is best-effort but must succeed here"
    return json.loads(out.read_text(encoding="utf-8"))


def test_run_coverage_fields_are_recorded(tmp_path) -> None:
    """A partial run must be distinguishable from a cheap book.

    source_chars always describes the whole book, so without this pair a
    12-of-60-chapter run looks identical to a 60-chapter book that was
    simply cheap to translate.
    """
    record = _emit(tmp_path, chapters_translated=12, chapters_total=60)
    assert record["chapters_translated"] == 12
    assert record["chapters_total"] == 60


def test_run_coverage_defaults_to_none(tmp_path) -> None:
    """Callers that cannot report coverage honestly leave it unset.

    Batch, polish, glossary and preview all take this path. None means
    "not reported" and must never be confused with 0 ("reported, and this
    run translated nothing") — an aggregator has to be able to exclude
    the former and keep the latter.
    """
    record = _emit(tmp_path)
    assert record["chapters_translated"] is None
    assert record["chapters_total"] is None


def test_run_coverage_zero_is_not_none(tmp_path) -> None:
    """0 is a real observation: a resume where every chapter was skipped."""
    record = _emit(tmp_path, chapters_translated=0, chapters_total=60)
    assert record["chapters_translated"] == 0
    assert record["chapters_translated"] is not None


# ── 7. Corpus location (docs/DIAGNOSTIC_SPIKE.md F5) ─────────────────────


def test_emit_writes_outside_the_book_dir(tmp_path) -> None:
    """Records must not live inside the book dir.

    delete_book removes the whole book dir (src-tauri/src/lib.rs:1763), so a
    record stored there is erased by normal library hygiene.
    """
    from app.calibration import emit_calibration_record
    from app.paths import work_dir
    from app.storage import BookPaths

    root = tmp_path / "books" / "loc-book"
    root.mkdir(parents=True)
    out = emit_calibration_record(
        paths=BookPaths(epub_id="loc-book", root=root),
        job_id="job-loc",
        job_kind="translate",
        target_language="Swedish",
        mode="realtime",
        models={"translate": "claude-haiku-4-5-20251001"},
        per_pass_usage={"translate": {"model": "claude-haiku-4-5-20251001"}},
        pass1b_attempts=None,
        split_fallback_events=0,
        usage_by_model_full={},
        total_cost_usd=1.0,
        cache_savings_usd=0.0,
        wall_clock_seconds=1.0,
        target_chars=None,
    )
    assert out is not None
    assert out == work_dir() / "calibration" / "loc-book" / "job-loc.json"
    assert root not in out.parents, "record must not live under the book dir"
    assert not list(root.glob("calibration_*.json"))


def test_record_survives_book_deletion(tmp_path) -> None:
    """The F5 regression guard.

    Mirrors what delete_book does to the book dir and asserts the record is
    still readable afterwards.
    """
    import shutil

    from app.calibration import emit_calibration_record
    from app.storage import BookPaths

    root = tmp_path / "books" / "del-book"
    root.mkdir(parents=True)
    (root / "meta.json").write_text("{}")
    out = emit_calibration_record(
        paths=BookPaths(epub_id="del-book", root=root),
        job_id="job-del",
        job_kind="translate",
        target_language="Swedish",
        mode="realtime",
        models={"translate": "claude-haiku-4-5-20251001"},
        per_pass_usage={"translate": {"model": "claude-haiku-4-5-20251001"}},
        pass1b_attempts=None,
        split_fallback_events=0,
        usage_by_model_full={},
        total_cost_usd=2.5,
        cache_savings_usd=0.0,
        wall_clock_seconds=1.0,
        target_chars=None,
        chapters_translated=12,
        chapters_total=60,
    )
    assert out is not None and out.exists()

    shutil.rmtree(root)  # what delete_book does (lib.rs:1763)

    assert not root.exists()
    assert out.exists(), "delete_book must not erase the calibration corpus"
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["total_cost_usd"] == 2.5
    assert record["chapters_translated"] == 12
    assert record["epub_id"] == "del-book", (
        "epub_id is carried in the record, not inferred from the parent dir "
        "— a preserved record is a dangling but self-contained observation"
    )


# ── 8. Batch run coverage (docs/CORPUS_FIXES_INVESTIGATION.md) ───────────
#
# The batch finalize's chapters_translated. The invariant under test: report a
# count only when every token in the record paid for a chapter counted in it.
# Batch is the 90% path, so this — not the realtime signal — is what actually
# populates the corpus.


def _coverage(*, salvage=False, attempts=None, with_output=40, spine=60):
    from app.jobs import _batch_run_coverage

    meta = {} if attempts is None else {"finalize_attempts": attempts}
    return _batch_run_coverage(
        salvage=salvage, meta=meta,
        chapters_with_batch_output=with_output, spine_documents=spine,
    )


def test_batch_coverage_clean_first_finalize_reports_the_count() -> None:
    """The only case where the record's tokens and chapters correspond."""
    assert _coverage(with_output=40, spine=60) == (40, 60)


def test_batch_coverage_salvage_reports_none() -> None:
    """A recover re-fetches and re-records the whole batch usage, so the record
    carries tokens an earlier job paid for. Claiming 40 chapters here would be
    claiming someone else's work."""
    assert _coverage(salvage=True, with_output=40, spine=60) == (None, 60)


def test_batch_coverage_retry_reports_none() -> None:
    """A retry after a failed finalize is salvage=False and has the same
    problem: it re-fetches everything, processes only the remainder."""
    assert _coverage(attempts=1, with_output=40, spine=60) == (None, 60)
    assert _coverage(attempts=2, with_output=40, spine=60) == (None, 60)


def test_batch_coverage_partial_selection_reports_the_selection() -> None:
    """The case defect 4 exists for. Deselected chapters are pre-written by the
    submitter and never enter custom_id_map, so by_chapter holds exactly the
    selection while the spine still holds the whole book."""
    assert _coverage(with_output=5, spine=60) == (5, 60)


def test_batch_coverage_attempts_zero_is_a_first_finalize() -> None:
    """finalize_attempts is only written on failure, so 0 and absent both mean
    'first attempt'. Absent is the common case; 0 must not read as truthy-ish."""
    assert _coverage(attempts=0, with_output=40, spine=60) == (40, 60)
    assert _coverage(attempts=None, with_output=40, spine=60) == (40, 60)


def test_batch_coverage_total_is_reported_even_when_translated_is_none() -> None:
    """chapters_total is a property of the book, not of the run, so it stays
    honest on salvage — only the run-scoped number goes None."""
    translated, total = _coverage(salvage=True, spine=60)
    assert translated is None
    assert total == 60
