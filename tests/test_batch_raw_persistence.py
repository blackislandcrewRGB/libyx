"""Tests for raw batch-response persistence (Backlog #1a).

Verifies that fetch_batch_results writes a JSON snapshot to
work/{epub_id}/batch_raw/ when epub_id is passed, and that the snapshot
contains the correct parsed fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app.batch_providers import BatchFetchResult, _persist_batch_raw, fetch_batch_results


# ── _persist_batch_raw unit test ─────────────────────────────────────────────


def test_persist_batch_raw_writes_correct_json(tmp_path: Path) -> None:
    """_persist_batch_raw must write valid JSON at the expected path and
    include all fields from the BatchFetchResult."""
    result = BatchFetchResult(
        text_by_custom_id={"ch_0001": "Translated text A", "ch_0002": "Translated text B"},
        usage_records=[{"custom_id": "ch_0001", "model": "m", "usage": {"input_tokens": 10}}],
        failed_count=1,
        failed_custom_ids=["ch_0003"],
    )

    from app.storage import BookPaths
    fake_paths = BookPaths(epub_id="test-epub", root=tmp_path / "work" / "test-epub")

    with patch("app.storage.book_paths", return_value=fake_paths):
        out_path = _persist_batch_raw("test-epub", "anthropic", "msgbatch_abc123", result)

    assert out_path is not None, "expected a path, got None"
    assert out_path.exists(), f"file not found at {out_path}"

    # Path must be inside batch_raw/
    assert "batch_raw" in str(out_path)

    # Filename must contain provider and batch_id slug
    assert "anthropic" in out_path.name
    assert "msgbatch_abc123" in out_path.name

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["provider"] == "anthropic"
    assert data["provider_batch_id"] == "msgbatch_abc123"
    assert data["chapters_ok"] == 2
    assert data["failed_count"] == 1
    assert data["failed_custom_ids"] == ["ch_0003"]
    assert data["text_by_custom_id"]["ch_0001"] == "Translated text A"
    assert data["text_by_custom_id"]["ch_0002"] == "Translated text B"
    assert len(data["usage_records"]) == 1


def test_persist_batch_raw_sanitises_batch_id_in_filename(tmp_path: Path) -> None:
    """Batch IDs with slashes (Gemini: 'projects/x/locations/y/batchPredictionJobs/z')
    must be sanitised to safe filename characters."""
    result = BatchFetchResult()
    from app.storage import BookPaths
    fake_paths = BookPaths(epub_id="e", root=tmp_path / "work" / "e")

    with patch("app.storage.book_paths", return_value=fake_paths):
        out_path = _persist_batch_raw("e", "google", "projects/p/jobs/42", result)

    assert out_path is not None
    assert "/" not in out_path.name, f"slash in filename: {out_path.name}"


def test_persist_batch_raw_returns_none_on_error(tmp_path: Path) -> None:
    """If book_paths raises, _persist_batch_raw must return None (not propagate)."""
    result = BatchFetchResult()

    with patch("app.storage.book_paths", side_effect=RuntimeError("no work dir")):
        out_path = _persist_batch_raw("missing-epub", "anthropic", "batch_x", result)

    assert out_path is None


# ── fetch_batch_results integration (per provider) ────────────────────────────


@pytest.mark.parametrize("provider,fetch_fn", [
    ("anthropic", "app.batch_providers._fetch_anthropic"),
    ("mistral",   "app.batch_providers._fetch_mistral"),
    ("openai",    "app.batch_providers._fetch_openai"),
    ("google",    "app.batch_providers._fetch_gemini"),
])
def test_fetch_batch_results_persists_raw_file(
    tmp_path: Path,
    provider: str,
    fetch_fn: str,
) -> None:
    """fetch_batch_results must write a raw file when epub_id is passed,
    set raw_response_path on the result, and return the parsed result unchanged."""
    from app.storage import BookPaths
    fake_root = tmp_path / "work" / "persist-test"
    fake_paths = BookPaths(epub_id="persist-test", root=fake_root)

    mock_result = BatchFetchResult(
        text_by_custom_id={"cid_0": "Chapter text"},
        usage_records=[],
    )

    with patch(fetch_fn, return_value=mock_result), \
         patch("app.storage.book_paths", return_value=fake_paths):
        result = fetch_batch_results(
            provider, "batch_test_id", "fake-api-key", epub_id="persist-test",
        )

    # raw_response_path must be set
    assert result.raw_response_path is not None, "raw_response_path not set"
    raw_path = Path(result.raw_response_path)
    assert raw_path.exists(), f"raw file not found: {raw_path}"

    # File must be valid JSON with expected fields
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    assert data["provider"] == provider
    assert data["text_by_custom_id"] == {"cid_0": "Chapter text"}

    # Parsed result must be unchanged
    assert result.text_by_custom_id == {"cid_0": "Chapter text"}


def test_fetch_batch_results_no_persist_without_epub_id(tmp_path: Path) -> None:
    """Without epub_id, no file must be written and raw_response_path stays None."""
    mock_result = BatchFetchResult(text_by_custom_id={"cid": "text"})

    with patch("app.batch_providers._fetch_anthropic", return_value=mock_result):
        result = fetch_batch_results("anthropic", "batch_noepi", "fake-key")

    assert result.raw_response_path is None
    # No batch_raw dir should exist anywhere under tmp_path
    assert list(tmp_path.rglob("batch_raw")) == []
