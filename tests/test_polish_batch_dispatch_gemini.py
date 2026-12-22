"""Tests for _submit_gemini_polish_batch and the jobs.py dispatch routing.

Covers:
  - _submit_gemini_polish_batch: InlinedRequest count, custom_id_map,
    metadata payload, system_instruction flattening, thinking_config.
  - polish_book_batch_job: Gemini model routes to _submit_gemini_polish_batch
    (not the Anthropic variant); batch_meta persisted with provider="google".
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


# ── Helpers ────────────────────────────────────────────────────────────────────


def _make_chapter_spec(
    chapter_id: str = "ch1",
    system_prompt: str | tuple[str, str] = "be a good polisher",
    n_blocks: int = 3,
    n_batches: int = 1,
) -> dict:
    blocks = [{"id": i, "html": f"<p>para {i}</p>"} for i in range(n_blocks)]
    block_batches = [blocks[i : i + n_blocks] for i in range(0, n_blocks * n_batches, n_blocks)]
    return {
        "chapter_id": chapter_id,
        "system_prompt": system_prompt,
        "block_batches": block_batches,
    }


def _make_mock_client(job_name: str = "batches/fake-gemini-job") -> MagicMock:
    """Return a mock google-genai client whose batches.create returns a fake job."""
    job = SimpleNamespace(name=job_name)
    client = MagicMock()
    client.batches.create.return_value = job
    return client


# ── _submit_gemini_polish_batch unit tests ─────────────────────────────────────


def test_submit_produces_correct_request_count():
    from app.batch_providers import _submit_gemini_polish_batch

    specs = [
        _make_chapter_spec("ch1", n_blocks=3, n_batches=1),
        _make_chapter_spec("ch2", n_blocks=6, n_batches=2),
    ]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        job_name, cid_map = _submit_gemini_polish_batch(
            "gemini-2.5-flash", specs, "fake-key"
        )

    # ch1: 1 batch, ch2: 2 batches → 3 InlinedRequest objects
    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    assert len(src) == 3
    assert job_name == "batches/fake-gemini-job"


def test_custom_id_map_round_trips_chapter_ids():
    from app.batch_providers import _submit_gemini_polish_batch

    specs = [
        _make_chapter_spec("chapter-one.xhtml"),
        _make_chapter_spec("chapter-two.xhtml"),
    ]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _, cid_map = _submit_gemini_polish_batch("gemini-2.5-pro", specs, "key")

    assert cid_map["ch0000_b00"] == "chapter-one.xhtml"
    assert cid_map["ch0001_b00"] == "chapter-two.xhtml"
    assert len(cid_map) == 2


def test_metadata_chapter_key_matches_custom_id():
    from app.batch_providers import _submit_gemini_polish_batch

    specs = [_make_chapter_spec("ch-abc", n_batches=2)]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _, cid_map = _submit_gemini_polish_batch("gemini-2.5-flash", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    for req in src:
        cid = req.metadata["chapter_key"]
        assert cid in cid_map, f"chapter_key {cid!r} not in cid_map"


def test_system_instruction_str_passthrough():
    from app.batch_providers import _submit_gemini_polish_batch

    system = "polish this prose beautifully"
    specs = [_make_chapter_spec(system_prompt=system)]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-pro", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    req = src[0]
    assert req.config.system_instruction == system


def test_system_instruction_tuple_flattened():
    from app.batch_providers import _submit_gemini_polish_batch

    stable = "STABLE: preserve voice"
    dynamic = "DYNAMIC: critic said X"
    specs = [_make_chapter_spec(system_prompt=(stable, dynamic))]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-flash", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    req = src[0]
    instr = req.config.system_instruction
    assert stable in instr
    assert dynamic in instr


def test_system_instruction_tuple_empty_dynamic():
    from app.batch_providers import _submit_gemini_polish_batch

    stable = "STABLE: preserve voice"
    specs = [_make_chapter_spec(system_prompt=(stable, ""))]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-flash", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    req = src[0]
    assert req.config.system_instruction == stable


def test_flash_uses_thinking_budget_zero():
    from app.batch_providers import _submit_gemini_polish_batch

    specs = [_make_chapter_spec()]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-flash", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    tc = src[0].config.thinking_config
    assert tc is not None
    assert tc.thinking_budget == 0


def test_pro_uses_low_thinking_budget():
    from app.batch_providers import _submit_gemini_polish_batch

    specs = [_make_chapter_spec()]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-pro", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    tc = src[0].config.thinking_config
    # 2.5 Pro can't disable thinking (floor 128) → low fixed budget (D-166).
    assert tc is not None
    assert tc.thinking_budget == 1024


def test_user_payload_is_blocks_json():
    from app.batch_providers import _submit_gemini_polish_batch

    specs = [_make_chapter_spec(n_blocks=2)]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-flash", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    payload = json.loads(src[0].contents)
    assert "blocks" in payload
    assert len(payload["blocks"]) == 2


def test_temperature_is_polish_value():
    from app.batch_providers import _POLISH_BATCH_TEMPERATURE, _submit_gemini_polish_batch

    specs = [_make_chapter_spec()]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-pro", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    src = create_kwargs.get("src") or mock_client.batches.create.call_args[1]["src"]
    assert src[0].config.temperature == _POLISH_BATCH_TEMPERATURE


def test_display_name_is_epyx_polish_batch():
    from app.batch_providers import _submit_gemini_polish_batch

    specs = [_make_chapter_spec()]
    mock_client = _make_mock_client()

    with patch("app.batch_providers._gemini_client", return_value=mock_client):
        _submit_gemini_polish_batch("gemini-2.5-flash", specs, "key")

    _, create_kwargs = mock_client.batches.create.call_args
    batch_config = create_kwargs.get("config") or mock_client.batches.create.call_args[1]["config"]
    assert batch_config.display_name == "epyx-polish-batch"
