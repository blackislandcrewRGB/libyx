"""Tests for _submit_mistral_polish_batch and _submit_openai_polish_batch.

Mirrors test_polish_batch_dispatch_gemini.py — same assertions adapted for
the JSONL-file-upload pattern used by both Mistral and OpenAI.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest


# ── Helpers ────────────────────────────────────────────────────────────────────


def _make_chapter_spec(
    chapter_id: str = "ch1",
    system_prompt: str | tuple[str, str] = "be a good polisher",
    n_blocks: int = 3,
    n_batches: int = 1,
) -> dict:
    blocks = [{"id": i, "html": f"<p>para {i}</p>"} for i in range(n_blocks)]
    block_batches = [blocks for _ in range(n_batches)]
    return {
        "chapter_id": chapter_id,
        "system_prompt": system_prompt,
        "block_batches": block_batches,
    }


def _parse_jsonl(jsonl_bytes: bytes) -> list[dict]:
    return [json.loads(line) for line in jsonl_bytes.decode().splitlines() if line.strip()]


# ── Mistral ────────────────────────────────────────────────────────────────────


def _make_mistral_client(job_id: str = "mistral-job-abc") -> MagicMock:
    upload_resp = SimpleNamespace(id="file-xyz")
    job = SimpleNamespace(id=job_id)
    client = MagicMock()
    client.files.upload.return_value = upload_resp
    client.batch.jobs.create.return_value = job
    return client


def test_mistral_request_count():
    from app.batch_providers import _submit_mistral_polish_batch

    specs = [
        _make_chapter_spec("ch1", n_batches=1),
        _make_chapter_spec("ch2", n_batches=2),
    ]
    client = _make_mistral_client()
    with patch("app.batch_providers._mistral_client", return_value=client):
        job_id, cid_map = _submit_mistral_polish_batch("mistral-large-latest", specs, "key")

    # 1 + 2 = 3 JSONL lines
    upload_call = client.files.upload.call_args
    file_payload = upload_call[1].get("file") or upload_call[0][0]
    lines = _parse_jsonl(file_payload["content"])
    assert len(lines) == 3
    assert job_id == "mistral-job-abc"


def test_mistral_custom_id_map():
    from app.batch_providers import _submit_mistral_polish_batch

    specs = [_make_chapter_spec("chapter-one.xhtml"), _make_chapter_spec("chapter-two.xhtml")]
    client = _make_mistral_client()
    with patch("app.batch_providers._mistral_client", return_value=client):
        _, cid_map = _submit_mistral_polish_batch("mistral-small-latest", specs, "key")

    assert cid_map["ch0000_b00"] == "chapter-one.xhtml"
    assert cid_map["ch0001_b00"] == "chapter-two.xhtml"


def test_mistral_jsonl_structure():
    from app.batch_providers import _submit_mistral_polish_batch

    specs = [_make_chapter_spec(n_blocks=2)]
    client = _make_mistral_client()
    with patch("app.batch_providers._mistral_client", return_value=client):
        _submit_mistral_polish_batch("mistral-large-latest", specs, "key")

    upload_call = client.files.upload.call_args
    file_payload = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(file_payload["content"])[0]
    assert line["custom_id"] == "ch0000_b00"
    body = line["body"]
    msgs = body["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    payload = json.loads(msgs[1]["content"])
    assert "blocks" in payload
    assert len(payload["blocks"]) == 2


def test_mistral_system_str_passthrough():
    from app.batch_providers import _submit_mistral_polish_batch

    system = "preserve voice"
    specs = [_make_chapter_spec(system_prompt=system)]
    client = _make_mistral_client()
    with patch("app.batch_providers._mistral_client", return_value=client):
        _submit_mistral_polish_batch("mistral-large-latest", specs, "key")

    upload_call = client.files.upload.call_args
    file_payload = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(file_payload["content"])[0]
    assert line["body"]["messages"][0]["content"] == system


def test_mistral_system_tuple_flattened():
    from app.batch_providers import _submit_mistral_polish_batch

    stable, dynamic = "STABLE", "DYNAMIC"
    specs = [_make_chapter_spec(system_prompt=(stable, dynamic))]
    client = _make_mistral_client()
    with patch("app.batch_providers._mistral_client", return_value=client):
        _submit_mistral_polish_batch("mistral-large-latest", specs, "key")

    upload_call = client.files.upload.call_args
    file_payload = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(file_payload["content"])[0]
    instr = line["body"]["messages"][0]["content"]
    assert stable in instr and dynamic in instr


def test_mistral_temperature_is_polish_value():
    from app.batch_providers import _POLISH_BATCH_TEMPERATURE, _submit_mistral_polish_batch

    specs = [_make_chapter_spec()]
    client = _make_mistral_client()
    with patch("app.batch_providers._mistral_client", return_value=client):
        _submit_mistral_polish_batch("mistral-large-latest", specs, "key")

    upload_call = client.files.upload.call_args
    file_payload = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(file_payload["content"])[0]
    assert line["body"]["temperature"] == _POLISH_BATCH_TEMPERATURE


def test_mistral_job_type_metadata():
    from app.batch_providers import _submit_mistral_polish_batch

    specs = [_make_chapter_spec()]
    client = _make_mistral_client()
    with patch("app.batch_providers._mistral_client", return_value=client):
        _submit_mistral_polish_batch("mistral-large-latest", specs, "key")

    create_kwargs = client.batch.jobs.create.call_args[1]
    assert create_kwargs["metadata"]["job_type"] == "epyx_polish_batch"


# ── OpenAI ─────────────────────────────────────────────────────────────────────


def _make_openai_client(batch_id: str = "batch-openai-xyz") -> MagicMock:
    upload_resp = SimpleNamespace(id="file-openai-123")
    batch = SimpleNamespace(id=batch_id)
    client = MagicMock()
    client.files.create.return_value = upload_resp
    client.batches.create.return_value = batch
    return client


def test_openai_request_count():
    from app.batch_providers import _submit_openai_polish_batch

    specs = [
        _make_chapter_spec("ch1", n_batches=2),
        _make_chapter_spec("ch2", n_batches=1),
    ]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        batch_id, cid_map = _submit_openai_polish_batch("gpt-4.1", specs, "key")

    upload_call = client.files.create.call_args
    buf = upload_call[1].get("file") or upload_call[0][0]
    lines = _parse_jsonl(buf.getvalue())
    assert len(lines) == 3
    assert batch_id == "batch-openai-xyz"


def test_openai_custom_id_map():
    from app.batch_providers import _submit_openai_polish_batch

    specs = [_make_chapter_spec("ch-abc"), _make_chapter_spec("ch-def")]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        _, cid_map = _submit_openai_polish_batch("gpt-4.1", specs, "key")

    assert cid_map["ch0000_b00"] == "ch-abc"
    assert cid_map["ch0001_b00"] == "ch-def"


def test_openai_jsonl_envelope():
    from app.batch_providers import _submit_openai_polish_batch

    specs = [_make_chapter_spec(n_blocks=3)]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        _submit_openai_polish_batch("gpt-4.1", specs, "key")

    upload_call = client.files.create.call_args
    buf = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(buf.getvalue())[0]
    assert line["method"] == "POST"
    assert line["url"] == "/v1/chat/completions"
    assert line["custom_id"] == "ch0000_b00"
    body = line["body"]
    payload = json.loads(body["messages"][1]["content"])
    assert len(payload["blocks"]) == 3


def test_openai_standard_model_has_temperature():
    from app.batch_providers import _POLISH_BATCH_TEMPERATURE, _submit_openai_polish_batch

    specs = [_make_chapter_spec()]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        _submit_openai_polish_batch("gpt-4.1", specs, "key")

    upload_call = client.files.create.call_args
    buf = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(buf.getvalue())[0]
    body = line["body"]
    assert body.get("temperature") == _POLISH_BATCH_TEMPERATURE
    assert "max_tokens" in body
    assert "max_completion_tokens" not in body
    # Per-model cap (GPT-4.1's hard limit), not the old 24k polish hardcode.
    assert body["max_tokens"] == 32768


def test_openai_reasoning_model_no_temperature():
    from app.batch_providers import _submit_openai_polish_batch

    specs = [_make_chapter_spec()]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        _submit_openai_polish_batch("o3", specs, "key")

    upload_call = client.files.create.call_args
    buf = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(buf.getvalue())[0]
    body = line["body"]
    assert "temperature" not in body
    assert "max_completion_tokens" in body
    assert "max_tokens" not in body
    # Reasoning models inherit the 64k per-model cap (was 24k hardcode before).
    assert body["max_completion_tokens"] == 64000


def test_openai_system_tuple_flattened():
    from app.batch_providers import _submit_openai_polish_batch

    stable, dynamic = "STABLE part", "DYNAMIC part"
    specs = [_make_chapter_spec(system_prompt=(stable, dynamic))]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        _submit_openai_polish_batch("gpt-4.1", specs, "key")

    upload_call = client.files.create.call_args
    buf = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(buf.getvalue())[0]
    instr = line["body"]["messages"][0]["content"]
    assert stable in instr and dynamic in instr


def test_openai_system_padded_for_cache():
    from app.batch_providers import _submit_openai_polish_batch

    short_system = "short"
    specs = [_make_chapter_spec(system_prompt=short_system)]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        _submit_openai_polish_batch("gpt-4.1", specs, "key")

    upload_call = client.files.create.call_args
    buf = upload_call[1].get("file") or upload_call[0][0]
    line = _parse_jsonl(buf.getvalue())[0]
    system_content = line["body"]["messages"][0]["content"]
    # _pad_system_prompt_for_cache pads to >1024 tokens → content must be longer than input
    assert len(system_content) > len(short_system)


def test_openai_completion_window_is_24h():
    from app.batch_providers import _submit_openai_polish_batch

    specs = [_make_chapter_spec()]
    client = _make_openai_client()
    with patch("app.batch_providers._openai_client", return_value=client):
        _submit_openai_polish_batch("gpt-4.1", specs, "key")

    create_kwargs = client.batches.create.call_args[1]
    assert create_kwargs["completion_window"] == "24h"
