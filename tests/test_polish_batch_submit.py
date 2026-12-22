"""Tests for `_submit_anthropic_polish_batch` — FAS 2 of the batch-polish
implementation (see docs/BATCH_POLISH_INVESTIGATION.md §7.2).

These verify the request list shape only — no live HTTP. The Anthropic
SDK's batches.create is monkeypatched to capture the `requests=` kwarg
so each test asserts on what would have been sent over the wire.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app import batch_providers


@pytest.fixture
def captured_create(monkeypatch):
    """Patch the Anthropic client + batches API so create() returns a
    fake batch object and stashes the requests= kwarg for inspection."""
    captured: dict = {}

    def _fake_create(requests):
        captured["requests"] = requests
        return SimpleNamespace(id="batch-test-fake")

    fake_batches_api = MagicMock()
    fake_batches_api.create = _fake_create

    monkeypatch.setattr(
        batch_providers, "_anthropic_client",
        lambda api_key: MagicMock(),
    )
    monkeypatch.setattr(
        batch_providers, "_anthropic_batches_api",
        lambda client: fake_batches_api,
    )
    return captured


def _spec(
    chapter_id: str,
    system,
    block_batches: list[list[dict]],
) -> dict:
    return {
        "chapter_id": chapter_id,
        "system_prompt": system,
        "block_batches": block_batches,
    }


def test_returns_batch_id_and_custom_id_map(captured_create):
    """Return shape matches `_submit_anthropic` — (batch_id, custom_id_map).
    custom_id_map maps every synthetic custom_id back to its chapter_id."""
    chapter_specs = [
        _spec("ch01", "system text", [[{"id": 0, "html": "<p>a</p>"}]]),
        _spec("ch02", "system text", [
            [{"id": 0, "html": "<p>x</p>"}],
            [{"id": 1, "html": "<p>y</p>"}],
        ]),
    ]
    batch_id, custom_id_map = batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=chapter_specs,
        api_key="test",
    )
    assert batch_id == "batch-test-fake"
    assert custom_id_map == {
        "ch0000_b00": "ch01",
        "ch0001_b00": "ch02",
        "ch0001_b01": "ch02",
    }


def test_temperature_is_one_point_zero_per_d022(captured_create):
    """D-022: every polish-batch request carries temperature=1.0
    explicitly, never inheriting _BATCH_TEMPERATURE (0.3, intended for
    translation-batch only)."""
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[
            _spec("ch01", "sys", [[{"id": 0, "html": "<p>x</p>"}]]),
        ],
        api_key="test",
    )
    requests = captured_create["requests"]
    assert all(
        r["params"]["temperature"] == 1.0 for r in requests
    ), "every polish-batch request must set temperature=1.0 (D-022)"


def test_no_dependency_on_batch_temperature_constant(captured_create):
    """Defensive: if _BATCH_TEMPERATURE were ever lowered/raised, polish
    output must not change. Sanity-check that the polish path's hardcoded
    constant is independent of it."""
    assert batch_providers._POLISH_BATCH_TEMPERATURE == 1.0
    # Even if _BATCH_TEMPERATURE drifts to 0.3 etc., polish stays at 1.0.
    assert (
        batch_providers._POLISH_BATCH_TEMPERATURE
        != batch_providers._BATCH_TEMPERATURE
    )


def test_polish_batch_max_tokens_matches_translate_cap(captured_create):
    """Polish batch uses the same per-model output cap as translate
    (_batch_max_tokens), not a polish-specific hardcode — so dense chapters get
    the same headroom and a truncated polish batch is as rare as a translate
    one. Sonnet → 64000."""
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[
            _spec("ch01", "sys", [[{"id": 0, "html": "<p>x</p>"}]]),
        ],
        api_key="test",
    )
    requests = captured_create["requests"]
    expected = batch_providers._batch_max_tokens("claude-sonnet-4-6")
    assert expected == 64000  # guard: the per-model cap polish inherits
    assert all(r["params"]["max_tokens"] == expected for r in requests)


def test_custom_id_format_synthetic_ascii(captured_create):
    """`f"ch{ch_idx:04d}_b{batch_idx:02d}"` — synthetic ASCII tokens that
    fit Anthropic's `^[a-zA-Z0-9_-]{1,64}$` constraint. The real
    chapter_id is preserved in custom_id_map, not encoded into the cid."""
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[
            _spec("ch01", "sys", [
                [{"id": 0, "html": "<p>a</p>"}],
                [{"id": 1, "html": "<p>b</p>"}],
                [{"id": 2, "html": "<p>c</p>"}],
            ]),
        ],
        api_key="test",
    )
    cids = [r["custom_id"] for r in captured_create["requests"]]
    assert cids == ["ch0000_b00", "ch0000_b01", "ch0000_b02"]


def test_custom_ids_match_anthropic_regex(captured_create):
    """Anthropic batch API rejects custom_id values that don't match
    `^[a-zA-Z0-9_-]{1,64}$`. Real-world chapter_ids from ebooklib carry
    '.xhtml' and other invalid characters — confirm submit sanitises
    them. Pre-fix this raised `BadRequestError: requests.0.custom_id:
    String should match pattern ...`."""
    import re
    pattern = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
    chapter_specs = [
        _spec("c001_4ce739.xhtml", "sys", [[{"id": 0, "html": "x"}]]),
        _spec("Section 02::draft", "sys", [
            [{"id": 0, "html": "y"}],
            [{"id": 1, "html": "z"}],
        ]),
    ]
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=chapter_specs,
        api_key="test",
    )
    cids = [r["custom_id"] for r in captured_create["requests"]]
    for cid in cids:
        assert pattern.match(cid), (
            f"custom_id {cid!r} violates Anthropic regex "
            "^[a-zA-Z0-9_-]{1,64}$"
        )


def test_tuple_system_puts_cache_control_on_stable_only(captured_create):
    """When system_prompt is (stable, dynamic), stable gets ttl=1h and dynamic
    has no cache_control — parallel sub-batches share the same dynamic content
    within a chapter but all write, so caching it produces only writes, no reads."""
    stable = "STABLE prefix" * 200  # padded above any sane cache minimum
    dynamic = "DYNAMIC critic feedback for ch01"
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[_spec("ch01", (stable, dynamic), [[{"id": 0, "html": "x"}]])],
        api_key="test",
    )
    sys_blocks = captured_create["requests"][0]["params"]["system"]
    assert len(sys_blocks) == 2

    # Block 0: stable, cached, ttl=1h
    assert sys_blocks[0]["type"] == "text"
    assert "STABLE prefix" in sys_blocks[0]["text"]
    assert sys_blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    # Block 1: dynamic, no cache_control (all parallel sub-batches write, none read)
    assert sys_blocks[1]["type"] == "text"
    assert sys_blocks[1]["text"] == dynamic
    assert "cache_control" not in sys_blocks[1]


def test_tuple_with_empty_dynamic_omits_second_block(captured_create):
    """`(stable, "")` shouldn't waste a second block — only stable goes
    into the system list."""
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[_spec("ch01", ("STABLE", ""), [[{"id": 0, "html": "x"}]])],
        api_key="test",
    )
    sys_blocks = captured_create["requests"][0]["params"]["system"]
    assert len(sys_blocks) == 1
    assert sys_blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_str_system_uses_single_cached_block(captured_create):
    """No critic feedback → plain str → one cached block (still want the
    cache vs. paying full price every chapter)."""
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[_spec("ch01", "FLAT sys", [[{"id": 0, "html": "x"}]])],
        api_key="test",
    )
    sys_blocks = captured_create["requests"][0]["params"]["system"]
    assert len(sys_blocks) == 1
    assert sys_blocks[0]["type"] == "text"
    assert sys_blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_user_payload_is_blocks_json(captured_create):
    """user message is `{"blocks": [...]}`-JSON — the same shape sync
    polish's _post_blocks_to_llm sends. finalize_polish_batch_job
    parses output on the matching `{"translations": [...]}` shape."""
    blocks = [{"id": 0, "html": "<p>first</p>"}, {"id": 1, "html": "<p>second</p>"}]
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[_spec("ch01", "sys", [blocks])],
        api_key="test",
    )
    msg = captured_create["requests"][0]["params"]["messages"][0]
    assert msg["role"] == "user"
    parsed = json.loads(msg["content"])
    assert parsed == {"blocks": blocks}


def test_model_passed_through_to_request_params(captured_create):
    """The model arg goes into params.model — no implicit model.
    Future-proofs against silent model substitution."""
    batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[_spec("ch01", "sys", [[{"id": 0, "html": "x"}]])],
        api_key="test",
    )
    assert captured_create["requests"][0]["params"]["model"] == "claude-sonnet-4-6"


def test_empty_chapter_specs_sends_empty_request_list(captured_create):
    """Edge: empty chapter list still calls create() (with empty
    requests). Caller's responsibility to skip submission entirely; this
    function does no filtering."""
    batch_id, custom_id_map = batch_providers._submit_anthropic_polish_batch(
        model="claude-sonnet-4-6",
        chapter_specs=[],
        api_key="test",
    )
    assert batch_id == "batch-test-fake"
    assert custom_id_map == {}
    assert captured_create["requests"] == []
