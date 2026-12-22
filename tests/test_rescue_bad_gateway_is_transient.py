"""A 502 during per-block rescue must abort recoverable, not freeze the source.

WHAT THIS PROTECTS. `_rescue_block` asks `_translate_single_block` with
`raise_provider_errors=True` and converts anything in `_PROVIDER_ERRORS` into
`RescueProviderOutage`, which ends the chapter recoverable so Resume re-runs it
once the provider settles. Anything else is contained: stamped
EPYX-UNTRANSLATED and the run continues. The in-code comment on that broad
handler asserts provider errors cannot reach it — "provably non-transient".

They can. litellm maps a 502 to `BadGatewayError`, which derives directly from
`APIStatusError` — a SIBLING of `ServiceUnavailableError` and
`InternalServerError`, not a subclass — and the tuple is matched with
isinstance. So a 502 fell through to the broad handler and the block was
stamped and persisted.

Two things make that worse than a stamped block usually is. First,
`_acompletion_with_backoff` retries only `_PROVIDER_ERRORS`, so a 502 was not
retried even once — a sub-second blip was enough, no outage required. Second,
`_bounded_rescue` never raises for it, so `_gather_rescue`'s FIRST_EXCEPTION
cancellation never fired and the whole remaining rescue set burned the same
way. For a REALTIME book the result is permanent: the resume-skip is a bare
`xhtml_path.exists()` and `_resurrect_untranslated_blocks` has one call site,
inside `finalize_batch_job`.

MEASURED, NOT ASSUMED (scripts/diag/probe_5xx_exception_mapping.py, litellm
1.91.3): 502 maps to `BadGatewayError` on openai, anthropic, deepseek, mistral
and a custom endpoint; gemini maps it to `APIConnectionError`, which was
already retried. That probe also found two gaps this test deliberately does NOT
close — see the module docstring of the probe and the session report.

AuthenticationError is deliberately absent. A revoked or rotated key is not
transient: retrying it burns the ladder against a wall, and the honest
behaviour is to fail with a message naming the key. It belongs in the
fail-fast set, not this tuple.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.translator import (
    RescueProviderOutage,
    _ensure_litellm,
    translate_chapter,
)

_ensure_litellm()

_TWO_BLOCK_CHAPTER = (
    "<?xml version='1.0' encoding='utf-8'?>"
    "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
    "<p>First paragraph with enough text to translate properly.</p>"
    "<p>Second paragraph with enough text to translate properly.</p>"
    "</body></html>"
).encode()


def _bad_gateway():
    import litellm

    return litellm.BadGatewayError(
        message="BadGatewayError: OpenAIException - upstream unavailable",
        llm_provider="openai",
        model="gpt-5",
    )


def _run_with(exc: BaseException):
    """Every block routed to per-block rescue; the rescue call raises `exc`."""
    with (
        patch("app.translator._translate_batch", new=AsyncMock(return_value=None)),
        patch("app.translator._translate_single_block",
              new=AsyncMock(side_effect=exc)),
    ):
        return asyncio.run(translate_chapter(
            xhtml_bytes=_TWO_BLOCK_CHAPTER,
            target_language="Slovenian",
            model="gpt-5",
            glossary=None,
            prev_summary="",
        ))


def test_a_502_aborts_the_chapter_instead_of_freezing_the_source():
    with pytest.raises(RescueProviderOutage):
        _run_with(_bad_gateway())


def test_bad_gateway_is_in_the_retry_tuple():
    """`_acompletion_with_backoff` retries only this tuple.

    Membership is what buys the retry, so a 502 blip is survived rather than
    being fatal on its first occurrence.
    """
    import litellm

    from app.translator import _PROVIDER_ERRORS

    assert litellm.BadGatewayError in _PROVIDER_ERRORS


def test_the_batch_rescue_agrees_that_a_502_is_transient():
    """`_is_transient_provider_error` gates the batch surgical-recover abort.

    The two sides must agree or the same 502 aborts recoverable in realtime and
    stamps blocks in batch.
    """
    from app.jobs import _is_transient_provider_error

    assert _is_transient_provider_error(_bad_gateway())


def test_a_revoked_key_is_still_not_transient():
    """Deliberately excluded. Retrying a rotated key burns the ladder.

    Pinned so a later "add every APIStatusError" edit has to argue with it.
    """
    import litellm

    from app.jobs import _is_transient_provider_error
    from app.translator import _PROVIDER_ERRORS

    exc = litellm.AuthenticationError(
        message="invalid api key", llm_provider="openai", model="gpt-5")
    assert not _is_transient_provider_error(exc)
    assert not isinstance(exc, _PROVIDER_ERRORS)
