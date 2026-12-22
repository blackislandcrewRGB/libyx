"""An upstream 5xx that litellm could not classify must still be retried.

WHAT THIS PROTECTS. `_PROVIDER_ERRORS` is matched with isinstance, so it only
ever sees the class litellm chose. For most providers a 5xx becomes
`InternalServerError` / `BadGatewayError` / `ServiceUnavailableError` / `Timeout`
and the ladder works. Two cases do not, both measured in
scripts/diag/probe_5xx_exception_mapping.py against litellm 1.91.3:

  * OpenRouter's mapper has no 500 and no 502 branch, so both fall to its
    catch-all `else: raise APIError(...)`.
  * 529 — Anthropic's "overloaded" code — has a branch only in Anthropic's own
    mapper. On every OpenAI-compatible provider it lands on bare `APIError`.

`APIError` is the ANCESTOR of every class in the tuple, so an instance of it is
caught by none of them: not retried once, and in per-block rescue it falls past
`except _PROVIDER_ERRORS` into the broad handler that stamps the block
EPYX-UNTRANSLATED and persists it. For an OpenRouter user that is R1's whole
defect, untouched by R1's fix.

WHY NOT JUST ADD `APIError` TO THE TUPLE. Because it is not a 5xx marker. The
same OpenRouter mapper falls through to bare `APIError` for 403 as well
(measured), and `BadRequestError`, `ContextWindowExceededError` and
`AuthenticationError` are all subclasses of it. A broad arm would put the
retry ladder in front of faults that must fail fast, and would send a 400 into
the recoverable-abort path instead of naming what the model refused.

THE DISCRIMINATION IS ON THE OBJECT, NOT THE CLASS. Every mapped exception
carries `status_code`, including the unclassified ones. So the narrow rule is
"bare APIError whose status_code is one of the codes that mean try again", and
it is applied by normalising at the single choke point every translate/rescue
call passes through — after which all ten downstream `except _PROVIDER_ERRORS`
sites, the ladder, and `_is_transient_provider_error` work unchanged.

501 and 505 are deliberately absent from that set: "not implemented" and
"version not supported" do not clear on their own.
"""

from __future__ import annotations

import asyncio

import pytest

import app.translator as T
from app.jobs import _ensure_litellm, _is_transient_provider_error

litellm = _ensure_litellm()


def _bare(status: int, provider: str = "openrouter") -> Exception:
    """What litellm's catch-all arm actually constructs."""
    return litellm.APIError(
        status_code=status,
        message=f"APIError: {provider} - upstream said {status}",
        llm_provider=provider,
        model="m",
        request=None,
    )


def _drive(exc_factory) -> tuple[int, list[float], BaseException]:
    """One `_acompletion_with_backoff` against a stub that always raises."""
    slept: list[float] = []
    calls = {"n": 0}
    real_sleep = asyncio.sleep

    async def fake_sleep(d, *a, **k):
        slept.append(float(d))
        return await real_sleep(0)

    async def boom(**kwargs):
        calls["n"] += 1
        raise exc_factory()

    orig = litellm.acompletion
    T.asyncio.sleep = fake_sleep
    litellm.acompletion = boom
    try:
        with pytest.raises(Exception) as caught:
            asyncio.run(T._acompletion_with_backoff(
                model="claude-opus-4-8",
                messages=[{"role": "user", "content": "x"}],
                _caller="test"))
    finally:
        litellm.acompletion = orig
        T.asyncio.sleep = real_sleep
    return calls["n"], [w for w in slept if w >= 1.0], caught.value


# ── retried ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("status", [500, 502, 503, 504, 529])
def test_an_unclassified_upstream_5xx_gets_the_whole_ladder(status):
    attempts, waits, _exc = _drive(lambda: _bare(status))
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1, (
        f"an upstream {status} was not retried even once"
    )
    assert len(waits) == 3


@pytest.mark.parametrize("status", [500, 502, 503, 504, 529])
def test_the_rescue_path_reads_it_as_transient(status):
    """`_is_transient_provider_error` gates the recoverable abort.

    It has to agree with the ladder, or the same fault waits out the ladder and
    is then stamped EPYX-UNTRANSLATED instead of leaving the chapter
    recoverable.
    """
    assert _is_transient_provider_error(_bare(status))


def test_what_reaches_the_caller_is_matchable_by_the_tuple(status=500):
    """The ten `except _PROVIDER_ERRORS` sites downstream see the normalised
    class, not the bare APIError the provider produced."""
    _attempts, _waits, exc = _drive(lambda: _bare(status))
    assert isinstance(exc, T._PROVIDER_ERRORS)
    assert getattr(exc, "status_code", None) == status, (
        "the status code must survive normalisation — it is what the log and "
        "any later classification read"
    )


# ── NOT retried ─────────────────────────────────────────────────────────────

def test_a_403_that_also_lands_on_bare_api_error_is_not_retried():
    """OpenRouter's catch-all takes 403 too (measured). Waiting cannot help."""
    attempts, waits, exc = _drive(lambda: _bare(403))
    assert attempts == 1, f"{attempts} round trips for a permission refusal"
    assert waits == []
    assert type(exc) is litellm.APIError, "left exactly as the provider mapped it"


@pytest.mark.parametrize("status", [400, 404, 422, 501, 505])
def test_the_codes_that_cannot_clear_are_left_alone(status):
    attempts, _waits, exc = _drive(lambda: _bare(status))
    assert attempts == 1, f"a {status} was retried"
    assert not _is_transient_provider_error(exc)


def test_a_400_subclass_still_fails_fast():
    """BadRequestError is a subclass of APIError. The narrowing must key on the
    status code, never on the class, or this would start being retried."""
    exc = litellm.BadRequestError(
        message="unsupported parameter", llm_provider="openrouter", model="m")
    assert not _is_transient_provider_error(exc)
    assert not isinstance(exc, T._PROVIDER_ERRORS)


def test_an_api_error_without_a_status_code_is_not_retried():
    """A connection-shaped APIError carries no status. Absent is not 5xx."""
    exc = litellm.APIError(
        status_code=None, message="no status", llm_provider="openrouter",
        model="m", request=None)
    assert not _is_transient_provider_error(exc)
