"""Tests for app.model_preflight (D-120) — pre-submit model liveness guard.

Covers the three layers and the fail-open contract:
  - error classification (NotFound → dead, transient → unknown, message-based)
  - catalog signals (absent → dead, Google batch-incapable → dead)
  - probe signals (dead / live / inconclusive)
  - fail-open: unreachable catalog + inconclusive probe never blocks
  - assert_models_live raise/pass/dedupe + suggestion text
  - fetch_catalog parsing + None on failure
"""

from __future__ import annotations

import asyncio
import io
import sys
import urllib.error
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app import model_preflight as mp
from app.model_preflight import (
    Catalog,
    ModelUnavailableError,
    _bare,
    _classify_probe_error,
    _suggestions,
    assert_models_live,
    check_model,
    clear_cache,
)


@pytest.fixture(autouse=True)
def _isolate_cache():
    clear_cache()
    yield
    clear_cache()


def _run(coro):
    return asyncio.run(coro)


def _cat(ids, batch=None):
    ids = frozenset(ids)
    return Catalog(ids=ids, batch_capable=frozenset(batch if batch is not None else ids))


# ── _bare ─────────────────────────────────────────────────────────────────────

def test_bare_strips_provider_prefix():
    assert _bare("gemini/gemini-3.1-pro-preview") == "gemini-3.1-pro-preview"
    assert _bare("mistral/mistral-large-latest") == "mistral-large-latest"
    assert _bare("claude-opus-4-8") == "claude-opus-4-8"
    assert _bare("o3") == "o3"


# ── _classify_probe_error ─────────────────────────────────────────────────────

def test_classify_notfound_is_dead():
    class NotFoundError(Exception):
        pass

    state, _ = _classify_probe_error(NotFoundError("model gemini-3-pro-preview not found"))
    assert state == "dead"


def test_classify_transient_errors_are_unknown():
    for cls_name in ("RateLimitError", "Timeout", "APIConnectionError",
                     "AuthenticationError", "ServiceUnavailableError"):
        exc = type(cls_name, (Exception,), {})("boom")
        assert _classify_probe_error(exc)[0] == "unknown", cls_name


def test_classify_badrequest_with_dead_pattern_is_dead():
    class BadRequestError(Exception):
        pass

    state, _ = _classify_probe_error(
        BadRequestError("This model is no longer available. Use a newer model."))
    assert state == "dead"


def test_classify_badrequest_generic_is_unknown():
    """A reasoning-model 'max_tokens unsupported' 400 must NOT read as dead."""
    class BadRequestError(Exception):
        pass

    state, _ = _classify_probe_error(
        BadRequestError("max_tokens is not supported with this model; use max_completion_tokens"))
    assert state == "unknown"


# ── check_model: catalog signals ──────────────────────────────────────────────

def test_catalog_absent_is_dead_and_skips_probe():
    # Queried model is absent from the catalog → dead; a live registry sibling
    # (3.1 Flash-Lite) that IS in the catalog is offered as the suggestion.
    cat = _cat({"gemini-3.1-flash-lite"})
    probe = AsyncMock(return_value=("live", "ok"))
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", probe):
        st = _run(check_model("gemini/gemini-3.1-pro-preview", "google",
                              want_batch=True, api_key="k"))
    assert st.state == "dead"
    assert "catalog" in st.reason.lower()
    assert "gemini/gemini-3.1-flash-lite" in st.suggestions
    probe.assert_not_called()


def test_google_listed_but_not_batch_capable_is_dead():
    cat = _cat({"gemini-3.1-pro-preview", "gemini-2.5-pro"},
               batch={"gemini-2.5-pro"})
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        st = _run(check_model("gemini/gemini-3.1-pro-preview", "google",
                              want_batch=True, api_key="k"))
    assert st.state == "dead"
    assert "batch" in st.reason.lower()


# ── check_model: provider renames ─────────────────────────────────────────────

def test_renamed_id_listed_under_its_new_name_is_not_dead():
    """MEASURED 2026-09-10: DeepSeek dropped the version from the Flash id.

    `/models` returned exactly {deepseek-flash, deepseek-v4-pro} while
    `deepseek-v4-flash` — the app default — kept routing and answering
    normally. The catalog check declared it dead and `assert_models_live`
    refused every DeepSeek job before the first chapter.
    """
    cat = _cat({"deepseek-flash", "deepseek-v4-pro"})
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        st = _run(check_model("deepseek/deepseek-v4-flash", "deepseek",
                              want_batch=False, api_key="k"))
    assert st.state == "live"


def test_a_rename_entry_is_not_a_blanket_exemption():
    """The renamed model must still die when NEITHER name is listed.

    Without this the map would turn one model into a permanently un-killable
    id — the catalog check's whole job is to notice a retirement, and an entry
    here only claims the OLD name still works, never that the model is immortal.
    """
    cat = _cat({"deepseek-v4-pro"})
    probe = AsyncMock(return_value=("live", "ok"))
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", probe):
        st = _run(check_model("deepseek/deepseek-v4-flash", "deepseek",
                              want_batch=False, api_key="k"))
    assert st.state == "dead"
    probe.assert_not_called()


def test_an_unrenamed_missing_id_is_unaffected():
    """The lookup must not start accepting arbitrary near-misses."""
    cat = _cat({"deepseek-flash"})
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        st = _run(check_model("deepseek/deepseek-v4-pro", "deepseek",
                              want_batch=False, api_key="k"))
    assert st.state == "dead"


# ── check_model: probe signals ────────────────────────────────────────────────

def test_catalog_ok_probe_dead_is_dead():
    cat = _cat({"gemini-3.1-pro-preview"})
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model",
                      AsyncMock(return_value=("dead", "404 no longer available"))):
        st = _run(check_model("gemini/gemini-3.1-pro-preview", "google",
                              want_batch=True, api_key="k"))
    assert st.state == "dead"


def test_catalog_ok_probe_live_is_live():
    cat = _cat({"gemini-3.1-pro-preview"})
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        st = _run(check_model("gemini/gemini-3.1-pro-preview", "google",
                              want_batch=True, api_key="k"))
    assert st.state == "live"


def test_catalog_unreachable_probe_live_is_live():
    """Fail-open: no catalog but a clean probe → live."""
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=None)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        st = _run(check_model("claude-opus-4-8", "anthropic",
                              want_batch=True, api_key="k"))
    assert st.state == "live"


def test_inconclusive_probe_is_unknown_not_blocked():
    cat = _cat({"claude-opus-4-8"})
    with patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model",
                      AsyncMock(return_value=("unknown", "rate limited"))):
        st = _run(check_model("claude-opus-4-8", "anthropic",
                              want_batch=True, api_key="k"))
    assert st.state == "unknown"


def test_no_api_key_is_unknown():
    with patch("app.batch_providers.get_api_key", MagicMock(return_value=None)):
        st = _run(check_model("claude-opus-4-8", "anthropic",
                              want_batch=True, api_key=None))
    assert st.state == "unknown"


def test_catalog_cached_per_provider():
    cat = _cat({"claude-opus-4-8", "claude-sonnet-4-6"})
    fetch = MagicMock(return_value=cat)
    with patch.object(mp, "fetch_catalog", fetch), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        _run(check_model("claude-opus-4-8", "anthropic", want_batch=True, api_key="k"))
        _run(check_model("claude-sonnet-4-6", "anthropic", want_batch=True, api_key="k"))
    assert fetch.call_count == 1


# ── assert_models_live ────────────────────────────────────────────────────────

def test_assert_raises_on_dead_with_suggestions():
    cat = _cat({"gemini-3.1-flash-lite"})
    with patch("app.batch_providers.get_api_key", MagicMock(return_value="k")), \
         patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        with pytest.raises(ModelUnavailableError) as ei:
            _run(assert_models_live(
                [("gemini/gemini-3.1-pro-preview", "google")], want_batch=True))
    msg = str(ei.value)
    assert "gemini/gemini-3.1-pro-preview" in msg
    assert "gemini/gemini-3.1-flash-lite" in msg  # suggested alternative


def test_assert_passes_when_live():
    cat = _cat({"mistral-large-latest"})
    with patch("app.batch_providers.get_api_key", MagicMock(return_value="k")), \
         patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("live", "ok"))):
        out = _run(assert_models_live(
            [("mistral/mistral-large-latest", "mistral")], want_batch=True))
    assert [s.state for s in out] == ["live"]


def test_assert_tolerates_unknown():
    with patch("app.batch_providers.get_api_key", MagicMock(return_value="k")), \
         patch.object(mp, "fetch_catalog", MagicMock(return_value=None)), \
         patch.object(mp, "probe_model", AsyncMock(return_value=("unknown", "timeout"))):
        out = _run(assert_models_live(
            [("claude-opus-4-8", "anthropic")], want_batch=True))
    assert out[0].state == "unknown"  # did not raise


def test_assert_dedupes_repeated_pairs():
    cat = _cat({"mistral-large-latest"})
    probe = AsyncMock(return_value=("live", "ok"))
    with patch("app.batch_providers.get_api_key", MagicMock(return_value="k")), \
         patch.object(mp, "fetch_catalog", MagicMock(return_value=cat)), \
         patch.object(mp, "probe_model", probe):
        _run(assert_models_live(
            [("mistral/mistral-large-latest", "mistral"),
             ("mistral/mistral-large-latest", "mistral")], want_batch=True))
    assert probe.call_count == 1


# ── _suggestions ──────────────────────────────────────────────────────────────

def test_suggestions_filter_by_catalog_and_batch():
    cat = _cat(
        {"gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"},
        batch={"gemini-3.8-flash", "gemini-3.1-flash-lite"},  # 3.5-flash-lite NOT batch
    )
    sug = _suggestions("google", "gemini/gemini-3.1-pro-preview", cat, want_batch=True)
    assert "gemini/gemini-3.8-flash" in sug
    assert "gemini/gemini-3.1-flash-lite" in sug
    assert "gemini/gemini-3.5-flash-lite" not in sug  # excluded: not batch-capable


# ── fetch_catalog ─────────────────────────────────────────────────────────────

def test_fetch_catalog_unknown_provider_is_none():
    assert mp.fetch_catalog("openrouter", "k") is None


def test_fetch_catalog_missing_key_is_none():
    assert mp.fetch_catalog("google", None) is None


def test_fetch_catalog_http_failure_is_none():
    def boom(*_a, **_k):
        raise urllib.error.URLError("network down")

    with patch.object(mp, "_http_json", boom):
        assert mp.fetch_catalog("anthropic", "k") is None


def test_fetch_catalog_google_parses_batch_capability():
    payload = {"models": [
        {"name": "models/gemini-3.1-pro-preview",
         "supportedGenerationMethods": ["generateContent", "batchGenerateContent"]},
        {"name": "models/gemini-live-x",
         "supportedGenerationMethods": ["bidiGenerateContent"]},
    ]}
    with patch.object(mp, "_http_json", MagicMock(return_value=payload)):
        cat = mp.fetch_catalog("google", "k")
    assert cat is not None
    assert "gemini-3.1-pro-preview" in cat.ids
    assert "gemini-3.1-pro-preview" in cat.batch_capable
    assert "gemini-live-x" in cat.ids
    assert "gemini-live-x" not in cat.batch_capable  # realtime-only


# ── probe_model (exercises the litellm call path) ─────────────────────────────

def test_probe_model_live(monkeypatch):
    litellm = pytest.importorskip("litellm")

    async def _ok(**_kwargs):
        return object()

    monkeypatch.setattr(litellm, "acompletion", _ok)
    state, _ = _run(mp.probe_model("claude-opus-4-8", "anthropic"))
    assert state == "live"


def test_probe_model_notfound_is_dead(monkeypatch):
    litellm = pytest.importorskip("litellm")

    class NotFoundError(Exception):
        pass

    async def _boom(**_kwargs):
        raise NotFoundError("model is no longer available")

    monkeypatch.setattr(litellm, "acompletion", _boom)
    state, _ = _run(mp.probe_model("dead-model", "google"))
    assert state == "dead"


# ── CA trust store (the packaged app's urlopen could not verify anything) ─────
#
# Regression: in the .app, urllib verified against the build interpreter's
# OPENSSLDIR — a path that exists on no user's machine — so every catalog fetch
# died as URLError. Harmless for a provider (fail-open skips the check), fatal
# for a custom endpoint, where "unreachable" is read as dead and blocked every
# model before a request was made. litellm never showed it: httpx uses certifi.

def _record_urlopen(payload: bytes):
    seen: dict = {}

    def fake(req, timeout=None, context=None):
        seen["context"] = context
        seen["url"] = req.full_url
        seen["headers"] = dict(req.headers)
        return io.BytesIO(payload)

    return fake, seen


def test_ca_context_trusts_a_non_empty_bundle():
    mp._ca_context.cache_clear()
    ctx = mp._ca_context()
    assert ctx is not None
    # The whole failure was a context that trusted nothing, so the count is the
    # assertion — a default context on the packaged interpreter loads zero.
    assert ctx.get_ca_certs(), "trust store is empty — urlopen will fail every TLS handshake"


def test_ca_context_falls_back_when_certifi_is_absent(monkeypatch):
    mp._ca_context.cache_clear()
    try:
        monkeypatch.setitem(sys.modules, "certifi", None)  # import → ImportError
        assert mp._ca_context() is None
    finally:
        mp._ca_context.cache_clear()


def test_provider_catalog_fetch_passes_the_bundled_trust_store(monkeypatch):
    fake, seen = _record_urlopen(b'{"data": [{"id": "m"}]}')
    monkeypatch.setattr(mp.urllib.request, "urlopen", fake)
    mp._http_json("https://api.openai.com/v1/models", {})
    assert seen["context"] is not None
    assert seen["context"] is mp._ca_context()


def test_custom_catalog_fetch_passes_the_bundled_trust_store(monkeypatch):
    fake, seen = _record_urlopen(b'{"data": [{"id": "allam-2-7b"}]}')
    monkeypatch.setattr(mp.urllib.request, "urlopen", fake)
    state, ids = mp.fetch_custom_catalog("https://api.groq.com/openai/v1", "k")
    assert (state, ids) == ("ok", ("allam-2-7b",))
    assert seen["context"] is not None
    assert seen["context"] is mp._ca_context()


def test_catalog_requests_do_not_announce_python_urllib(monkeypatch):
    """Cloudflare 403s the literal ``Python-urllib/*`` UA (Groq: error 1010)."""
    fake, seen = _record_urlopen(b'{"data": []}')
    monkeypatch.setattr(mp.urllib.request, "urlopen", fake)

    def ua_of(req_headers):
        # urllib title-cases header names on Request.
        return req_headers.get("User-agent", "")

    mp._http_json("https://api.openai.com/v1/models", {"Authorization": "Bearer k"})
    assert ua_of(seen["headers"]) == mp._USER_AGENT
    assert "urllib" not in ua_of(seen["headers"]).lower()
    # The caller's own headers must survive being merged with the UA.
    assert seen["headers"].get("Authorization") == "Bearer k"

    mp.fetch_custom_catalog("https://api.groq.com/openai/v1", "k")
    assert ua_of(seen["headers"]) == mp._USER_AGENT
    assert seen["headers"].get("Authorization") == "Bearer k"


def test_custom_catalog_sends_no_auth_header_without_a_key(monkeypatch):
    """A keyless local server must not receive a bare ``Bearer``."""
    fake, seen = _record_urlopen(b'{"data": []}')
    monkeypatch.setattr(mp.urllib.request, "urlopen", fake)
    mp.fetch_custom_catalog("http://localhost:1234/v1", "")
    assert "Authorization" not in seen["headers"]
    assert seen["headers"].get("User-agent") == mp._USER_AGENT
