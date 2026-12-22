"""Pre-submit model liveness validation (D-120).

Motivation (D-119): Google sunset ``gemini-3-pro-preview`` while it was still
configured in models.py. The dead id only surfaced *after* a 60-chapter polish
batch had been submitted and processed — every block returned NOT_FOUND, the
round-trip was wasted, and the >50%-missing guard aborted the job. This module
validates a model *before* a job submits work, so a retired or invalid id fails
fast with an actionable error naming live alternatives.

Two independent signals, because neither alone is sufficient:

  1. **Catalog check** (provider ListModels) — free, consumes no tokens. Catches
     models the provider has fully delisted, and is the source of "live sibling"
     suggestions. CAVEAT: a provider may keep a model *listed* (Google even kept
     ``batchGenerateContent`` in its methods) after the serving backend starts
     rejecting it — exactly the D-119 failure. So catalog-present is necessary
     but not sufficient.

  2. **Micro-probe** — a 1-token real completion via litellm. Catches the
     "listed but not serveable" case (the actual D-119 failure: the model 404'd
     on real calls, both interactive in May and batch in June). Near-free.

**Fail-open philosophy.** This is a guard, not a gate. If our own checks cannot
reach the network (timeout, connection error), or the probe is inconclusive
(rate-limit, auth error, an unrelated BadRequest), we DO NOT block the job —
that would be strictly worse than today's behaviour. We block only on a
*positive* dead signal: catalog-absent, batch-incapable (Google), or a probe
NotFound / model-not-found. Everything ambiguous resolves to ``unknown`` and the
real submit proceeds.

Results are memoised per process (no disk cache, no TTL): jobs are started
manually and infrequently, so the cost is one free ListModels call plus one
tiny probe per (model, kind) per sidecar lifetime.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache

from app.models import MODELS
from app.custom_endpoint import (
    CUSTOM_PROVIDER,
    bare_model,
    endpoint_config,
    is_custom_model,
    litellm_overrides,
)

logger = logging.getLogger(__name__)

_CATALOG_TIMEOUT = 15.0
_PROBE_TIMEOUT = 20.0
# A user-supplied endpoint gets tighter deadlines than a provider API: the whole
# point of checking it is to answer "is this thing actually there?" quickly, and
# a local server that is up answers in milliseconds.
_CUSTOM_CATALOG_TIMEOUT = 6.0
_CUSTOM_PROBE_TIMEOUT = 30.0

# Substrings (case-insensitive) in provider error text that positively indicate
# a retired / invalid model. Used as the fallback signal when the exception is
# not litellm.NotFoundError (e.g. a 400 BadRequest carrying a "no longer
# available" body).
_DEAD_PATTERNS = (
    "no longer available",
    "model_not_found",
    "does not exist",
    "is not a valid model",
    "invalid model",
    "unknown model",
    "has been deprecated",
    "is deprecated",
    "has been removed",
)

# litellm exception class *names* that are transient or otherwise inconclusive —
# they say nothing about whether the model id is valid, so they map to
# ``unknown`` (fail-open). Matched by name so this module never has to import
# litellm just to classify, which keeps the unit tests litellm-free.
_INCONCLUSIVE_ERROR_NAMES = frozenset({
    "RateLimitError",
    "Timeout",
    "APITimeoutError",
    "APIConnectionError",
    "ServiceUnavailableError",
    "InternalServerError",
    "AuthenticationError",
    "PermissionDeniedError",
    "APIError",
})


@dataclass(frozen=True)
class Catalog:
    """Live model ids advertised by a provider's ListModels endpoint.

    ``batch_capable`` is the subset offered for batch jobs. Only Google exposes
    per-model generation methods, so for every other provider it equals ``ids``
    (we have no signal to narrow it and must not penalise on absence).
    """

    ids: frozenset[str]
    batch_capable: frozenset[str]


@dataclass(frozen=True)
class ModelStatus:
    model: str
    provider: str
    state: str  # "live" | "dead" | "unknown"
    reason: str
    suggestions: tuple[str, ...] = field(default_factory=tuple)


class ModelUnavailableError(RuntimeError):
    """Raised by :func:`assert_models_live` when a configured model is dead."""

    def __init__(self, statuses: list[ModelStatus]):
        self.statuses = list(statuses)
        parts = []
        for s in self.statuses:
            sug = f" Try instead: {', '.join(s.suggestions)}." if s.suggestions else ""
            parts.append(f"{s.model} ({s.provider}) — {s.reason}.{sug}")
        super().__init__(
            "Selected model is no longer available at the provider. "
            + " ".join(parts)
            + " Update the model in Settings and try again."
        )


# ── catalog (ListModels) ──────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _ca_context() -> ssl.SSLContext | None:
    """The trust store every ``urlopen`` in this module must verify against.

    Left to itself, urllib verifies against OpenSSL's compiled-in OPENSSLDIR.
    For the python.org interpreter PyInstaller freezes into the .app that is
    ``/Library/Frameworks/Python.framework/Versions/3.12/etc/openssl/cert.pem``
    — a path inside the *build* interpreter that exists on no user's machine,
    and on a dev machine only if Install Certificates.command was ever run. So
    every HTTPS ``urlopen`` in the packaged app failed the handshake and came
    back as ``URLError``. litellm hid it: httpx verifies against certifi, which
    the bundle already ships, so real translation calls worked throughout.

    Where the failure fell open it was near-invisible (a provider catalog check
    silently skipped). For a custom endpoint it was fatal:
    :func:`check_custom_model` reads "unreachable" as dead by design, so every
    model the user chose was rejected before one request left the machine.

    ``None`` (certifi absent) restores the previous behaviour rather than
    breaking the check — certifi ships with litellm, so this is belt and braces.
    """
    try:
        import certifi
    except ImportError:
        logger.warning("model_preflight: certifi unavailable — "
                       "falling back to the system trust store")
        return None
    return ssl.create_default_context(cafile=certifi.where())


# urllib otherwise announces itself as ``Python-urllib/3.12``, which Cloudflare
# rejects outright — Groq answers such a request with 403 and body
# ``error code: 1010`` even when the key is valid. Measured: any other value,
# including no header at all, gets a 200. It costs us the catalog signal exactly
# where it is most useful (a user-supplied endpoint, where a mistyped model id is
# the common error and this call is what names the alternatives).
_USER_AGENT = "Libyx"


def _http_json(url: str, headers: dict[str, str]) -> dict:
    req = urllib.request.Request(
        url, headers={"User-Agent": _USER_AGENT, **headers})
    with urllib.request.urlopen(
            req, timeout=_CATALOG_TIMEOUT, context=_ca_context()) as resp:
        return json.load(resp)


def _catalog_anthropic(key: str) -> Catalog:
    data = _http_json(
        "https://api.anthropic.com/v1/models?limit=1000",
        {"x-api-key": key, "anthropic-version": "2023-06-01"},
    )
    ids = frozenset(m["id"] for m in data.get("data", []) if m.get("id"))
    return Catalog(ids=ids, batch_capable=ids)


def _catalog_openai(key: str) -> Catalog:
    data = _http_json(
        "https://api.openai.com/v1/models",
        {"Authorization": f"Bearer {key}"},
    )
    ids = frozenset(m["id"] for m in data.get("data", []) if m.get("id"))
    return Catalog(ids=ids, batch_capable=ids)


def _catalog_mistral(key: str) -> Catalog:
    data = _http_json(
        "https://api.mistral.ai/v1/models",
        {"Authorization": f"Bearer {key}"},
    )
    ids = frozenset(m["id"] for m in data.get("data", []) if m.get("id"))
    return Catalog(ids=ids, batch_capable=ids)


def _catalog_deepseek(key: str) -> Catalog:
    # Same wire shape as OpenAI/Mistral: Bearer auth, {"object":"list","data":[…]}.
    # batch_capable is the full id set only because nothing ever asks: DeepSeek
    # has no batch API, so jobs.py refuses the provider long before a catalog is
    # consulted with want_batch=True.
    #
    # NOTE the TLS detail — this endpoint is the one that actually needs
    # _ca_context(): a plain system-trust-store request to api.deepseek.com fails
    # with CERTIFICATE_VERIFY_FAILED on macOS (measured 2026-08-11), where the
    # other three providers happen to succeed either way.
    data = _http_json(
        "https://api.deepseek.com/models",
        {"Authorization": f"Bearer {key}"},
    )
    ids = frozenset(m["id"] for m in data.get("data", []) if m.get("id"))
    return Catalog(ids=ids, batch_capable=ids)


def _catalog_google(key: str) -> Catalog:
    # Key travels in the query string per Google's API; never logged.
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models"
        f"?key={key}&pageSize=1000"
    )
    data = _http_json(url, {})
    ids: set[str] = set()
    batch: set[str] = set()
    for m in data.get("models", []):
        name = m.get("name") or ""
        if name.startswith("models/"):
            name = name[len("models/"):]
        if not name:
            continue
        ids.add(name)
        if "batchGenerateContent" in (m.get("supportedGenerationMethods") or []):
            batch.add(name)
    return Catalog(ids=frozenset(ids), batch_capable=frozenset(batch))


_CATALOG_FETCHERS = {
    "anthropic": _catalog_anthropic,
    "openai": _catalog_openai,
    "mistral": _catalog_mistral,
    "google": _catalog_google,
    "deepseek": _catalog_deepseek,
}


def fetch_catalog(provider: str, api_key: str | None) -> Catalog | None:
    """Return the provider's live model catalog, or ``None`` on any failure.

    Returning ``None`` (rather than raising) is the fail-open contract: callers
    treat an unreachable catalog as "no information", not as "model dead". A bad
    key (401) therefore also yields ``None`` — a key problem is the real
    submit's job to report, not this preflight's.
    """
    fetcher = _CATALOG_FETCHERS.get(provider)
    if fetcher is None or not api_key:
        return None
    try:
        return fetcher(api_key)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        logger.warning(
            "model_preflight: catalog fetch failed for %s (%s) — "
            "skipping catalog check (fail-open)",
            provider, type(exc).__name__,
        )
        return None


# ── probe (1-token real call) ─────────────────────────────────────────────────


def _short(text: str, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[:limit] + "…"


def _classify_probe_error(exc: BaseException) -> tuple[str, str]:
    """Map a probe exception to ``(state, reason)``.

    ``NotFoundError`` (litellm's 404 type) is the strongest dead signal and the
    one that fired for ``gemini-3-pro-preview``. Transient / auth errors are
    inconclusive → ``unknown``. Anything else is ``dead`` only if its message
    matches a known model-not-found pattern (covers providers that return a 400
    for a retired id), else ``unknown`` — so e.g. "max_tokens unsupported on
    reasoning models" never false-positives as a dead model.
    """
    name = type(exc).__name__
    msg = str(exc)
    if name == "NotFoundError":
        return "dead", f"provider returned NotFound (404): {_short(msg)}"
    if name in _INCONCLUSIVE_ERROR_NAMES:
        return "unknown", f"probe inconclusive ({name})"
    low = msg.lower()
    if any(p in low for p in _DEAD_PATTERNS):
        return "dead", f"provider rejected model id: {_short(msg)}"
    return "unknown", f"probe inconclusive ({name})"


def _remember_ceiling(model_id: str, response) -> None:
    """Store the ceiling the probe response advertises. Never raises.

    Imported lazily, and the extraction is reused rather than reimplemented:
    `_extract_rate_limit_headers` already knows every provider's header
    spelling and litellm's "llm_provider-" prefixing. This module is on the
    fail-open path, so a bookkeeping error must never turn a healthy probe into
    a dead one.
    """
    try:
        from app.rate_limit_ceilings import remember
        from app.translator import _extract_rate_limit_headers

        remember(model_id, _extract_rate_limit_headers(response))
    except Exception:  # noqa: BLE001 — a guard must not become a gate
        logger.debug("probe: could not record ceiling for %s", model_id,
                     exc_info=True)


async def probe_model(
    model_id: str,
    provider: str,
    *,
    timeout: float = _PROBE_TIMEOUT,
    extra_kwargs: dict | None = None,
) -> tuple[str, str]:
    """Fire a 1-token completion at ``model_id`` and classify the outcome.

    Relies on the API key being present in the environment (the runtime reality:
    the Tauri shell injects keys into the sidecar's env, and litellm reads them
    per provider). Returns ``(state, reason)`` with state live | dead | unknown.

    ``extra_kwargs`` carries the routing a custom endpoint needs (``model``
    rewritten to the ``openai/`` wire form, plus ``api_base`` and ``api_key``).
    It goes through the raw litellm call, NOT through
    ``_acompletion_with_backoff`` — deliberately: this is the fail-fast check,
    and the backoff wrapper would turn an unreachable endpoint into ~100s of
    retries, which is the exact failure the check exists to prevent.
    """
    try:
        import litellm  # lazy: litellm spins up thread pools at import time
    except Exception as exc:  # noqa: BLE001 — litellm missing/broken
        return "unknown", f"litellm unavailable ({type(exc).__name__})"
    kwargs = {
        "model": model_id,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "timeout": timeout,
    }
    kwargs.update(extra_kwargs or {})
    # Keyed on `model_id`, not the rewritten wire id: a `custom/` model named
    # after GPT-6 is someone's own server and keeps plain `max_tokens`.
    from app.translator import _adapt_openai_kwargs_for_litellm
    _adapt_openai_kwargs_for_litellm(model_id, kwargs)
    try:
        resp = await litellm.acompletion(**kwargs)
        # The response was previously discarded without even being bound. It
        # carries this model's rate-limit CEILING on this key's tier, which is
        # the one moment a brand-new user — who has translated nothing yet and
        # so has no history to learn from — can be told what their limits are
        # before their first job. There is no endpoint to ask instead
        # (docs/RATE_LIMIT_CEILING_INVESTIGATION.md §1), and this call is
        # already being made and already paid for.
        _remember_ceiling(model_id, resp)
        return "live", "probe ok"
    except Exception as exc:  # noqa: BLE001 — classified, never propagated
        return _classify_probe_error(exc)


# ── custom endpoint ───────────────────────────────────────────────────────────


def fetch_custom_catalog(base_url: str, api_key: str) -> tuple[str, tuple[str, ...]]:
    """``GET {base_url}/models`` against a user-supplied endpoint.

    Returns ``(state, ids)``:
      ``"ok"``          — answered with an OpenAI-shaped ``{"data":[{"id":…}]}``
      ``"unreachable"`` — nothing listening, refused, DNS failure, TLS failure
      ``"unknown"``     — reachable, but ``/models`` is missing, slow, or a
                          different shape. Several OpenAI-compatible servers do
                          not implement it, so this must never be treated as
                          dead — and neither must a server that took longer
                          than ``_CUSTOM_CATALOG_TIMEOUT`` to answer, which is
                          an ordinary thing for a hosted proxy listing a few
                          hundred models to do.

    This is the honest half of a "Test connection": a 200 here proves an
    OpenAI-shaped server is listening, and nothing more — not that the model is
    loaded, not that generation works. The probe covers the rest.
    """
    url = f"{base_url}/models"
    headers = {"User-Agent": _USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(
                req, timeout=_CUSTOM_CATALOG_TIMEOUT,
                context=_ca_context()) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as exc:
        # The host answered — it just does not serve this path. Reachable.
        logger.info("custom catalog: HTTP %s from %s", exc.code, url)
        return "unknown", ()
    except TimeoutError:
        # A read timeout: the connection was made and the server is composing an
        # answer, it is simply slower than the budget. A cloud endpoint listing
        # a few hundred models routinely is. Slow is not dead.
        logger.info("custom catalog: %s did not answer within %ss",
                    url, _CUSTOM_CATALOG_TIMEOUT)
        return "unknown", ()
    except urllib.error.URLError as exc:
        # A connect timeout arrives wrapped. Same reading, and NOT the refusal
        # the "unreachable" verdict was built for: that one is immediate and
        # definitive, this one is six seconds of no opinion.
        if isinstance(exc.reason, TimeoutError):
            logger.info("custom catalog: %s timed out connecting", url)
            return "unknown", ()
        logger.info("custom catalog: %s unreachable (%r)", url, exc.reason)
        return "unreachable", ()
    except ValueError as exc:  # json.JSONDecodeError, and anything like it
        # Bytes came back and they were not JSON — a gateway's HTML login page,
        # a proxy error document. The host is answering; this path just is not
        # the catalog. Same verdict as a 404 on it.
        logger.info("custom catalog: %s answered non-JSON (%s)",
                    url, type(exc).__name__)
        return "unknown", ()
    except Exception as exc:  # noqa: BLE001 — DNS, TLS, refused
        logger.info("custom catalog: %s unreachable (%s)", url, type(exc).__name__)
        return "unreachable", ()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return "unknown", ()
    ids = tuple(
        str(item["id"]) for item in data
        if isinstance(item, dict) and item.get("id")
    )
    return ("ok", ids) if ids else ("unknown", ())


async def check_custom_model(model_id: str, *, want_batch: bool) -> ModelStatus:
    """Liveness for an id on the user's own endpoint.

    Diverges from this module's fail-open rule in exactly one place, and on
    purpose: an **unreachable** endpoint is reported dead. For a provider API,
    "we could not reach it" is usually our network and blocking would be worse
    than trying. For a user-supplied endpoint it is nearly always "the server
    isn't running" — the single most common failure of this feature class — and
    proceeding is measurably worse: connection-refused surfaces as
    ``InternalServerError``, which the retry wrapper treats as transient, so
    every call would burn the full 10/30/60s backoff before failing. Fast and
    honest beats slow and hopeful.

    Everything else stays fail-open: a server that does not implement
    ``/models``, answers it in a non-OpenAI shape, or is merely slow to answer
    it, still gets the probe. The divergence is "the server refused us", not
    "we did not manage to read the catalog" — a timeout is the second, and
    reporting it as the first told users their working endpoint was down.
    """
    cfg = endpoint_config()
    if cfg is None:
        return ModelStatus(
            model_id, CUSTOM_PROVIDER, "dead",
            "no custom endpoint is configured — add its address in Settings",
        )
    if want_batch:
        return ModelStatus(
            model_id, CUSTOM_PROVIDER, "dead",
            "batch jobs are not available on a custom endpoint — "
            "use the realtime path instead",
        )

    bare = bare_model(model_id)
    state, ids = await asyncio.to_thread(
        fetch_custom_catalog, cfg.base_url, cfg.api_key)

    if state == "unreachable":
        return ModelStatus(
            model_id, CUSTOM_PROVIDER, "dead",
            f"nothing answered at {cfg.base_url} — check that the server is "
            f"running and that the address is right",
        )
    if state == "ok" and bare not in ids:
        # The server listed its models and this is not one of them. Naming what
        # it *does* serve turns the single most common typo into a one-click fix.
        return ModelStatus(
            model_id, CUSTOM_PROVIDER, "dead",
            f"the server at {cfg.base_url} is running but does not serve "
            f"a model called {bare!r}",
            tuple(f"custom/{i}" for i in ids[:6]),
        )

    probe_state, reason = await probe_model(
        model_id, CUSTOM_PROVIDER,
        timeout=_CUSTOM_PROBE_TIMEOUT,
        extra_kwargs=litellm_overrides(model_id),
    )
    if probe_state == "dead":
        return ModelStatus(model_id, CUSTOM_PROVIDER, "dead", reason)
    if probe_state == "live":
        return ModelStatus(
            model_id, CUSTOM_PROVIDER, "live",
            "endpoint reachable and the model answered")
    return ModelStatus(model_id, CUSTOM_PROVIDER, "unknown", reason)


# ── combined check ────────────────────────────────────────────────────────────

_catalog_cache: dict[str, Catalog] = {}
_status_cache: dict[tuple, ModelStatus] = {}


def clear_cache() -> None:
    """Drop memoised catalogs and statuses (tests, or to force a re-check)."""
    _catalog_cache.clear()
    _status_cache.clear()


_PRESET_MARKER = "@preset/"


def is_openrouter_preset(model_id: str) -> bool:
    """True for an OpenRouter *preset* id (``openrouter/@preset/<name>``).

    A preset is a user-defined routing profile stored on the user's OpenRouter
    account, not a model the ``/models`` catalog lists — so the catalog half of
    ``check_model`` would report every one of them dead. The probe still works
    (and is the half that matters: it is what catches a preset whose provider
    routing is empty), so presets get probe-only treatment.
    """
    return model_id.startswith("openrouter/") and _PRESET_MARKER in model_id


def preflight_target(model_id: str) -> tuple[str, str] | None:
    """The ``(model_id, provider)`` pair to pre-flight, or None when nothing here
    can check this id.

    The four call sites used to inline this as "registry hit, else custom, else
    give up". The give-up branch is the hole D-359's K4 named and a field report
    then walked into: an id outside ``MODELS`` — every OpenRouter model the user
    adds themself, and every preset — got NO check at all. In that report a
    preset with empty provider routing took two runs down with a raw
    ``litellm.NotFoundError``, each after ~47 s of glossary rendering and prompt
    building that a 1-token probe would have spared.
    """
    from app.models import _provider_of_model, find_model
    model_def = find_model(model_id)
    if model_def is not None:
        return (model_id, model_def.provider)
    if is_custom_model(model_id):
        return (model_id, CUSTOM_PROVIDER)
    provider = _provider_of_model(model_id)
    if provider != "unknown":
        return (model_id, provider)
    return None


def _bare(model_id: str) -> str:
    """Strip the LiteLLM ``provider/`` prefix → the form list endpoints return."""
    for prefix in ("gemini/", "mistral/", "openai/", "anthropic/", "openrouter/",
                   "deepseek/"):
        if model_id.startswith(prefix):
            return model_id[len(prefix):]
    return model_id


# Ids a provider still ROUTES but no longer LISTS, mapped to the name the
# catalog carries instead. Absence from `/models` is normally a reliable death
# certificate — that is the whole basis of the catalog check — but a rename
# breaks that equivalence: the old id keeps working while quietly leaving the
# listing, so a catalog-only verdict declares a healthy model dead.
#
# DeepSeek did exactly this on 2026-09-10, dropping the version from the id.
# `deepseek-v4-flash` — Libyx's default DeepSeek model — vanished from the
# catalog while continuing to answer normally, and preflight refused every
# DeepSeek job with "retired or invalid id" while the model itself was fine.
#
# An entry here is a claim that the old id STILL WORKS, so it must be retired
# once the provider actually stops routing it — at which point the probe is
# what catches that, one 1-token call instead of a whole run.
_CATALOG_RENAMES: dict[str, str] = {
    "deepseek-v4-flash": "deepseek-flash",
}


def _catalog_names(bare: str) -> tuple[str, ...]:
    """Every name the catalog might legitimately carry ``bare`` under."""
    renamed = _CATALOG_RENAMES.get(bare)
    return (bare,) if renamed is None else (bare, renamed)


def _suggestions(
    provider: str, exclude_id: str, catalog: Catalog | None, want_batch: bool,
) -> tuple[str, ...]:
    """Live sibling models from the registry, for the error message.

    When a catalog is available, only models the provider currently lists (and,
    for batch jobs, lists as batch-capable) are suggested. Without a catalog we
    fall back to registry siblings — better a maybe-stale hint than none.
    """
    out: list[str] = []
    for m in MODELS:
        if m.provider != provider or m.id == exclude_id:
            continue
        if catalog is not None:
            names = _catalog_names(_bare(m.id))
            if not any(name in catalog.ids for name in names):
                continue
            if want_batch and not any(
                name in catalog.batch_capable for name in names
            ):
                continue
        out.append(m.id)
    return tuple(out)


async def _get_catalog(provider: str, api_key: str | None) -> Catalog | None:
    cached = _catalog_cache.get(provider)
    if cached is not None:
        return cached
    catalog = await asyncio.to_thread(fetch_catalog, provider, api_key)
    if catalog is not None:
        _catalog_cache[provider] = catalog
    return catalog


async def check_model(
    model_id: str,
    provider: str,
    *,
    want_batch: bool,
    api_key: str | None = None,
    use_probe: bool = True,
) -> ModelStatus:
    """Resolve whether ``model_id`` is usable at ``provider`` right now.

    Catalog first (cheap, and a definitive absence short-circuits the probe),
    then the probe. See the module docstring for the fail-open contract.
    """
    # Deliberately ahead of the cache and never memoised: a provider API stays up
    # for a sidecar's lifetime, but a local server is a process the user can stop
    # between two runs. A cached "live" would send the next run straight back
    # into the backoff cascade this check exists to avoid. One HTTP GET plus a
    # 1-token completion is cheap enough to repeat.
    if is_custom_model(model_id):
        return await check_custom_model(model_id, want_batch=want_batch)

    cache_key = (model_id, provider, want_batch, use_probe)
    cached = _status_cache.get(cache_key)
    if cached is not None:
        return cached

    if api_key is None:
        # Standalone callers (the diagnostic script) may not pass a key; the
        # runtime callers always do. Lazy import avoids a module-level cycle.
        from app.batch_providers import get_api_key
        api_key = get_api_key(provider)
    if not api_key:
        return ModelStatus(model_id, provider, "unknown", "no API key available")

    # A preset is not in any catalog by construction — consulting one would
    # report every preset dead. Probe-only; see is_openrouter_preset.
    catalog = (
        None if is_openrouter_preset(model_id)
        else await _get_catalog(provider, api_key)
    )
    bare = _bare(model_id)

    def _finish(status: ModelStatus) -> ModelStatus:
        if status.state in ("live", "dead"):
            _status_cache[cache_key] = status
        return status

    if catalog is not None:
        names = _catalog_names(bare)
        if not any(name in catalog.ids for name in names):
            return _finish(ModelStatus(
                model_id, provider, "dead",
                "not in the provider's model catalog (retired or invalid id)",
                _suggestions(provider, model_id, catalog, want_batch),
            ))
        if want_batch and not any(
            name in catalog.batch_capable for name in names
        ):
            return _finish(ModelStatus(
                model_id, provider, "dead",
                "the provider no longer offers this model for batch jobs",
                _suggestions(provider, model_id, catalog, want_batch),
            ))

    if not use_probe:
        if catalog is not None:
            return _finish(ModelStatus(
                model_id, provider, "live", "in catalog (probe disabled)"))
        return ModelStatus(
            model_id, provider, "unknown", "catalog unavailable; probe disabled")

    state, reason = await probe_model(model_id, provider)
    if state == "dead":
        return _finish(ModelStatus(
            model_id, provider, "dead", reason,
            _suggestions(provider, model_id, catalog, want_batch),
        ))
    if state == "live":
        detail = "catalog + probe ok" if catalog is not None else "probe ok"
        return _finish(ModelStatus(model_id, provider, "live", detail))
    # Probe inconclusive — never block on it.
    prefix = "in catalog; " if catalog is not None else ""
    return ModelStatus(model_id, provider, "unknown", prefix + reason)


def _dedupe(models) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for model_id, provider in models:
        key = (model_id, provider)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


async def assert_models_live(
    models,
    *,
    want_batch: bool,
    use_probe: bool = True,
) -> list[ModelStatus]:
    """Validate ``(model_id, provider)`` pairs; raise if any is definitively dead.

    Inconclusive (``unknown``) results are logged and tolerated — the caller
    proceeds and lets the real submit surface any remaining problem. Raises
    :class:`ModelUnavailableError` listing every dead model and its live
    alternatives.
    """
    statuses: list[ModelStatus] = []
    dead: list[ModelStatus] = []
    for model_id, provider in _dedupe(models):
        status = await check_model(
            model_id, provider, want_batch=want_batch, use_probe=use_probe)
        statuses.append(status)
        if status.state == "dead":
            logger.warning(
                "model_preflight: %s (%s) is DEAD — %s",
                model_id, provider, status.reason,
            )
            dead.append(status)
        elif status.state == "unknown":
            logger.info(
                "model_preflight: %s (%s) inconclusive — %s (proceeding)",
                model_id, provider, status.reason,
            )
    if dead:
        raise ModelUnavailableError(dead)
    return statuses
