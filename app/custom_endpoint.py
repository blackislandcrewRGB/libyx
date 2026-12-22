"""User-supplied OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, Together, …).

Scoped as a degraded expert-mode provider: realtime translate only — no batch API,
no polish pass, no prompt caching, no cost estimation, excluded from the
calibration corpus. See docs/CUSTOM_ENDPOINTS_INVESTIGATION.md.

Three things in here are load-bearing and each was measured against litellm 1.91.3
(the pin) with a mock OpenAI-compatible server; do not "simplify" them away:

1. **The internal id is ``custom/<model>``, never ``openai/<model>``.**
   The app switches five behaviours on model-id prefixes. An ``openai/`` prefix
   makes ``llm_cache._is_openai_model`` true, which appends a 7047-char cache
   padding block to every system prompt for a cache the endpoint does not have
   (measured: a 600-char prompt became 7647). It also picks OpenAI's concurrency
   of 8 and OpenAI's timeout. Keeping ``custom/`` internally lands the id in the
   "unknown" bucket of every prefix test — which is exactly where it belongs —
   and the rewrite to ``openai/`` happens at one point, inside the litellm call
   (``translator._acompletion_with_backoff``).

2. **``api_key`` is ALWAYS passed explicitly, even to a keyless local server.**
   Measured: litellm's openai route falls back to ``OPENAI_API_KEY`` from the
   environment, and the Tauri shell injects the user's real OpenAI key into the
   sidecar env on every run. A call that omits ``api_key`` therefore posts the
   user's paid OpenAI key to whatever host they typed, as a Bearer token. Never
   omit it. ``_DUMMY_KEY`` covers the keyless case (the upstream openai client
   requires a non-empty string and raises client-side without one).

3. **We own the ``/v1`` path segment.** Measured: litellm normalises a trailing
   slash, but neither adds a missing ``/v1`` nor collapses a doubled one. Both
   are the top recurring support issue for this feature class in comparable apps.

Config arrives as environment variables injected by the Tauri shell from
``api_keys.json`` (see src-tauri/src/keychain.rs). ``LIBYX_CUSTOM_*`` names are
deliberately not names litellm reads — in particular we must NEVER set
``OPENAI_BASE_URL`` / ``OPENAI_API_BASE``, which litellm honours as a fallback
base URL and which would redirect real OpenAI calls (measured).
"""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, replace
from urllib.parse import urlsplit, urlunsplit

# The internal prefix. Chosen so every provider-detection helper in the app
# (translator._provider_from_model, llm_cache._is_*_model, models._provider_of_model,
# db.rs provider_from_model, main.ts modelToProvider) lands it in its own
# "unknown"/"other" bucket, all of which already have graceful defaults.
CUSTOM_PREFIX = "custom/"

# Provider name that _provider_from_model derives from the prefix. Used as the
# key for the semaphore and timeout lookups.
CUSTOM_PROVIDER = "custom"

# Non-empty placeholder for keyless servers (Ollama, llama.cpp, LM Studio).
# The upstream openai client raises before sending if the key is empty, so
# something must be sent; the value is ignored by servers that do not check it.
_DUMMY_KEY = "libyx-no-key"

MODE_LOCAL = "local"
MODE_CLOUD = "cloud"


@dataclass(frozen=True)
class EndpointTuning:
    """Per-mode call constants.

    ``max_output_tokens`` and ``max_blocks_per_batch`` MUST move together: the
    realtime path asks the model for one JSON reply covering the whole batch, so
    a token cap below what the batch needs truncates the reply, fails the JSON
    parse, and sends every block to paid per-block rescue. The stock values are
    64 blocks / 16000 tokens; these scale both down by the same factor.

    Timeouts are derived from the throughput a machine can actually deliver: a
    local model generates 10-55 tok/s (docs/CUSTOM_ENDPOINTS_INVESTIGATION.md
    §D2), so an 8000-token reply legitimately takes 150-800s. The stock 120s
    default would time out every single call — this is the difference between
    the local path working and not working at all.
    """

    parallel: int
    timeout_s: float
    max_output_tokens: int
    max_blocks_per_batch: int
    # How many times the ladder may wait and ask again before its last attempt,
    # the least it waits each time, and whether a 524 may lower the batch size
    # for the rest of the run. The defaults are what every call did before these
    # could be set (D-691), so an untouched endpoint behaves exactly as before.
    retries: int = 3
    min_wait_s: float = 0.0
    adaptive_batch: bool = True
    # Ask for the reply as a stream (D-693). Off unless the user turns it on:
    # it helps only a gateway that passes bytes through as they arrive.
    stream: bool = False
    # The user's thinking level (D-697), sent as `reasoning_effort`; None sends
    # nothing, which is what every call did before it could be set.
    reasoning: str | None = None


# A single local server has one GPU: three concurrent requests do not go faster,
# they go three times slower each and triple the timeout risk. A cloud host is
# the opposite — serial requests waste its throughput — but we still stay under
# the stock OpenAI cap of 8 because an unknown host's rate limits are unknown.
TUNING: dict[str, EndpointTuning] = {
    MODE_LOCAL: EndpointTuning(
        parallel=1, timeout_s=1800.0, max_output_tokens=8000, max_blocks_per_batch=16,
    ),
    MODE_CLOUD: EndpointTuning(
        parallel=6, timeout_s=600.0, max_output_tokens=12000, max_blocks_per_batch=32,
    ),
}

# The user's own numbers from Settings (D-690) are held to these. The timeout
# floor is the point below which no reply of useful size can arrive; the ceiling
# matches the investigation's range and is well past the local mode's 1800. The
# concurrency ceiling is the stock OpenAI cap the cloud mode already stays under.
# Mirrored by keychain.rs `save_custom_endpoint` and the settings card, which
# validate first — this is the fail-safe for a hand-edited file.
#
# D-697 raised the timeout ceiling from 3600 to 7200 with the output ceiling
# below: a reasoning model allowed 128 000 tokens at the ~46 tokens/s measured on
# qwen3.8-max via OpenRouter needs ~46 minutes for one reply, and a local model at
# 25 tokens/s would not finish inside an hour.
TIMEOUT_MIN_S, TIMEOUT_MAX_S = 30, 7200
PARALLEL_MIN, PARALLEL_MAX = 1, 8
# D-697. The longest reply one request may write, thinking included. The floor is
# half the local mode's; the ceiling is the 131 072 OpenRouter lists for the model
# that prompted this, rounded down. Never applied below what the batch needs —
# see CustomEndpoint.tuning.
MAX_TOKENS_MIN, MAX_TOKENS_MAX = 4000, 128000
# D-697. Sent as `reasoning_effort` — the OpenAI field, which OpenRouter reads
# too (measured: `none` came back as a refusal naming reasoning, so it arrived).
# `none` is Off. A model that cannot stop thinking refuses it with a 400, which
# translator._custom_reasoning_refused turns into a message naming the setting.
REASONING_LEVELS = ("none", "low", "medium", "high")
# D-691. Blocks: the range the user who asked for this named; below 4 a chapter
# is nearly a request per paragraph, above 32 one JSON reply outgrows what an
# unknown server may be willing to return. Retries: the ladder's own length.
# Minimum wait: up to the Retry-After cap, which is the longest wait Libyx takes.
BLOCKS_MIN, BLOCKS_MAX = 4, 32
RETRIES_MIN, RETRIES_MAX = 0, 3
MIN_WAIT_MIN_S, MIN_WAIT_MAX_S = 0, 300


def _bounded_int(raw: str | None, low: int, high: int) -> int | None:
    """An integer setting held to [low, high], or None when unset or not a number."""
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return max(low, min(high, value))


@dataclass(frozen=True)
class CustomEndpoint:
    base_url: str
    api_key: str
    mode: str
    # What the user set in Settings; None means automatic — the mode's value,
    # and for the batch size the mode's value lowered by a 524 (D-690, D-691).
    timeout_s: float | None = None
    parallel: int | None = None
    max_blocks: int | None = None
    retries: int | None = None
    min_wait_s: float | None = None
    stream: bool = False
    # D-697: the longest reply and the thinking level; None means automatic.
    max_output_tokens: int | None = None
    reasoning: str | None = None

    @property
    def tuning(self) -> EndpointTuning:
        base = TUNING.get(self.mode, TUNING[MODE_LOCAL])
        blocks = self.max_blocks if self.max_blocks is not None else base.max_blocks_per_batch
        # The output ceiling must cover the batch (see EndpointTuning), so a
        # chosen size brings a ceiling at the mode's own tokens per block —
        # rounded up. Never below the mode's: a ceiling is not a target, and the
        # glossary passes are clamped by the same number.
        per_block_ceiling = -(-blocks * base.max_output_tokens // base.max_blocks_per_batch)
        # A ceiling the user chose is used as it is — raised for a model that
        # thinks, or lowered for a server that refuses a large `max_tokens` —
        # but never below what the batch needs, or every reply is cut mid-JSON.
        tokens = (max(self.max_output_tokens, per_block_ceiling)
                  if self.max_output_tokens is not None
                  else max(base.max_output_tokens, per_block_ceiling))
        return replace(
            base,
            timeout_s=self.timeout_s if self.timeout_s is not None else base.timeout_s,
            parallel=self.parallel if self.parallel is not None else base.parallel,
            max_blocks_per_batch=blocks,
            max_output_tokens=tokens,
            retries=self.retries if self.retries is not None else base.retries,
            min_wait_s=self.min_wait_s if self.min_wait_s is not None else base.min_wait_s,
            adaptive_batch=self.max_blocks is None,
            stream=self.stream,
            reasoning=self.reasoning,
        )


# ── model ids ────────────────────────────────────────────────────────────────


def is_custom_model(model_id: str | None) -> bool:
    """True for an id on the custom endpoint. Cheap enough to call anywhere."""
    return bool(model_id) and model_id.startswith(CUSTOM_PREFIX)


def bare_model(model_id: str) -> str:
    """``custom/qwen3:8b`` → ``qwen3:8b``.

    The bare form is what the server expects and what ``GET /models`` reports;
    it may itself contain slashes (``custom/meta-llama/Llama-3.3-70B``), so
    strip only the one known prefix.
    """
    if is_custom_model(model_id):
        return model_id[len(CUSTOM_PREFIX):]
    return model_id


def to_litellm_model(model_id: str) -> str:
    """``custom/qwen3:8b`` → ``openai/qwen3:8b`` — the wire form.

    Applied at exactly one place (the litellm call) so nothing else in the app
    ever sees an ``openai/`` prefix it would mis-handle. See module docstring §1.
    """
    return f"openai/{bare_model(model_id)}"


# ── URL handling ─────────────────────────────────────────────────────────────


def normalize_base_url(raw: str) -> str:
    """Normalise a user-typed base URL to exactly one ``/v1`` and no trailing slash.

    Measured against litellm 1.91.3: the upstream openai client appends
    ``/chat/completions`` and normalises a trailing slash, but it neither adds a
    missing ``/v1`` nor collapses a doubled one — so ``http://localhost:11434``
    silently becomes ``POST /chat/completions`` (404) and ``…/v1/v1`` stays
    doubled (404). Both are the #1 recurring support issue for this feature in
    comparable apps, so we fix them here rather than explaining them in docs.

    Deliberately NOT applied: LiteLLM Proxy is documented as serving at a bare
    ``http://host:4000`` with ``/v1`` optional, and some gateways mount the API
    under a path prefix. Appending ``/v1`` is still the right default because it
    is correct for every server in the target set that requires it, and a proxy
    user can see and correct the normalised value in the UI before saving.

    Returns "" for input that is not a usable http(s) URL, so callers can treat
    empty as "not configured".

    Any ``user:password@`` is dropped. The base URL is not a secret — it is
    formatted into ModelUnavailableError messages (app/model_preflight.py),
    which reach job_state.error and from there the bug report, and into
    sidecar.log; none of that is key-redacted, and the Settings copy promises
    keys are stripped from a report. Rebuilding the authority from
    hostname/port rather than netloc makes carrying a credential structurally
    impossible rather than a thing to remember. The UI rejects such a URL
    outright with an explanation (normalizeCustomBaseUrl in src/main.ts), so
    this is the fail-safe behind that, not the user-facing message.
    """
    raw = (raw or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"http://{raw}"
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""

    # Rebuild the authority from hostname + port, which excludes userinfo.
    # `.port` raises ValueError on a malformed port; that is not a usable URL.
    try:
        port = parts.port
    except ValueError:
        return ""
    host = parts.hostname or ""
    if not host:
        return ""
    if ":" in host:            # IPv6 literal — urlsplit strips the brackets
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host

    # Collapse repeated slashes inside the path, then drop trailing ones.
    segments = [s for s in parts.path.split("/") if s]
    # Drop every trailing "v1" so a doubled one collapses, then add exactly one.
    while segments and segments[-1].lower() == "v1":
        segments.pop()
    segments.append("v1")
    path = "/" + "/".join(segments)
    # Query and fragment are meaningless on a base URL and break path joining.
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def _hostname(base_url: str) -> str:
    try:
        return (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        return ""


# Hostnames that always name a machine the user controls. ``.local`` is mDNS;
# ``.ts.net`` is Tailscale MagicDNS; the two ``*.internal`` names are how a
# container reaches its host under Docker Desktop and Podman respectively.
_LOCAL_HOSTS = frozenset({
    "localhost", "host.docker.internal", "host.containers.internal",
})
_LOCAL_SUFFIXES = (".local", ".ts.net")

# Address ranges named explicitly rather than deferring to
# ``ipaddress.is_private``, which is a different question: it answers "is this in
# an IANA special-purpose block", so it is True for 0.1.2.3, 255.255.255.255 and
# the 2001:db8:: documentation range — none of which is a machine anyone runs a
# model on. Naming the ranges also keeps the TypeScript mirror
# (``customLooksLocal`` in src/main.ts) writable as the same list, which is what
# ``tests/test_custom_endpoint_local_parity.py`` pins the two to.
#
# 100.64.0.0/10 is CGNAT and is what Tailscale hands out — the docstring's "a
# user tunnelling to their own box" case, and the reason it is here.
_LOCAL_NETS = (
    "127.0.0.0/8",      # loopback
    "10.0.0.0/8",       # RFC1918
    "172.16.0.0/12",    # RFC1918
    "192.168.0.0/16",   # RFC1918
    "169.254.0.0/16",   # link-local
    "100.64.0.0/10",    # CGNAT — Tailscale
    "0.0.0.0/32",       # unspecified; "bind all" typed as an address
    "::1/128",          # IPv6 loopback
    "::/128",           # IPv6 unspecified
    "fc00::/7",         # IPv6 unique-local
    "fe80::/10",        # IPv6 link-local
)
_LOCAL_NETWORKS = tuple(ipaddress.ip_network(n) for n in _LOCAL_NETS)


def looks_local(base_url: str) -> bool:
    """True when the URL points at this machine or the local network.

    Used only to preselect the mode in the UI — the user always sees and can
    change the result. Still worth getting right: ``TUNING`` makes cloud mean six
    concurrent requests under a 600 s timeout, and a local model needs 150-800 s
    for one reply, so a wrong preselect is the difference between the local path
    working and timing out on every call.

    Deliberately conservative: anything not *recognisably* the user's own machine
    is treated as cloud, because the cloud tuning fails visibly rather than
    silently. "Recognisably" is a named list — see ``_LOCAL_NETS`` and
    ``_LOCAL_HOSTS`` — and a numeric range only counts when the host really is an
    IP literal. It used to be a bare ``startswith("10.")`` on the hostname, which
    also claimed a *domain* like ``10.example.com`` as LAN while the 172 branch
    beside it validated its octet.

    Mirrored by ``customLooksLocal`` (src/main.ts), which is the copy that
    actually preselects the mode; the two are pinned to one vector list by
    ``tests/test_custom_endpoint_local_parity.py``. They disagreed on
    ``http://[::1]:11434/v1`` — ``urlsplit().hostname`` strips the brackets an
    IPv6 literal carries and ``new URL().hostname`` keeps them — so the TS half
    read an IPv6 loopback as cloud.
    """
    host = _hostname(base_url)
    if not host:
        return False
    if host in _LOCAL_HOSTS or host.endswith(_LOCAL_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False        # a name, and not one of the names above
    return any(ip in net for net in _LOCAL_NETWORKS if ip.version == net.version)


def is_plaintext_remote(base_url: str) -> bool:
    """True for plain http:// to a host that is not loopback or LAN.

    The book text would cross the network in the clear. The UI warns on this;
    it is not blocked, because a user tunnelling to their own box is a real case.
    """
    return base_url.startswith("http://") and not looks_local(base_url)


# ── configuration ────────────────────────────────────────────────────────────


def endpoint_config() -> CustomEndpoint | None:
    """Read the configured endpoint from the environment, or None if unset.

    Injected by the Tauri shell from ``api_keys.json`` at sidecar spawn; saving
    a new value restarts an idle sidecar (see ``save_key`` in lib.rs), so a
    change takes effect on the next run without an app restart.
    """
    base = normalize_base_url(os.environ.get("LIBYX_CUSTOM_BASE_URL", ""))
    if not base:
        return None
    mode = (os.environ.get("LIBYX_CUSTOM_MODE", "") or MODE_LOCAL).strip().lower()
    if mode not in TUNING:
        mode = MODE_LOCAL
    timeout = _bounded_int(os.environ.get("LIBYX_CUSTOM_TIMEOUT_S"), TIMEOUT_MIN_S, TIMEOUT_MAX_S)
    return CustomEndpoint(
        base_url=base,
        api_key=(os.environ.get("LIBYX_CUSTOM_API_KEY", "") or "").strip() or _DUMMY_KEY,
        mode=mode,
        timeout_s=float(timeout) if timeout is not None else None,
        parallel=_bounded_int(os.environ.get("LIBYX_CUSTOM_PARALLEL"), PARALLEL_MIN, PARALLEL_MAX),
        max_blocks=_bounded_int(os.environ.get("LIBYX_CUSTOM_MAX_BLOCKS"), BLOCKS_MIN, BLOCKS_MAX),
        retries=_bounded_int(os.environ.get("LIBYX_CUSTOM_RETRIES"), RETRIES_MIN, RETRIES_MAX),
        min_wait_s=(float(wait) if (wait := _bounded_int(
            os.environ.get("LIBYX_CUSTOM_MIN_WAIT_S"), MIN_WAIT_MIN_S, MIN_WAIT_MAX_S,
        )) is not None else None),
        stream=(os.environ.get("LIBYX_CUSTOM_STREAM", "") or "").strip().lower() == "on",
        max_output_tokens=_bounded_int(
            os.environ.get("LIBYX_CUSTOM_MAX_TOKENS"), MAX_TOKENS_MIN, MAX_TOKENS_MAX),
        reasoning=_reasoning_level(os.environ.get("LIBYX_CUSTOM_REASONING")),
    )


def _reasoning_level(raw: str | None) -> str | None:
    """A known thinking level, or None — an unknown word must not reach the wire."""
    level = (raw or "").strip().lower()
    return level if level in REASONING_LEVELS else None


def tuning_for(model_id: str) -> EndpointTuning | None:
    """Per-call constants for a custom model, or None if this isn't one.

    Falls back to the local (safe) tuning when the id is custom but no endpoint
    is configured — that combination means the job is about to fail anyway, and
    the conservative numbers keep it from failing slowly.
    """
    if not is_custom_model(model_id):
        return None
    cfg = endpoint_config()
    return cfg.tuning if cfg is not None else TUNING[MODE_LOCAL]


def litellm_overrides(model_id: str) -> dict:
    """Kwargs that route a ``custom/`` id to the user's endpoint.

    Returns ``{}`` for every other model, so callers can update unconditionally.
    Raises nothing: an unconfigured endpoint yields ``{}`` and the call fails at
    litellm with the unroutable ``custom/`` id, which is the honest error.
    """
    if not is_custom_model(model_id):
        return {}
    cfg = endpoint_config()
    if cfg is None:
        return {}
    return {
        "model": to_litellm_model(model_id),
        "api_base": cfg.base_url,
        # Never omitted — see module docstring §2. This is what stops the user's
        # real OPENAI_API_KEY being sent to a third-party host.
        "api_key": cfg.api_key,
    }


def reasoning_body(model_id: str) -> dict:
    """The `extra_body` fields for the thinking level the user chose (D-697).

    ``{}`` when none is chosen, and for every model not on the endpoint. Chosen by
    the user, never read off the model's name (D-689). In `extra_body` because
    litellm refuses a `reasoning_effort` kwarg client-side for an unknown model on
    its openai route, and forwards `extra_body` as it is (both measured).

    Deliberately NOT part of `litellm_overrides`: the model preflight sends those
    with a tiny `max_tokens`, and a thinking model told to think there could come
    back empty and be reported dead.
    """
    if not is_custom_model(model_id):
        return {}
    cfg = endpoint_config()
    if cfg is None or cfg.reasoning is None:
        return {}
    return {"reasoning_effort": cfg.reasoning}
