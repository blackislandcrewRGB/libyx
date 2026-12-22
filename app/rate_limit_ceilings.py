"""What each model's rate-limit ceiling is, remembered between sessions.

WHY THIS FILE EXISTS. Providers publish a per-minute ceiling in every response
header, and `translator._extract_rate_limit_headers` already captures it — into
a dict in memory that is wiped when the app quits. So Libyx knew the ceiling
during a run and had forgotten it by the next start, which is exactly the window
that matters when deciding what to OFFER the user before a run begins.

WHY NOT ASK THE PROVIDER. There is no endpoint. None of the six exposes a "what
are my limits" call on an inference key (ACCOUNT_STATUS_INVESTIGATION.md §2.3);
Anthropic ships one but it needs an Admin key private accounts do not get, and
returns configured rather than remaining limits. Polling would also be strictly
worse than the header: an extra call, an extra failure mode, and staler than the
next response.

WHY NOT ASK THE USER. A tier is not a number, it is ten numbers. One real Tier 2
key reports 450 000 tokens/minute on gpt-4.1 and 2 000 000 on gpt-5.4-mini — so
"Tier 2" does not name a ceiling, and turning it into one would mean shipping a
model-by-tier table that the provider changes without warning. Tiers also rise
on their own with cumulative spend, so a typed answer is true until the next
invoice and silently false after.

THE CEILING IS PER MODEL, NOT PER ACCOUNT. That is the whole reason the key here
is the model id. One OpenAI key logged 30 000, 200 000, 500 000 and 1 000 000
tokens/minute on the same day — a factor of 33 — because the ceiling belongs to
the model. See docs/RATE_LIMIT_CEILING_INVESTIGATION.md §3b.

FRESHNESS. Only the LIMIT is stored, never the remaining headroom. The limit
changes when the tier does — rarely, and in the user's favour — while remaining
headroom rots in seconds and is already handled live by
`translator._compute_adaptive_delay`. A stored limit that has gone stale is
therefore wrong only in the direction of a tier the user has outgrown, and the
next real response corrects it.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from app.paths import work_dir
from app.storage import write_text_atomic

logger = logging.getLogger(__name__)

_FILENAME = "rate_limit_ceilings.json"

# The header names carrying a per-minute CEILING, in the same preference order
# and the same post-litellm spellings as `translator._RATE_LIMIT_TOKEN_HEADERS`
# and `_RATE_LIMIT_HEADERS`. Kept as its own copy rather than imported to avoid
# importing translator (and with it litellm) into a module the UI path reads.
# test_ceiling_header_names_match_the_translator pins the two together.
_TOKEN_LIMIT_HEADERS = (
    "x-ratelimit-limit-tokens",
    "anthropic-ratelimit-input-tokens-limit",
    "anthropic-ratelimit-output-tokens-limit",
    "anthropic-ratelimit-tokens-limit",
    "x-ratelimit-limit-tokens-minute",
)
_REQUEST_LIMIT_HEADERS = (
    "x-ratelimit-limit-req-minute",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit",
)


def _path():
    return work_dir() / _FILENAME


def _first_int(headers: dict, names: tuple[str, ...]) -> int | None:
    for name in names:
        if name not in headers:
            continue
        try:
            return int(float(headers[name]))
        except (TypeError, ValueError):
            continue
    return None


def _min_int(headers: dict, names: tuple[str, ...]) -> int | None:
    """The smallest positive value among `names` present in `headers`."""
    values = [v for v in (_first_int(headers, (n,)) for n in names)
              if v is not None and v > 0]
    return min(values) if values else None


def _load() -> dict[str, Any]:
    """Best-effort read. A missing or corrupt file is an empty memory, never an
    error: this is an optimisation over asking the provider again, and a run
    must never fail because a cache could not be parsed."""
    try:
        return json.loads(_path().read_text("utf-8"))
    except FileNotFoundError:
        return {}
    except Exception:
        logger.debug("rate_limit_ceilings: unreadable store, starting empty",
                     exc_info=True)
        return {}


def remember(model: str, headers: dict[str, str]) -> None:
    """Record whatever ceiling `headers` names for `model`. Best-effort.

    Called from both places a response is seen: the pre-run liveness probe
    (`model_preflight.probe_model`, which is what gives a brand-new user a
    ceiling before their first job) and the live translate path
    (`translator._acompletion_with_backoff`, which keeps it current).

    Silently does nothing when the headers carry no ceiling — DeepSeek and
    Google publish none at all, and a model with no entry simply falls back to
    today's behaviour.
    """
    if not model or not headers:
        return
    # The SMALLEST token ceiling present, not the first named. Anthropic
    # publishes four at once (input, output, combined, plus litellm's rewrite of
    # the combined) and they differ by up to 5x — storing whichever happened to
    # be listed first would record a ceiling the account does not actually have.
    # Same reasoning as `_compute_adaptive_delay`'s token loop, and the same
    # measurement behind it.
    tokens = _min_int(headers, _TOKEN_LIMIT_HEADERS)
    requests = _first_int(headers, _REQUEST_LIMIT_HEADERS)
    if tokens is None and requests is None:
        return
    try:
        store = _load()
        entry: dict[str, Any] = {"observed_at": int(time.time())}
        if tokens is not None:
            entry["tokens_per_minute"] = tokens
        if requests is not None:
            entry["requests_per_minute"] = requests
        # Same numbers as last time — skip the write rather than rewriting the
        # file on every call of every run. Only the timestamp would change, and
        # nothing reads it for freshness.
        prev = store.get(model, {})
        if (prev.get("tokens_per_minute") == tokens
                and prev.get("requests_per_minute") == requests):
            return
        store[model] = entry
        write_text_atomic(_path(), json.dumps(store, indent=2, sort_keys=True))
        logger.info("rate_limit_ceilings: %s -> %s", model, entry)
    except Exception:
        logger.debug("rate_limit_ceilings: could not record %s", model,
                     exc_info=True)


def tokens_per_minute(model: str) -> int | None:
    """The remembered per-minute token ceiling for `model`, or None if unseen."""
    if not model:
        return None
    value = _load().get(model, {}).get("tokens_per_minute")
    return value if isinstance(value, int) and value > 0 else None


def all_ceilings() -> dict[str, Any]:
    """The whole store, for diagnostics and the UI readout."""
    return _load()
