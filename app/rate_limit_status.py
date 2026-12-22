"""Turn a provider's rate-limit response headers into something a user can read.

Libyx has captured these headers on every LLM call for a long time
(`translator._extract_rate_limit_headers`), but only ever consumed them to pick
a pre-call sleep. This module is the display side: it normalises the three
different shapes providers use into one dict the live run view can render, and
answers the question the throttle never surfaced — *when does the window refill*.

Scope note, deliberate: `translator._RATE_REMAINING_HEADERS` reads only the
REQUESTS axis and is left untouched by this module. Display wants both axes;
changing what the *brake* reads is a separate decision that needs its own
measurement (docs/API_KEY_SURFACES_INVESTIGATION.md §2.2), and a working brake
is not worth risking for a readout.

Who reports what (measured, docs/API_KEY_SURFACES_INVESTIGATION.md §4):
  * OpenAI      — `x-ratelimit-*-requests` / `-tokens`, reset as a Go duration
                  ("6m0s", "1.5s").
  * Anthropic   — litellm rewrites limit/remaining into the OpenAI names but
                  ALSO passes the originals through, so `anthropic-ratelimit-
                  *-reset` (RFC 3339) survives and is the only reset we get.
  * OpenRouter  — bare `x-ratelimit-remaining` / `-limit`, reset as a unix
                  timestamp in milliseconds.
  * DeepSeek, Gemini — nothing at all. `snapshot()` returns None; callers must
                  render no widget rather than an empty one.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any

# Header names carrying a REQUESTS count, in preference order. Superset of
# translator's tuple — the bare pair is OpenRouter, `-req-minute` is the
# Mistral/legacy shape, `-requests` is OpenAI and litellm-rewritten Anthropic.
_REQ_REMAINING = (
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-req-minute",
    "anthropic-ratelimit-requests-remaining",
    "x-ratelimit-remaining",
)
_REQ_LIMIT = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-req-minute",
    "anthropic-ratelimit-requests-limit",
    "x-ratelimit-limit",
)

# Header names carrying a TOKENS count. Anthropic's input-token axis is listed
# before its combined one: for a book translation the input axis is the one
# that actually binds (few, very large requests), and `anthropic-ratelimit-
# tokens-*` is documented as "the most restrictive limit currently in effect",
# which is not necessarily the one the user is about to exhaust.
_TOK_REMAINING = (
    "x-ratelimit-remaining-tokens",
    "anthropic-ratelimit-input-tokens-remaining",
    "anthropic-ratelimit-tokens-remaining",
    "x-ratelimit-remaining-tokens-minute",
)
_TOK_LIMIT = (
    "x-ratelimit-limit-tokens",
    "anthropic-ratelimit-input-tokens-limit",
    "anthropic-ratelimit-tokens-limit",
    "x-ratelimit-limit-tokens-minute",
)

# Reset headers, requests axis then tokens axis then a bare fallback.
_RESET_HEADERS = (
    "anthropic-ratelimit-requests-reset",
    "anthropic-ratelimit-input-tokens-reset",
    "anthropic-ratelimit-tokens-reset",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
    "x-ratelimit-reset",
)

# "1s", "6m0s", "2h3m4s", "1.5s", "750ms" — the Go-duration form OpenAI uses.
_GO_DURATION_RE = re.compile(
    r"^\s*(?:(?P<h>[\d.]+)h)?(?:(?P<m>[\d.]+)m(?!s))?"
    r"(?:(?P<s>[\d.]+)s)?(?:(?P<ms>[\d.]+)ms)?\s*$"
)

# Below this, a bare number is a duration in seconds; at or above it, it is a
# unix timestamp. ~2001-09-09 in epoch seconds — no rate-limit window is a
# billion seconds long, and no timestamp we will see is below it.
_EPOCH_FLOOR = 1_000_000_000


def _first_int(headers: dict[str, str], names: tuple[str, ...]) -> int | None:
    """First of `names` present in `headers` that parses as a number."""
    for name in names:
        if name not in headers:
            continue
        try:
            return int(float(headers[name]))
        except (TypeError, ValueError):
            continue
    return None


def parse_reset_seconds(raw: str, *, now: float) -> float | None:
    """Seconds from `now` until the window refills, or None if unparseable.

    Handles the three shapes in the wild — RFC 3339 instant (Anthropic), Go
    duration (OpenAI), and unix timestamp in seconds or milliseconds
    (OpenRouter). A bare small number is read as a duration already in seconds.

    Never returns a negative: a window whose reset has passed reads as 0.0, not
    as a countdown running backwards on screen.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None

    # RFC 3339 — the only form containing a date separator.
    if "-" in text and "T" in text:
        try:
            parsed = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_dt.timezone.utc)
        return max(0.0, parsed.timestamp() - now)

    # Go duration — must contain a unit letter to qualify.
    if any(ch.isalpha() for ch in text):
        m = _GO_DURATION_RE.match(text)
        if not m or not any(m.groupdict().values()):
            return None
        total = 0.0
        for key, mult in (("h", 3600.0), ("m", 60.0), ("s", 1.0), ("ms", 0.001)):
            val = m.group(key)
            if val:
                try:
                    total += float(val) * mult
                except ValueError:
                    return None
        return max(0.0, total)

    # Bare number: timestamp (s or ms) above the floor, else a duration.
    try:
        val = float(text)
    except ValueError:
        return None
    if val >= _EPOCH_FLOOR * 1000:       # milliseconds since epoch
        return max(0.0, val / 1000.0 - now)
    if val >= _EPOCH_FLOOR:              # seconds since epoch
        return max(0.0, val - now)
    return max(0.0, val)                 # already a duration


def _axis(headers: dict[str, str],
          remaining_names: tuple[str, ...],
          limit_names: tuple[str, ...]) -> dict[str, int] | None:
    """{"remaining": N, "limit": M} for one axis, or None when unreported.

    A limit of 0 is dropped rather than shown: it makes the percentage
    undefined, and every real provider that reports a limit reports a positive
    one — a 0 here means we matched a header that does not mean what we think.
    """
    remaining = _first_int(headers, remaining_names)
    if remaining is None:
        return None
    limit = _first_int(headers, limit_names)
    if limit is None or limit <= 0:
        return None
    return {"remaining": remaining, "limit": limit}


def snapshot(headers: dict[str, str], *, provider: str,
             now: float) -> dict[str, Any] | None:
    """Display-ready rate-limit state, or None when there is nothing to show.

    Returning None (rather than a dict of nulls) is the contract that keeps the
    UI honest on DeepSeek and Gemini, which send no rate-limit headers at all:
    the caller renders nothing instead of a meter reading zero, which would be
    indistinguishable from a quota that is actually exhausted.

    `tightest` names the axis with the least headroom, so the UI can lead with
    the number that will actually stop the run rather than the first one.
    """
    if not headers:
        return None

    requests = _axis(headers, _REQ_REMAINING, _REQ_LIMIT)
    tokens = _axis(headers, _TOK_REMAINING, _TOK_LIMIT)
    if requests is None and tokens is None:
        return None

    reset_in: float | None = None
    for name in _RESET_HEADERS:
        if name in headers:
            reset_in = parse_reset_seconds(headers[name], now=now)
            if reset_in is not None:
                break

    def _frac(axis: dict[str, int] | None) -> float:
        return axis["remaining"] / axis["limit"] if axis else 2.0

    tightest = None
    if requests is not None or tokens is not None:
        tightest = "requests" if _frac(requests) <= _frac(tokens) else "tokens"

    out: dict[str, Any] = {"provider": provider, "tightest": tightest}
    if requests is not None:
        out["requests"] = requests
    if tokens is not None:
        out["tokens"] = tokens
    if reset_in is not None:
        out["reset_in_seconds"] = round(reset_in, 1)
    return out
