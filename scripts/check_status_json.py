#!/usr/bin/env python3
"""Canary for the LIVE ``https://libyx.app/status.json``.

``check_news_json.py`` works because CI sits between a human author and
production. ``status.json`` has no human author — a Cloudflare Worker writes it
every five minutes — so the gate that refuses a malformed file lives *inside*
the Worker (``validate()`` in ``workers/status/src/index.js``, run before the KV
write, so a bad build simply does not publish and the previous file ages
visibly instead).

That leaves one hole: a Worker whose matchers have quietly stopped matching
still publishes a perfectly valid file, in which every provider reads
``unknown``. Valid and useless. This script is the outside check for that, and
it is deliberately NOT wired into ``deploy-website.yml``: the website deploy
does not publish this file and must not be able to fail on it. Run it by hand,
or from a scheduled job, or when a vendor is suspected of having restyled.

    python3 scripts/check_status_json.py            # fetch the live file
    python3 scripts/check_status_json.py FILE       # check a local copy

Exit 1 on a structural failure. Exit 0 with a warning when the file is valid
but every provider is unknown — that is a signal, not a build break, because
"every vendor is down" is a real if unlikely state and a red CI on it would be
crying wolf at exactly the wrong moment.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone

URL = "https://libyx.app/status.json"
USER_AGENT = "Libyx-status-check (+https://libyx.app)"
SCHEMA = 1
STATES = {"operational", "degraded", "outage", "unknown"}
#: The provider keys the Worker emits. These are the app's KEY STORE account
#: names (`PROVIDERS` in src-tauri/src/keychain.rs), which is why Google is
#: `gemini` — the Python pipeline calls the same provider `google`, and
#: keychain.rs's own comment says not to collapse the split. Getting this wrong
#: is not theoretical: this file said `google` and failed the deploy against a
#: perfectly good status.json.
#: `tests/test_provider_status_matchers.py` pins it against the Worker.
EXPECTED = {"anthropic", "openai", "mistral", "openrouter", "deepseek", "gemini"}
#: Google is unreadable by construction (docs/PROVIDER_STATUS_INVESTIGATION.md
#: §0c) — it is not evidence of a broken matcher and is excluded from the
#: all-unknown warning below.
UNREADABLE_BY_DESIGN = {"gemini"}
#: Older than this and the Worker's cron has stopped firing.
MAX_AGE_SECONDS = 30 * 60


#: Exit codes. The caller retries one of these and not the other, because
#: "the file is not there yet" heals on its own and "the file is wrong" does
#: not — and a loop that waits eight minutes for a structural error, telling the
#: reader the cron is slow, hides the actual cause. It did exactly that once.
EXIT_WRONG = 1     # structural: the file is there and it is not what we ship
EXIT_NOT_READY = 2  # absent, empty, or older than the cron interval


def fail(msg: str, code: int = EXIT_WRONG) -> int:
    print(f"FAIL: {msg}", file=sys.stderr)
    return code


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        raw = open(argv[1], encoding="utf-8").read()
        live = False
    else:
        # An explicit User-Agent, and not a cosmetic one: Cloudflare's bot rules
        # on this zone answer **403** to `Python-urllib/3.12`, which is what
        # urllib sends by default. That is how this script first failed in CI —
        # eight retries against a file that had been live and correct the whole
        # time, reported as "never became valid". Reproduced 2026-09-04:
        # `Python-urllib/3.12` → 403, `curl/8.7.1` → 200, `Libyx/0.3.9` → 200.
        # The app itself is unaffected; `net_cache.rs` sends `Libyx/{version}`.
        req = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310
            raw = r.read().decode("utf-8")
        live = True

    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        return fail(f"not JSON: {exc}")

    if doc.get("schema") != SCHEMA:
        return fail(f"schema is {doc.get('schema')!r}, expected {SCHEMA}")

    providers = doc.get("providers")
    if not isinstance(providers, dict):
        return fail("providers is not an object")
    if not providers:
        # The Worker's honest answer before it has read anything. Retryable.
        return fail("no providers yet — nothing has been written", EXIT_NOT_READY)
    missing = EXPECTED - providers.keys()
    extra = providers.keys() - EXPECTED
    if missing:
        return fail(f"missing providers: {sorted(missing)}")
    if extra:
        # Not fatal on its own, but it means the app and the Worker disagree
        # about who exists, and the app filters by the user's key names.
        print(f"warning: unexpected providers: {sorted(extra)}", file=sys.stderr)

    for name, p in sorted(providers.items()):
        if not isinstance(p, dict):
            return fail(f"{name}: not an object")
        if p.get("realtime") not in STATES:
            return fail(f"{name}.realtime is {p.get('realtime')!r}")
        if p.get("batch") is not None and p.get("batch") not in STATES:
            return fail(f"{name}.batch is {p.get('batch')!r}")
        if not isinstance(p.get("checked_at"), str):
            return fail(f"{name}.checked_at missing")
        src = p.get("source", "")
        if not isinstance(src, str) or not src.startswith("https://"):
            return fail(f"{name}.source is not an https URL: {src!r}")

    if live:
        stamp = doc.get("generated_at", "")
        try:
            gen = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            return fail(f"generated_at unparseable: {stamp!r}")
        age = (datetime.now(timezone.utc) - gen).total_seconds()
        if age > MAX_AGE_SECONDS:
            return fail(
                f"file is {age / 60:.0f} minutes old — is the cron firing?",
                EXIT_NOT_READY)
        print(f"generated {age / 60:.0f} min ago")

    readable = {n: p for n, p in providers.items() if n not in UNREADABLE_BY_DESIGN}
    unknown = [
        n for n, p in readable.items()
        if p.get("realtime") == "unknown"
        and p.get("batch") in (None, "unknown")
    ]
    for name, p in sorted(providers.items()):
        print(f"  {name:11} realtime={p.get('realtime'):12} batch={p.get('batch')}")
    if len(unknown) == len(readable):
        print(
            "\nwarning: every readable provider is unknown. Either every vendor "
            "is unreachable at once, or the matchers have stopped matching — "
            "check them against the pages before believing the first one.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
