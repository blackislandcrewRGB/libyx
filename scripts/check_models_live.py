#!/usr/bin/env python3
"""Check that every model in app.models.MODELS is still live at its provider.

Read-only sanity check against each provider's list-models endpoint. These
endpoints are free and consume no tokens, so this is cheap to run often.

Catches the D-119 failure mode: Google sunset ``gemini-3-pro-preview`` while
it was still configured in models.py, and the dead id only surfaced mid-batch
(60/60 chapters NOT_FOUND). Running this before a release flags a retired model
id before a user ever submits a job against it.

The provider endpoint logic lives in ``app.model_preflight.fetch_catalog`` —
the same code path the in-app pre-submit guard (D-120) uses, so this script and
the runtime check can never drift. This script adds human-friendly reporting and
the api_keys.json key resolution on top.

Usage:
    python scripts/check_models_live.py

Exit code 0 = every configured model is live (providers without a key are
skipped, not failed). Non-zero = at least one configured model is missing at
its provider, or a provider list-call failed.

Keys are read from environment variables first, then the app's
``api_keys.json`` (``<user_data_dir>/Libyx/api_keys.json`` — the same file the
Tauri shell writes). OpenRouter is intentionally not checked: it is a
pass-through aggregator, not the source of truth for any model's lifecycle.
"""

from __future__ import annotations

import json
import os
import sys

# Make `app` importable when run as `python scripts/check_models_live.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.model_preflight import Catalog, fetch_catalog  # noqa: E402
from app.models import MODELS  # noqa: E402
from app.paths import work_dir  # noqa: E402

# OpenRouter excluded by design (aggregator, not a lifecycle authority).
PROVIDERS = ("anthropic", "openai", "google", "mistral")

# Env-var names accepted per provider, in priority order.
_ENV_KEYS = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "mistral": ("MISTRAL_API_KEY",),
}

# How each provider's key is named in api_keys.json. The Tauri shell stores the
# Google key under "gemini", not "google" (models.py uses provider="google"), so
# the two namespaces must be bridged explicitly.
_KEY_ALIASES = {
    "anthropic": ("anthropic",),
    "openai": ("openai",),
    "google": ("gemini", "google"),
    "mistral": ("mistral",),
}


def _load_keys() -> dict[str, str]:
    """Resolve provider -> key from api_keys.json, with env vars overriding."""
    raw: dict[str, str] = {}
    try:
        path = work_dir() / "api_keys.json"
        with open(path, encoding="utf-8") as fh:
            stored = json.load(fh)
        if isinstance(stored, dict):
            for name, val in stored.items():
                if isinstance(val, str) and val:
                    raw[name.lower()] = val
    except (OSError, ValueError):
        pass
    keys: dict[str, str] = {}
    for prov, aliases in _KEY_ALIASES.items():
        for alias in aliases:
            if raw.get(alias):
                keys[prov] = raw[alias]
                break
    for prov, names in _ENV_KEYS.items():
        for env_name in names:
            if os.environ.get(env_name):
                keys[prov] = os.environ[env_name]
                break
    return keys


def _bare_id(model_id: str) -> str:
    """Strip the LiteLLM ``provider/`` prefix → the form list endpoints return."""
    for prefix in ("gemini/", "mistral/", "openai/", "anthropic/"):
        if model_id.startswith(prefix):
            return model_id[len(prefix):]
    return model_id


def _match(bare: str, live: frozenset[str]) -> str | None:
    """Return how `bare` matches a live id, or None.

    Exact first (covers stable aliases like ``mistral-large-latest`` that the
    provider lists verbatim). Falls back to prefix so a configured family alias
    (``claude-sonnet-4-6``) still matches a dated snapshot
    (``claude-sonnet-4-6-20250xxx``) if that is all the provider exposes.
    """
    if bare in live:
        return "exact"
    hits = sorted(live_id for live_id in live if live_id.startswith(bare))
    if hits:
        return f"snapshot:{hits[0]}"
    return None


def main() -> int:
    keys = _load_keys()

    by_provider: dict[str, list] = {}
    for model in MODELS:
        if model.provider == "openrouter":
            continue
        by_provider.setdefault(model.provider, []).append(model)

    any_failure = False
    missing = 0
    print("Libyx model liveness check -- read-only list-models, no token cost\n")

    for provider in PROVIDERS:
        models = by_provider.get(provider, [])
        if not models:
            continue
        key = keys.get(provider)
        if not key:
            print(f"[{provider}]  SKIPPED -- no API key found")
            for m in models:
                print(f"     ?   {m.id}")
            print()
            continue

        catalog: Catalog | None = fetch_catalog(provider, key)
        if catalog is None:
            print(f"[{provider}]  ERROR -- could not reach list-models endpoint\n")
            any_failure = True
            continue

        print(f"[{provider}]  {len(catalog.ids)} live models")
        for m in models:
            bare = _bare_id(m.id)
            how = _match(bare, catalog.ids)
            if how is None:
                print(f"     XX  {m.id}   <-- NOT in provider list (may be retired)")
                missing += 1
                any_failure = True
                continue
            # For Google, also flag a listed-but-not-batch-capable model — that
            # would fail a batch job even though it shows up in the catalog.
            if provider == "google" and bare not in catalog.batch_capable:
                print(f"     XX  {m.id}   <-- listed but NOT batch-capable")
                missing += 1
                any_failure = True
            elif how == "exact":
                print(f"     OK  {m.id}")
            else:
                print(f"     OK  {m.id}   ({how})")
        print()

    if missing:
        print(
            f"RESULT: {missing} configured model(s) missing at provider. "
            "Repoint in app/models.py + index.html + app/pricing.py + "
            "app/batch_providers.py (see D-119)."
        )
    elif any_failure:
        print("RESULT: some providers could not be checked (see errors/skips above).")
    else:
        print("RESULT: all checked models are live.")
    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
