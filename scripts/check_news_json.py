#!/usr/bin/env python3
"""Validate ``website/news.json`` before it can be deployed.

The news feed is published straight to production by ``deploy-website.yml`` the
moment a commit touching ``website/`` lands on main — there is no app release in
between and no review step. This script IS that review step. It runs in CI
*before* ``wrangler pages deploy``, so a malformed feed never goes live.

Same reasoning as ``check_release_website.py``: the gate has to sit in front of
the thing it protects, not inside it.

What it refuses, and why each one matters:

* unknown top-level or item fields — almost always a typo in a field name,
  which the app would silently ignore, leaving the item behaving as if the
  field were absent
* duplicate or missing ``id`` — ``id`` is what "already read" is measured
  against, so a reused one makes an old item resurface as unread
* unparseable dates, or ``expires_at`` at/before ``published_at`` — an item
  that is expired the moment it is published is invisible, and nothing would
  say so
* a missing ``en`` title or body — English is the fallback every other language
  falls back TO
* HTML in any text — the app renders news with ``textContent``, so a tag would
  show up as literal ``<b>`` characters
* a ``link`` that is not ``https://`` — the app drops these too (``news.rs``),
  but a dropped link in production is a silently dead button
* an unknown ``severity`` or provider name — a typo'd provider name matches no
  stored key, so the item is invisible to everyone

Usage:
    python3 scripts/check_news_json.py [path]     # default: website/news.json
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path("website/news.json")

SUPPORTED_SCHEMA = 1
TOP_LEVEL_FIELDS = {"schema", "items"}
ITEM_FIELDS = {
    "id",
    "published_at",
    "expires_at",
    "severity",
    "providers",
    "min_app_version",
    "max_app_version",
    "title",
    "body",
    "link",
}
REQUIRED_ITEM_FIELDS = {"id", "published_at", "title", "body"}
SEVERITIES = {"issue", "notice", "release"}
# Mirrors keychain.rs PROVIDERS (the account column, not the Python provider
# names — "gemini", not "google"). A name outside this set can never match a
# stored key, so the item would be invisible to everyone.
PROVIDERS = {
    "anthropic",
    "openai",
    "gemini",
    "mistral",
    "deepseek",
    "openrouter",
    "custom",
}
ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{2,79}")
VERSION_RE = re.compile(r"\d+(\.\d+)*")
LANG_RE = re.compile(r"[a-z]{2}(-[A-Za-z]{2,4})?")
# Anything that looks like a tag. news.rs hands these to textContent, so they
# would render as literal characters rather than as markup.
TAG_RE = re.compile(r"<[a-zA-Z/!]")
MAX_BYTES = 256 * 1024  # must stay <= news.rs MAX_BYTES


def parse_iso(value: object) -> datetime | None:
    """Accept exactly what ``news.rs::iso_to_epoch`` accepts, nothing looser."""
    if not isinstance(value, str):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def check_text_map(errors: list[str], where: str, value: object) -> None:
    if not isinstance(value, dict):
        errors.append(f"{where}: must be an object of language code -> text")
        return
    en = value.get("en")
    if not isinstance(en, str) or not en.strip():
        errors.append(f'{where}: needs a non-empty "en" entry (it is the fallback)')
    for lang, text in value.items():
        if not isinstance(lang, str) or not LANG_RE.fullmatch(lang):
            errors.append(f"{where}: {lang!r} is not a language code")
        if not isinstance(text, str):
            errors.append(f"{where}.{lang}: must be a string")
            continue
        if TAG_RE.search(text):
            errors.append(
                f"{where}.{lang}: contains what looks like an HTML tag - news is "
                "rendered as plain text, so it would show up literally"
            )


def validate(path: Path) -> tuple[list[str], int]:
    """Return (problems, item count). The count is taken from the single read
    done here — re-opening the file to count would break on a stream like
    ``/dev/stdin`` and, worse, could count a different file than the one that
    was checked."""
    errors: list[str] = []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [f"{path}: cannot read ({exc})"], 0

    if len(raw) > MAX_BYTES:
        errors.append(
            f"{path}: {len(raw)} bytes exceeds the {MAX_BYTES}-byte cap the app enforces"
        )

    try:
        feed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [f"{path}: invalid JSON - {exc}"], 0

    if not isinstance(feed, dict):
        return [f"{path}: top level must be an object"], 0

    unknown = set(feed) - TOP_LEVEL_FIELDS
    if unknown:
        errors.append(f"unknown top-level field(s): {', '.join(sorted(unknown))}")

    schema = feed.get("schema")
    if schema != SUPPORTED_SCHEMA:
        errors.append(
            f"schema must be {SUPPORTED_SCHEMA} (got {schema!r}) - the app ignores anything else"
        )

    items = feed.get("items")
    if not isinstance(items, list):
        errors.append('"items" must be a list')
        return errors, 0

    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        where = f"items[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{where}: must be an object")
            continue

        unknown = set(item) - ITEM_FIELDS
        if unknown:
            errors.append(f"{where}: unknown field(s): {', '.join(sorted(unknown))}")
        missing = REQUIRED_ITEM_FIELDS - set(item)
        if missing:
            errors.append(
                f"{where}: missing required field(s): {', '.join(sorted(missing))}"
            )

        item_id = item.get("id")
        if isinstance(item_id, str):
            where = f"items[{idx}] ({item_id})"
            if not ID_RE.fullmatch(item_id):
                errors.append(
                    f"{where}: id must be 3-80 chars of [a-z0-9._-] and start alphanumeric"
                )
            if item_id in seen_ids:
                errors.append(
                    f'{where}: duplicate id - ids are how "already read" is tracked'
                )
            seen_ids.add(item_id)
        elif "id" in item:
            errors.append(f"{where}: id must be a string")

        published = parse_iso(item.get("published_at"))
        if published is None:
            errors.append(
                f"{where}: published_at must be YYYY-MM-DDTHH:MM:SSZ or YYYY-MM-DD"
            )

        if item.get("expires_at") is not None:
            expires = parse_iso(item["expires_at"])
            if expires is None:
                errors.append(
                    f"{where}: expires_at must be YYYY-MM-DDTHH:MM:SSZ or YYYY-MM-DD"
                )
            elif published is not None and expires <= published:
                errors.append(
                    f"{where}: expires_at is not after published_at - the item would never be visible"
                )

        severity = item.get("severity", "notice")
        if severity not in SEVERITIES:
            errors.append(
                f"{where}: severity must be one of {sorted(SEVERITIES)} (got {severity!r})"
            )

        providers = item.get("providers", [])
        if not isinstance(providers, list):
            errors.append(f"{where}: providers must be a list")
        else:
            for p in providers:
                if p not in PROVIDERS:
                    errors.append(
                        f"{where}: unknown provider {p!r} - must be one of {sorted(PROVIDERS)}; "
                        "an unknown name hides the item from everyone"
                    )

        for field in ("min_app_version", "max_app_version"):
            value = item.get(field)
            if value is not None and not (
                isinstance(value, str) and VERSION_RE.fullmatch(value)
            ):
                errors.append(
                    f'{where}: {field} must be a dotted version like "0.3.8" (got {value!r})'
                )

        check_text_map(errors, f"{where}.title", item.get("title"))
        check_text_map(errors, f"{where}.body", item.get("body"))

        link = item.get("link")
        if link is not None:
            if not isinstance(link, str) or not link.startswith("https://"):
                errors.append(
                    f"{where}: link must be an https:// URL or null - the app drops anything else"
                )

    return errors, len(items)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    errors, count = validate(path)
    if errors:
        print(f"{path}: {len(errors)} problem(s)\n", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"{path}: OK ({count} item(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
