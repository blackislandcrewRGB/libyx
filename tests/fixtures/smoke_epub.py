"""Shared fixture helpers for all LLM-gated tests.

Provides the canonical 7-block English fixture EPUB and helpers used by
test_smoke_all_languages, test_quality_structural, and test_quality_roundtrip.

Design note: this module lives in tests/fixtures/ alongside build_epub.py so
that tests can load it with the same sys.path.insert idiom they already use.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from lxml import etree

# build_epub.py lives in the same fixtures/ directory.
_here = Path(__file__).parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from build_epub import build_epub_with_landmarks  # noqa: E402

# ── Fixture EPUB ──────────────────────────────────────────────────────────
# Minimal chapter: 7 translatable blocks (h1, h2, 2×p, 2×li, blockquote),
# ~400 chars of prose — enough to exercise block selection + ID validation
# without spending more than a fraction of a cent per language.
CHAPTER_XHTML: bytes = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>Chapter One</title></head>
<body>
  <h1>The Garden at the End of the Lane</h1>
  <h2>A Quiet Morning in Early Spring</h2>
  <p>The old iron gate opened slowly, creaking against the damp morning air.</p>
  <p>Birds sang in the tall green trees, and the light fell softly on the grass.</p>
  <ul>
    <li>First, she watered the roses growing along the eastern wall.</li>
    <li>Then she swept the narrow stone path leading down to the pond.</li>
  </ul>
  <blockquote>Every garden, she believed, keeps one small secret of its own.</blockquote>
</body>
</html>
"""

# Plain text derived from the fixture — used as reference for BLEU-1 and char counts.
try:
    _fixture_root = etree.fromstring(CHAPTER_XHTML, etree.XMLParser(recover=True))
    CHAPTER_TEXT: str = " ".join(_fixture_root.itertext()).strip()
except Exception:
    CHAPTER_TEXT = (
        "The Garden at the End of the Lane "
        "A Quiet Morning in Early Spring "
        "The old iron gate opened slowly, creaking against the damp morning air. "
        "Birds sang in the tall green trees, and the light fell softly on the grass. "
        "First, she watered the roses growing along the eastern wall. "
        "Then she swept the narrow stone path leading down to the pond. "
        "Every garden, she believed, keeps one small secret of its own."
    )

# ── Transient-error retry ─────────────────────────────────────────────────
TRANSIENT_MARKERS: tuple[str, ...] = (
    "rate limit", "ratelimit", "429", "500", "502", "503", "504",
    "overloaded", "timeout", "timed out", "temporarily", "connection",
    "service unavailable",
)


def is_transient(exc: BaseException) -> bool:
    """True if the exception looks like a retryable provider hiccup."""
    msg = str(exc).lower()
    return any(m in msg for m in TRANSIENT_MARKERS)


# ── Helpers ───────────────────────────────────────────────────────────────

def slug(language: str) -> str:
    """Filesystem-safe epub_id fragment for a language name."""
    return language.lower().replace(" ", "-").replace("(", "").replace(")", "")


def build_fixture_epub() -> bytes:
    """One-chapter EPUB whose single spine document is the 7-block rich chapter."""
    return build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter One")],
        extra_files={"html/ch1.xhtml": CHAPTER_XHTML},
    )


# ── API key injection ─────────────────────────────────────────────────────
# In production Tauri injects keys via Command::env().  Tests bypass Tauri,
# so we read the same api_keys.json and inject via pytest's monkeypatch.
_ENV_MAP: dict[str, str] = {
    "mistral":    "MISTRAL_API_KEY",
    "anthropic":  "ANTHROPIC_API_KEY",
    "openai":     "OPENAI_API_KEY",
    "google":     "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def inject_api_keys(monkeypatch) -> None:
    """Load api_keys.json and set provider env vars via monkeypatch.

    No-op if api_keys.json is absent (CI compatibility).  Only sets a var
    when it is not already present in the environment, so an explicit env
    export always wins.
    """
    import platformdirs
    path = Path(platformdirs.user_data_dir("Libyx")) / "api_keys.json"
    if not path.exists():
        return
    try:
        keys: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    for provider, env_var in _ENV_MAP.items():
        key = keys.get(provider)
        if key and not os.environ.get(env_var):
            monkeypatch.setenv(env_var, key)
