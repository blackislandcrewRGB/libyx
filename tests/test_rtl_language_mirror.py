"""The RTL language list exists in three files. They must agree.

A language list in this repo has drifted silently before: the target-language
list is hand-mirrored in five places and three of them failed without a sound
until `test_target_language_registry.py` was written (D-240). This one is
smaller and the same shape:

  * `app/translator.py:_RTL_LANGUAGES`  — English names, drives `dir="rtl"`
    on a translated document's root `<html>`
  * `app/epub.py:_RTL_BCP47_CODES`      — tags, drives the spine direction and
    the RTL-source flip
  * `src/main.ts:RTL_LANGUAGE_NAMES` / `RTL_LANGUAGE_TAGS` — both shapes,
    because the frontend meets a language as a picker name on one side of a
    comparison and as an EPUB's `dc:language` tag on the other

Drift here is invisible in use: a language missing from the frontend set does
not throw, it just lays that language's prose out left-to-right in the one
view built for reading it.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.epub import _RTL_BCP47_CODES
from app.translator import _RTL_LANGUAGES

ROOT = Path(__file__).resolve().parent.parent
MAIN_TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")

# Hebrew's legacy tag. Real EPUBs still declare it, so the frontend accepts it
# — but the Python side maps it to "he" long before direction is decided, so it
# is not expected in `_RTL_BCP47_CODES`.
_LEGACY_TAGS = {"iw"}


def _ts_set(name: str) -> set[str]:
    m = re.search(
        rf"const {name}: ReadonlySet<string> = new Set\(\s*\[(.*?)\]\)",
        MAIN_TS, re.S,
    )
    assert m, f"{name} not found in src/main.ts — was it renamed?"
    return set(re.findall(r'"([^"]+)"', m.group(1)))


def test_frontend_names_mirror_the_python_list() -> None:
    assert _ts_set("RTL_LANGUAGE_NAMES") == set(_RTL_LANGUAGES)


def test_frontend_tags_mirror_the_python_list() -> None:
    assert _ts_set("RTL_LANGUAGE_TAGS") - _LEGACY_TAGS == set(_RTL_BCP47_CODES)


def test_the_two_python_lists_describe_the_same_languages() -> None:
    """Names and tags are different files and different shapes; a language
    added to one and not the other gets a direction on the document but not in
    the spine, or the reverse."""
    from app.epub import _ENGLISH_TO_BCP47
    assert {_ENGLISH_TO_BCP47[n] for n in _RTL_LANGUAGES} == set(_RTL_BCP47_CODES)
