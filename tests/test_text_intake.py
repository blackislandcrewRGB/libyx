"""Markdown and text files into the pile, and the keep-as-is flag (D-683).

What these pin:

  1. A `.md` becomes the same kind of clipping a paste does — through the same
     composer, so headings, lists, tables and code survive into the article.
  2. A text file names itself: its own heading if it has one, else the file.
  3. Nothing is guessed at silently — a file that is not UTF-8 text is refused
     with a sentence, and raw HTML inside Markdown is shown, not run.
  4. A paste or a file with no stated language is DETECTED, not recorded as
     English, and the detection stays quiet below the point where it is noise.
  5. `keep_original` is a decision stored on the record, several ids at once,
     and old records read back as "translate".

Every text here is written for the test (D-610).
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_epub_merge import article_epub  # noqa: E402

SWEDISH = (
    "Det här är en längre text på svenska som handlar om hur man samlar ihop "
    "artiklar från olika håll och binder ihop dem till en bok. Ingenting i den "
    "behöver översättas, eftersom den redan är skriven på rätt språk och ska "
    "läsas precis som den står. Därför ska appen känna igen språket själv."
)
ENGLISH = (
    "This is a longer text in English about gathering articles from different "
    "places and binding them together into a single book. None of it has to be "
    "translated, because it is already written in the language it will be read "
    "in, and so the application should recognise the language on its own."
)

MARKDOWN = f"""---
tags: [research]
---

# A Report on Collecting

{ENGLISH}

## Findings

- **First** point, with *emphasis*
- Second point

| Measure | Value |
|---------|-------|
| Articles | 12 |

```python
print("kept as code")
```

<script>alert("not article text")</script>
"""


@pytest.fixture()
def pile(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    for module in ("app.paths", "app.clippings"):
        sys.modules.pop(module, None)
    import app.clippings as clippings
    return clippings


def _article_xhtml(clipping) -> str:
    with zipfile.ZipFile(clipping.paths.source) as z:
        name = next(n for n in z.namelist() if n.endswith("article.xhtml"))
        return z.read(name).decode("utf-8")


# ── 1-3: the renderer and the file door ──────────────────────────────────────

def test_markdown_keeps_its_structure():
    from app.text_intake import markdown_to_html
    html = markdown_to_html(MARKDOWN)
    for tag in ("<h1>", "<h2>", "<ul>", "<strong>", "<table>", "<pre><code"):
        assert tag in html, f"{tag} was lost"
    assert "tags: [research]" not in html, "front matter rendered as prose"
    assert "<script>" not in html and "&lt;script&gt;" in html, \
        "raw HTML in a .md must be shown as text, never rendered"


def test_plain_text_is_paragraphs_and_wraps_are_not_breaks():
    from app.text_intake import plain_text_to_html
    html = plain_text_to_html("One line\nwrapped.\n\nSecond <para>.")
    assert html == "<p>One line wrapped.</p><p>Second &lt;para&gt;.</p>"


def test_a_markdown_file_becomes_a_clipping_through_the_paste_door(pile, tmp_path):
    src = tmp_path / "report.md"
    src.write_text(MARKDOWN, encoding="utf-8")
    clip = pile.add_text_clipping(src, fetch_pictures=False)
    assert clip.origin == "text"
    assert clip.title == "A Report on Collecting", "the file's own heading names it"
    body = _article_xhtml(clip)
    assert "<table>" in body and "<h2>" in body, "the composer dropped the structure"
    assert clip.language == "en"


def test_a_file_without_a_heading_is_named_after_the_file(pile, tmp_path):
    src = tmp_path / "Mina anteckningar.txt"
    src.write_text(SWEDISH, encoding="utf-8")
    clip = pile.add_text_clipping(src, fetch_pictures=False)
    assert clip.title == "Mina anteckningar"
    assert clip.language == "sv", "a Swedish text was not recognised as Swedish"


@pytest.mark.parametrize("name,data,message", [
    ("empty.md", b"   \n", "empty"),
    ("latin1.txt", "Räksmörgås".encode("latin-1") * 40, "UTF-8"),
    ("binary.md", b"\x89PNG\r\n\x1a\n\x00\x00\x00", "not a text file"),
    ("notes.rtf", b"{\\rtf1 hello}", "not a Markdown or text file"),
])
def test_what_is_not_text_is_refused_out_loud(pile, tmp_path, name, data, message):
    from app.paste_compose import ComposeError
    src = tmp_path / name
    src.write_bytes(data)
    with pytest.raises(ComposeError, match=message):
        pile.add_text_clipping(src)
    assert pile.list_clippings() == [], "a refusal left a clipping behind"


def test_a_bom_is_not_part_of_the_title(pile, tmp_path):
    src = tmp_path / "bom.md"
    src.write_bytes("﻿# Titled\n\n".encode("utf-8") + ENGLISH.encode("utf-8"))
    assert pile.add_text_clipping(src, fetch_pictures=False).title == "Titled"


# ── 4: language detection ────────────────────────────────────────────────────

def test_detection_is_quiet_below_the_noise_floor():
    from app.language_check import detect_language
    assert detect_language("Hej hej") is None
    assert detect_language(SWEDISH) == "sv"
    assert detect_language(ENGLISH) == "en"


def test_a_paste_with_no_language_is_detected_not_assumed_english(pile):
    clip = pile.compose_clipping(f"<p>{SWEDISH}</p>", fetch_pictures=False)
    assert clip.language == "sv"


def test_a_stated_language_still_wins(pile):
    clip = pile.compose_clipping(f"<p>{SWEDISH}</p>", language="da",
                                 fetch_pictures=False)
    assert clip.language == "da"


# ── 5: keep as is ────────────────────────────────────────────────────────────

def test_keep_original_is_a_stored_decision_for_several_at_once(pile, tmp_path):
    a = pile.add_clipping("a.epub", article_epub(tmp_path / "a.epub", "A").read_bytes())
    b = pile.add_clipping("b.epub", article_epub(tmp_path / "b.epub", "B").read_bytes())
    assert not a.keep_original, "a new article must default to being translated"
    assert pile.set_keep_original([a.id, b.id, "gone"], True) == 2
    assert all(c.keep_original for c in pile.list_clippings())
    assert pile.set_keep_original([a.id], True) == 0, "an unchanged record was rewritten"
    pile.refresh_clipping(a.id)
    assert pile.get_clipping(a.id).keep_original, "a refresh forgot the user's decision"


def test_a_record_from_before_the_flag_reads_as_translate(pile, tmp_path):
    import json
    clip = pile.add_clipping("a.epub", article_epub(tmp_path / "a.epub", "A").read_bytes())
    meta = json.loads(clip.paths.meta.read_text(encoding="utf-8"))
    meta.pop("keep_original")
    clip.paths.meta.write_text(json.dumps(meta), encoding="utf-8")
    assert pile.get_clipping(clip.id).keep_original is False


def test_the_payload_carries_the_flag(pile, tmp_path):
    clip = pile.add_clipping("a.epub", article_epub(tmp_path / "a.epub", "A").read_bytes())
    assert pile.as_payload(clip)["keep_original"] is False
