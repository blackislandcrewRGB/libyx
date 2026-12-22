"""Text files and Markdown into the pile.

The pile's door is `compose_clipping`, which takes HTML and makes a one-article
EPUB of it (D-478). A Markdown or plain-text file is therefore only a question
of producing that HTML — nothing below the door learns that the article began
life as a `.md`, which is the property the pile was built around.

**Why markdown-it-py.** A port of markdown-it, MIT, pure Python, and CommonMark
by construction rather than by approximation. The Markdown this is for —
research write-ups exported from a chat assistant, notes — measured as headings,
bold, tables and fenced code; no footnotes and no raw HTML in the specimens
(docs/COLLECT_KEEP_ORIGINAL_INVESTIGATION.md §2). Tables and strikethrough are
the two GFM rules enabled on top of CommonMark; footnotes are a plugin and were
left out until a real file needs them.

**Raw HTML is escaped, not rendered** (`html: False`). A `.md` file is text the
user owns, but an embedded `<script>` or `<iframe>` in it is not article
content, and the sanitizer downstream would strip it anyway — escaping here
means the reader sees what was literally written rather than a silent gap.
"""
from __future__ import annotations

import re
from html import escape
from pathlib import Path

from app.paste_compose import ComposeError

#: Extensions this module reads. Lower-case, with the dot.
MARKDOWN_SUFFIXES = (".md", ".markdown")
TEXT_SUFFIXES = (".txt",)
SUFFIXES = MARKDOWN_SUFFIXES + TEXT_SUFFIXES

# A YAML front-matter block at the very top — Obsidian and static-site notes
# carry one. Rendered as Markdown it becomes a rule followed by a paragraph of
# `key: value` lines at the head of the chapter, which is metadata, not prose.
_FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n.*?\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)", re.S)
_ATX_HEADING = re.compile(r"^[ ]{0,3}#{1,6}[ \t]+\S", re.M)

_renderer = None


def _markdown():
    """The renderer, built once. Imported lazily so a sidecar that never sees
    a `.md` does not pay for the import."""
    global _renderer
    if _renderer is None:
        from markdown_it import MarkdownIt
        _renderer = (MarkdownIt("commonmark", {"html": False, "linkify": False})
                     .enable(["table", "strikethrough"]))
    return _renderer


def strip_front_matter(text: str) -> str:
    return _FRONT_MATTER.sub("", text, count=1)


def markdown_to_html(text: str) -> str:
    """Markdown source → an HTML fragment for `compose_clipping`."""
    return _markdown().render(strip_front_matter(text))


def plain_text_to_html(text: str) -> str:
    """Plain text → paragraphs.

    Blank lines are the only structure plain text has, so they are the only
    structure honoured — the same rule the paste dialog applies to a plain-text
    paste, so a `.txt` dropped and the same text pasted become the same article.
    A single line break inside a paragraph is a wrap, not a break.
    """
    paragraphs = (re.sub(r"\s*\n\s*", " ", p.strip())
                  for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n")))
    return "".join(f"<p>{escape(p)}</p>" for p in paragraphs if p)


def has_heading(text: str) -> bool:
    """Does this Markdown name itself? If not, the file's name is the better
    title than the opening sentence `compose` would otherwise guess."""
    return bool(_ATX_HEADING.search(strip_front_matter(text)))


def decode(data: bytes, name: str) -> str:
    """The file's text, or a refusal a reader can act on.

    UTF-8 (with or without a BOM) and BOM-marked UTF-16 — what every current
    editor writes. Anything else is refused rather than guessed at: a Latin-1
    fallback never fails, which is exactly why it would turn a mis-saved file
    into a chapter of mojibake without a word said.
    """
    if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ComposeError(f"{name} is not a text file.")
    try:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            return data.decode("utf-16")
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ComposeError(
            f"{name} is not saved as UTF-8 text. Save it as UTF-8 and drop it again.")


def file_to_html(path: Path) -> tuple[str, str]:
    """A dropped text file → (HTML fragment, title to use).

    The title is "" when the Markdown carries its own heading — `compose` then
    takes that heading, exactly as it does for a paste — and the file's stem
    otherwise.
    """
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise ComposeError(f"{path.name} is not a Markdown or text file.")
    text = decode(path.read_bytes(), path.name)
    if not text.strip():
        raise ComposeError(f"{path.name} is empty.")
    if suffix in MARKDOWN_SUFFIXES:
        return markdown_to_html(text), ("" if has_heading(text) else path.stem)
    return plain_text_to_html(text), path.stem
