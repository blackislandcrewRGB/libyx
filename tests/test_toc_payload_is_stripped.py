"""The model is sent the title the cache is keyed on (D-638).

`translate_book_toc` keyed `pending`, `fresh` and the write-back on
`obj.title.strip()`, and sent `obj.title`. Measured over all 1 003 books:
**356 titles across 17** carry whitespace the source markup's indentation put
there, so those titles were paid for wrapped in it and answered with it echoed
back.

Two things this must NOT do, both asserted below:

* **move the prompt-cache prefix.** `blocks_payload` becomes the *user*
  message; `cache_control` is placed only on the system message
  (`_build_system_message`). Stripping here cannot reach it.
* **invalidate a cache written under the old behaviour.** The key was already
  stripped on both the write and the read side, so every entry a user has paid
  for still matches. Nobody pays twice.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from app.translator import translate_book_toc


class _Link:
    def __init__(self, href: str, title: str) -> None:
        self.href = href
        self.title = title


class _Book:
    def __init__(self, toc) -> None:
        self.toc = toc


PADDED = "\n      A Long Walk\n    "


def _book() -> _Book:
    return _Book([_Link("ch1.xhtml", PADDED),
                  _Link("ch2.xhtml", "The End")])


def _echo():
    seen: list[list[str]] = []

    async def _call(blocks, _system, _model, caller=None):
        seen.append([b["html"] for b in blocks])
        return [{"id": b["id"], "html": "SV: " + b["html"]} for b in blocks]

    return _call, seen


def _run(book, cache_path, call):
    with (
        patch("app.translator._post_blocks_to_llm", side_effect=call),
        patch("app.translator._fix_toc_titles_from_nav"),
    ):
        asyncio.run(translate_book_toc(
            book, "svenska", "test/model", None, cache_path=cache_path))


def test_the_padded_title_is_sent_stripped(tmp_path: Path) -> None:
    call, seen = _echo()
    _run(_book(), tmp_path / "c.json", call)
    assert seen == [["A Long Walk", "The End"]]


def test_the_written_back_title_carries_no_indentation(tmp_path: Path) -> None:
    call, _seen = _echo()
    book = _book()
    _run(book, tmp_path / "c.json", call)
    assert [e.title for e in book.toc] == ["SV: A Long Walk", "SV: The End"]


def test_a_cache_written_before_the_change_still_hits(tmp_path: Path) -> None:
    """The key was stripped on both sides all along; only the payload moved.
    A user who has already paid for this title must not pay again."""
    cache = tmp_path / "c.json"
    cache.write_text(json.dumps({
        "target_language": "svenska",
        "titles": {"A Long Walk": "En lång promenad", "The End": "Slutet"},
    }), encoding="utf-8")
    call, seen = _echo()
    book = _book()
    _run(book, cache, call)

    assert seen == [], "a fully cached book must not reach the model"
    assert [e.title for e in book.toc] == ["En lång promenad", "Slutet"]


def test_the_cache_this_run_writes_is_keyed_the_same_way(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"
    call, _seen = _echo()
    _run(_book(), cache, call)
    titles = json.loads(cache.read_text(encoding="utf-8"))["titles"]
    assert set(titles) == {"A Long Walk", "The End"}
    assert PADDED not in titles


def test_the_cache_control_breakpoint_is_not_on_the_payload() -> None:
    """The prompt-cache prefix, asserted where it is placed rather than by
    reasoning about it: `_post_blocks_to_llm` puts `blocks_payload` in the user
    message, and `_build_system_message` is the only thing that carries
    `cache_control`."""
    import inspect

    from app.translator import _build_system_message, _post_blocks_to_llm
    src = inspect.getsource(_post_blocks_to_llm)
    assert '{"role": "user", "content": user_payload}' in src
    assert "cache_control" not in src
    assert "cache_control" in inspect.getsource(_build_system_message)


def test_an_untitled_entry_never_reaches_the_payload(tmp_path: Path) -> None:
    """`(obj.title or "")` matches the spelling the cache key already used, but
    it is belt-and-braces rather than a live branch: `_collect_toc_items`
    filters on `entry.title` being truthy, so `None` never gets this far. The
    model is not called at all for a TOC of untitled leaves."""
    call, seen = _echo()
    book = _Book([_Link("ch1.xhtml", None)])
    _run(book, tmp_path / "c.json", call)
    assert seen == []


def test_a_whitespace_only_title_is_the_case_that_does_get_through(
        tmp_path: Path) -> None:
    """Truthy, so collected; blank once stripped, so the key is `""`. This is
    the one shape where the old payload and the new one differ in kind rather
    than in padding — the model used to be asked to translate indentation."""
    call, seen = _echo()
    book = _Book([_Link("ch1.xhtml", "   \n  ")])
    _run(book, tmp_path / "c.json", call)
    assert seen == [[""]]
