"""One malformed entry must not cost the whole answer (2026-08-18).

A translated magazine issue shipped with all 60 chapter names still in English.
The model had answered correctly — the log's own excerpt shows
`{"id": 0, "html": "Marcos metod"}` — and the call was paid for, but
`_extract_json` asks whether the WHOLE document is JSON and one bad object
answers no. The body path survives that (`_translate_batch` re-asks for what is
missing); the TOC pass has no rescue path behind it at all, so it kept every
original title.

`_post_blocks_to_llm` now reads the list object by object before giving up, and
the warning names where the document broke instead of quoting its opening.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.translator import _post_blocks_to_llm, _TruncatedBatch


def _response(content: str, *, finish_reason: str = "stop") -> MagicMock:
    usage = MagicMock()
    usage.completion_tokens = 1239
    usage.prompt_tokens = 1189
    usage.completion_tokens_details = None
    choice = MagicMock()
    choice.message.content = content
    choice.finish_reason = finish_reason
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = usage
    return resp


def _post(content: str, *, finish_reason: str = "stop", n: int = 3):
    async def _run():
        with patch("app.translator._acompletion_with_backoff",
                   new_callable=AsyncMock, return_value=_response(
                       content, finish_reason=finish_reason)), \
             patch("app.translator._usage_log_ctx") as ctx:
            ctx.get.return_value = None
            return await _post_blocks_to_llm(
                [{"id": i, "html": f"Titel {i}"} for i in range(n)],
                system_text="translate the titles",
                model="deepseek/deepseek-v4-pro",
                caller="toc",
            )
    return asyncio.run(_run())


def _titles(n: int) -> str:
    return ",\n".join(f'{{"id": {i}, "html": "Rubrik {i}"}}' for i in range(n))


def test_a_clean_response_is_returned_whole():
    got = _post('{"translations": [' + _titles(3) + "]}")
    assert [t["html"] for t in got] == ["Rubrik 0", "Rubrik 1", "Rubrik 2"]


def test_one_malformed_entry_no_longer_costs_the_others():
    broken = '{"translations": [' + _titles(3) + ",,]}"
    got = _post(broken)
    assert got is not None, "the whole answer was thrown away"
    assert {t["id"] for t in got} == {0, 1, 2}


def test_a_response_with_nothing_to_salvage_still_returns_none():
    assert _post("Sorry, I could not do that.") is None


def test_truncation_still_raises_rather_than_salvaging():
    """A cut-off response has its own answer (D-087: split, do not retry), and
    that answer is better than a partial one — the salvage sits below it."""
    with pytest.raises(_TruncatedBatch):
        _post('{"translations": [' + _titles(3), finish_reason="length")


def test_the_salvaged_entries_reach_the_toc_write_back():
    """End to end: a malformed response now renames the chapters."""
    from app.translator import translate_book_toc

    class Link:
        def __init__(self, title):
            self.title = title
            self.href = "a.xhtml"

    class Book:
        pass

    book = Book()
    book.toc = [Link("Marco's method"), Link("The wrong weapon")]
    broken = ('{"translations": ['
              '{"id": 0, "html": "Marcos metod"},,'
              '{"id": 1, "html": "Fel vapen"}]}')

    async def _run():
        with patch("app.translator._acompletion_with_backoff",
                   new_callable=AsyncMock, return_value=_response(broken)), \
             patch("app.translator._usage_log_ctx") as ctx, \
             patch("app.translator._fix_toc_titles_from_nav"):
            ctx.get.return_value = None
            await translate_book_toc(book, "Swedish", "deepseek/deepseek-v4-pro",
                                     None, cache_path=None)
    asyncio.run(_run())
    assert [l.title for l in book.toc] == ["Marcos metod", "Fel vapen"]
