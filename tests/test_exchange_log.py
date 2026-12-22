"""The book's model log (D-698): every request as numbers, never the key or the text.

Driven through the real `_acompletion_with_backoff` with litellm's call stubbed,
so a row is proved to come from the one place every model call passes — and the
privacy half is proved on the file as written, not on the record builder alone.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

import app.exchange_log as xl
import app.translator as T
from app.jobs import _ensure_litellm

litellm = _ensure_litellm()
T._ensure_litellm()

ROOT = Path(__file__).resolve().parent.parent
LIB_RS = (ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
MAIN_TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")

KEY = "sk-test-secret-key-123456"
BOOK_TEXT = "The committee met on a rainy Tuesday"
REPLY_TEXT = "Kommittén möttes en regnig tisdag"


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", "cloud")
    monkeypatch.setenv("LIBYX_CUSTOM_API_KEY", KEY)
    monkeypatch.setenv("LIBYX_CUSTOM_RETRIES", "0")
    monkeypatch.setenv("LIBYX_CUSTOM_REASONING", "high")
    xl._line_counts.clear()
    token = T._usage_log_ctx.set((tmp_path, "chapter-1"))
    yield tmp_path
    T._usage_log_ctx.reset(token)


def _send(stub):
    orig = litellm.acompletion
    litellm.acompletion = stub
    try:
        return asyncio.run(T._acompletion_with_backoff(
            model="custom/qwen", max_tokens=12000, _caller="_request_translations",
            messages=[{"role": "user", "content": BOOK_TEXT}],
        ))
    finally:
        litellm.acompletion = orig


def _file(book: Path) -> str:
    return (book / xl.FILENAME).read_text(encoding="utf-8")


def test_an_answer_is_logged_as_numbers_and_the_length_of_the_reply(book):
    async def reply(**kwargs):
        return litellm.ModelResponse(
            choices=[{"index": 0, "finish_reason": "length",
                      "message": {"role": "assistant", "content": REPLY_TEXT}}],
            usage={"prompt_tokens": 4193, "completion_tokens": 12000, "total_tokens": 16193,
                   "completion_tokens_details": {"reasoning_tokens": 11000}},
        )

    _send(reply)
    (row,) = [json.loads(line) for line in _file(book).splitlines()]
    assert row["outcome"] == "answered" and row["finish_reason"] == "length"
    assert (row["prompt_tokens"], row["completion_tokens"], row["reasoning_tokens"]) == (4193, 12000, 11000)
    assert row["answer_chars"] == len(REPLY_TEXT)
    assert (row["max_tokens"], row["thinking"], row["caller"]) == (12000, "high", "_request_translations")
    assert row["prompt_chars"] == len(BOOK_TEXT)


def test_the_log_never_holds_the_key_the_prompt_or_the_reply(book):
    async def reply(**kwargs):
        assert kwargs["api_key"] == KEY, "the stub must see the wire copy, or this proves nothing"
        return litellm.ModelResponse(
            choices=[{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": REPLY_TEXT}}],
            usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        )

    _send(reply)
    written = _file(book)
    for secret in (KEY, BOOK_TEXT, REPLY_TEXT, "gateway.example"):
        assert secret not in written, secret


def test_an_error_is_logged_with_its_class_status_and_a_scrubbed_message(book):
    async def refuse(**kwargs):
        raise litellm.ServiceUnavailableError(
            message=f"upstream refused key {KEY}", llm_provider="openai", model="qwen")

    with pytest.raises(Exception):
        _send(refuse)
    rows = [json.loads(line) for line in _file(book).splitlines()]
    assert rows, "a failed request must leave a row — it is the one the user needs"
    row = rows[-1]
    assert row["outcome"] == "error" and row["error"] == "ServiceUnavailableError"
    assert row["status"] == 503
    assert KEY not in row["message"] and "[key]" in row["message"]


def test_nothing_is_written_for_a_call_made_for_no_book(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", "https://gateway.example/v1")
    assert T._usage_log_ctx.get() is None

    async def reply(**kwargs):
        return litellm.ModelResponse(
            choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    _send(reply)
    assert not list(tmp_path.iterdir())


def test_the_log_keeps_the_newest_rows_when_it_doubles(tmp_path):
    xl._line_counts.clear()
    for n in range(2 * xl.CAP + 5):
        xl.append(tmp_path, {"n": n})
    rows = [json.loads(line) for line in (tmp_path / xl.FILENAME).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == xl.CAP + 5
    assert rows[0]["n"] == xl.CAP and rows[-1]["n"] == 2 * xl.CAP + 4


def test_both_rungs_of_the_ladder_record():
    source = (ROOT / "app" / "translator.py").read_text(encoding="utf-8")
    ladder = source[source.index("async def _acompletion_with_backoff("):]
    ladder = ladder[:ladder.index("\ndef ")]
    assert ladder.count("await _call_recorded(") == 2
    # The one bare `_call()` left is the one inside `_call_recorded` itself.
    assert ladder.count("await _call()") == 1, "a rung that bypasses the log"


def test_the_reader_returns_as_many_rows_as_the_writer_keeps():
    assert f"const EXCHANGE_LOG_ROWS: usize = {xl.CAP};" in LIB_RS


def test_the_bug_report_does_not_read_the_model_log():
    """The report promises no book text; the log is kept out of it by construction."""
    report = LIB_RS[re.search(r"fn get_bug_report\(", LIB_RS).start():]
    report = report[:report.index("\n}\n")]
    assert "exchange_log" not in report


def test_no_model_log_button_on_a_batch_run():
    """D-700: batch requests go through the provider's batch API, which the log
    never sees — every site that shows a Model log button must rule batch out."""
    sites = re.findall(r"(?:result)?[eE]xchangeLogBtn\.hidden = ([^;]+);", MAIN_TS)
    shown = [expr for expr in sites if expr.strip() != "true"]
    assert len(shown) == 4
    for expr in shown:
        assert "currentJobIsBatch" in expr, expr


def test_the_pop_up_writes_text_not_markup():
    body = MAIN_TS[MAIN_TS.index("function renderExchangeRows("):]
    body = body[:body.index("\n}\n")]
    assert "innerHTML" not in body and "textContent" in body
    assert re.search(r'"get_exchange_log",\s*\{\s*epubId\s*\}', MAIN_TS)
