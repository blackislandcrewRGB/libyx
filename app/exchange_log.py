"""The book's model log: one line per request Libyx sent, as numbers (D-698).

What a row holds: when the answer (or the error) came back, which step asked
(`_caller`), the model, which rung of the retry ladder, the limit sent
(`max_tokens`), the thinking level sent, how big the prompt was in characters,
how long the request took, and how it ended — finish_reason and token counts, or
the error class, HTTP status and the provider's message.

What a row never holds: the API key, the prompt text, or the model's reply. The
reply is translated book text, so only its LENGTH is kept; a provider message is
cut short and any key the environment holds is scrubbed out of it. The file sits
in the book's own work folder and is not part of a bug report or Save
diagnostics — `get_exchange_log` in lib.rs is its only reader.

Capped: once the file holds `2 * CAP` lines it is rewritten with the newest `CAP`.
Fail-soft everywhere — bookkeeping must never break a run.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from app.storage import write_text_atomic

logger = logging.getLogger(__name__)

FILENAME = "exchange_log.jsonl"
# Rows kept — `EXCHANGE_LOG_ROWS` in src-tauri/src/lib.rs, test-pinned.
CAP = 200
MESSAGE_CHARS = 300

# Lines per file this process has counted, so an append does not re-read the file.
_line_counts: dict[Path, int] = {}


def append(epub_dir: Path, record: dict) -> None:
    """Add one row to the book's log, trimming it to the newest CAP when it doubles."""
    try:
        path = Path(epub_dir) / FILENAME
        count = _line_counts.get(path)
        if count is None:
            count = _count_lines(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        count += 1
        if count >= 2 * CAP:
            newest = path.read_text(encoding="utf-8").splitlines()[-CAP:]
            write_text_atomic(path, "\n".join(newest) + "\n")
            count = len(newest)
        _line_counts[path] = count
    except Exception:  # noqa: BLE001 — a log row is never worth a failed request
        logger.debug("could not append to the model log in %s", epub_dir, exc_info=True)


def build_record(
    *,
    caller: str,
    model: str,
    kwargs: dict,
    attempt: int,
    seconds: float,
    thinking: str | None = None,
    response: object = None,
    error: BaseException | None = None,
) -> dict:
    """The row for one request. `kwargs` must be the caller's — never the wire copy."""
    record: dict = {
        "ts": round(time.time(), 3),
        "caller": caller or "",
        "model": model or "",
        "attempt": int(attempt),
        "max_tokens": _int_or_none(kwargs.get("max_tokens")),
        "thinking": thinking if isinstance(thinking, str) and thinking else None,
        "prompt_chars": _prompt_chars(kwargs.get("messages")),
        "seconds": round(float(seconds), 1),
    }
    if error is not None:
        status = getattr(error, "status_code", None)
        record.update(
            outcome="error",
            error=type(error).__name__,
            status=status if isinstance(status, int) else None,
            message=_scrub(str(error))[:MESSAGE_CHARS],
        )
        return record

    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    choices = getattr(response, "choices", None) or []
    first = choices[0] if choices else None
    content = getattr(getattr(first, "message", None), "content", None)
    record.update(
        outcome="answered",
        finish_reason=getattr(first, "finish_reason", None),
        prompt_tokens=_int_or_zero(getattr(usage, "prompt_tokens", 0)),
        completion_tokens=_int_or_zero(getattr(usage, "completion_tokens", 0)),
        reasoning_tokens=_int_or_zero(getattr(details, "reasoning_tokens", 0)) if details else 0,
        # The length of the reply, never the reply.
        answer_chars=len(content) if isinstance(content, str) else 0,
    )
    return record


def _scrub(message: str) -> str:
    """Remove any API key the sidecar holds from a provider's message.

    Every provider key reaches the sidecar as an environment variable ending in
    `_API_KEY` (keychain.rs `PROVIDERS`); a provider that echoes the key it was
    sent would otherwise write it into a file shown on screen.
    """
    for name, value in os.environ.items():
        if name.endswith("_API_KEY") and value and len(value) >= 8 and value in message:
            message = message.replace(value, "[key]")
    return message


def _prompt_chars(messages: object) -> int:
    total = 0
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += sum(len(part["text"]) for part in content
                         if isinstance(part, dict) and isinstance(part.get("text"), str))
    return total


def _count_lines(path: Path) -> int:
    try:
        with path.open("rb") as fh:
            return sum(1 for _ in fh)
    except FileNotFoundError:
        return 0


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _int_or_zero(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
