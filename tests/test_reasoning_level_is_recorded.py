"""What reasoning level did this run actually use?

Until 2026-08-13 nothing could answer that. The level lived in a contextvar, was
sent to the provider, and was written down nowhere: not on the job row, not in the
request log, and not in the raw batch dump. When a DeepSeek run started spending
its entire 16 000-token output cap on hidden thinking, three paid runs went into
narrowing what one recorded field would have said outright.

Two fixes, one test each layer:
  * `job_state.extra` carries the resolved levels, written once per job.
  * the per-call request log line prints whichever reasoning channel was used.

Run with: pytest tests/test_reasoning_level_is_recorded.py -v
"""

from __future__ import annotations

import asyncio
import inspect
import re

import pytest

from app import translator as T


# ── the job row ──────────────────────────────────────────────────────────────


def test_every_job_kind_records_its_levels() -> None:
    """The recording call sits beside the binding at EVERY `_run()`, not at the
    handful that happen to reach a reasoning model.

    Counted rather than spot-checked, and for the reason D-374 gives: a rule the
    next caller has to remember is the one they forget. A ninth job kind that
    binds the level and does not record it would be invisible otherwise — and the
    job that needed this was a plain translate, not an exotic path.
    """
    from cli import sidecar

    src = inspect.getsource(sidecar)
    binds = src.count("_bind_deepseek_effort(payload)\n")
    records = src.count("await _record_reasoning_levels(runner, job_id)")
    assert binds >= 8, f"expected at least 8 binding sites, found {binds}"
    assert records == binds, (
        f"{binds} job kinds bind a reasoning level but only {records} record it"
    )


def test_the_record_is_written_after_the_binding() -> None:
    """Order matters: it records the RESOLVED level (what will actually be sent),
    not the raw payload, so an unknown value shows as the default it fell back to
    rather than as the typo the frontend sent."""
    from cli import sidecar

    src = inspect.getsource(sidecar)
    for m in re.finditer(r"_bind_deepseek_effort\(payload\)\n(.*)\n", src):
        assert "_record_reasoning_levels" in m.group(1), (
            "the record must be the statement directly after the binding"
        )


def test_it_records_the_resolved_default_not_the_raw_payload() -> None:
    """An absent level is still an answer: "this run used <the default>".

    Asserted against the constants, not literals — the point of this test is that
    resolution happens BEFORE the write, so a run's record says what it actually
    did. Which default is in force is a different question, pinned in
    test_deepseek_provider.py::test_the_default_is_high; hardcoding "off" here
    made this fail for a reason it was never about when that default moved."""
    from cli.sidecar import _record_reasoning_levels

    writes: list[dict] = []

    class _Runner:
        async def set_state(self, job_id, **kw):
            writes.append({"job_id": job_id, **kw})

    async def _run():
        T.set_deepseek_effort(None)      # absent → the pinned default
        T.set_openai_effort("nonsense")  # junk → the pinned default
        await _record_reasoning_levels(_Runner(), "job1")

    asyncio.run(_run())
    assert len(writes) == 1
    assert writes[0]["deepseek_thinking"] == T._DEEPSEEK_DEFAULT_EFFORT
    # Not the raw inputs: `None` and "nonsense" must never reach the record.
    assert writes[0]["deepseek_thinking"] in T._DEEPSEEK_EFFORTS
    assert writes[0]["openai_reasoning"] == T._OPENAI_DEFAULT_EFFORT


def test_it_records_a_level_that_was_set() -> None:
    from cli.sidecar import _record_reasoning_levels

    writes: list[dict] = []

    class _Runner:
        async def set_state(self, job_id, **kw):
            writes.append(kw)

    async def _run():
        T.set_deepseek_effort("high")
        T.set_openai_effort("off")
        await _record_reasoning_levels(_Runner(), "job1")

    asyncio.run(_run())
    assert writes[0]["deepseek_thinking"] == "high"
    assert writes[0]["openai_reasoning"] == "off"


def test_a_failed_state_write_never_fails_the_job() -> None:
    """A diagnostic field is not worth failing a paid job over."""
    from cli.sidecar import _record_reasoning_levels

    class _Runner:
        async def set_state(self, job_id, **kw):
            raise RuntimeError("db is gone")

    async def _run():
        await _record_reasoning_levels(_Runner(), "job1")

    asyncio.run(_run())  # must not raise


# ── the request log line ─────────────────────────────────────────────────────


def _logged(kwargs: dict, capsys) -> str:
    T._log_request_kwargs("test", kwargs, 0.2)
    return capsys.readouterr().out


def test_the_deepseek_channel_is_logged(capsys) -> None:
    """DeepSeek only honours the level inside extra_body — litellm drops it
    otherwise — so that is the channel a DeepSeek diagnosis needs."""
    out = _logged({
        "model": "deepseek/deepseek-v4-pro", "max_tokens": 16000, "messages": [],
        "extra_body": {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
    }, capsys)
    assert "extra_body=" in out
    assert "'reasoning_effort': 'high'" in out


def test_the_openai_channel_is_logged(capsys) -> None:
    """OpenAI takes it as a top-level kwarg instead."""
    out = _logged({
        "model": "gpt-5.6-terra", "max_tokens": 16000, "messages": [],
        "reasoning_effort": "high",
    }, capsys)
    assert "reasoning_effort='high'" in out


def test_the_anthropic_channel_is_logged(capsys) -> None:
    out = _logged({
        "model": "claude-sonnet-5", "max_tokens": 8000, "messages": [],
        "thinking": {"type": "disabled"},
    }, capsys)
    assert "thinking=" in out


def test_a_call_with_no_reasoning_says_nothing_extra(capsys) -> None:
    """The line is read on every call; a run with no reasoning must not grow a
    trailing `reasoning_effort=None` that reads as a value."""
    out = _logged({"model": "gpt-4.1", "max_tokens": 4000, "messages": []}, capsys)
    assert "reasoning" not in out
    assert "extra_body" not in out
    assert "max_tokens=4000" in out  # the rest of the line still works


def test_the_line_still_carries_what_it_always_did(capsys) -> None:
    out = _logged({
        "model": "deepseek/deepseek-v4-pro", "max_tokens": 16000,
        "messages": [{"role": "system", "content": "abc"},
                     {"role": "user", "content": "defg"}],
        "extra_body": {"reasoning_effort": "low"},
    }, capsys)
    assert "model=deepseek/deepseek-v4-pro" in out
    assert "max_tokens=16000" in out
    assert "messages=2" in out
    assert "prompt_chars=7" in out


# ── the line has to be READABLE while it matters ─────────────────────────────


def test_stdout_is_line_buffered_so_the_diagnostics_appear_live() -> None:
    """The request line is printed BEFORE the call goes out, which is the whole
    point — a call that hangs or dies early still says what it asked for. That
    only holds if stdout is line-buffered.

    Python block-buffers stdout when it is a pipe, and the sidecar's stdout IS a
    pipe (the Rust host forwards it to the log). Measured 2026-08-13 on a live
    run: 0 `[stdout]` lines in the log while the run was in flight, against 101
    in the finished one — so the level being asked for was unreadable at exactly
    the moment it was needed. A source assertion because buffering mode cannot be
    observed from inside the test process once pytest has replaced stdout.
    """
    from cli import sidecar

    src = inspect.getsource(sidecar.main)
    assert "sys.stdout.reconfigure(line_buffering=True)" in src, (
        "without this every print-based diagnostic lags ~8 kB behind the run"
    )
    # Guarded: a redirected or closed stream has no reconfigure, and losing the
    # sidecar over a logging nicety would be worse than the lag it fixes.
    assert "except (AttributeError, ValueError)" in src
