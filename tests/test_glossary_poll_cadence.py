"""The chain polls on its own schedule, and reads status and counts in one call.

WHY IT NEEDED ITS OWN SCHEDULE

`_POLL_SCHEDULE` backs off to 300 s. That is right for a translate batch — ONE
wait, often hours, where checking every minute means hundreds of pointless calls
to save five minutes at the end. A glossary chain is FIVE waits in a row, so the
same tail is paid five times over.

MEASURED on the live *Bone Music* run — the gap between the last "not ready"
poll and the poll that found each stage finished, i.e. the window in which the
work was done and Libyx had not looked:

    pass1a  60 s   (stage took 125 s)
    candidates 120 s (244 s)
    terms  180 s   (423 s)
    topups 120 s   (244 s)
    pass1b 305 s   (729 s)

785 s worst case, ~390 s expected, against a total wall clock of 1 772 s.
Between a fifth and nearly half of the wait was not the provider. The last stage
is always worst, because it has had the longest to back off.

WHY IT DOES NOT SIMPLY POLL FASTER EVERYWHERE

Changing `_POLL_SCHEDULE` would have changed translate too, where the trade runs
the other way. The two are now separate, and this file is what stops a later
edit from re-merging them by accident.
"""

from __future__ import annotations

import pytest

from app.glossary_batch import (
    _GLOSSARY_POLL_SCHEDULE,
    _next_glossary_poll_delay,
)
from app.jobs import _POLL_SCHEDULE, _next_poll_delay


# ── The schedule ────────────────────────────────────────────────────────────

def test_the_chain_tops_out_at_a_minute_not_five():
    """The whole point. A stage that finishes just after a check waits at most
    this long to be noticed, and the chain pays it five times."""
    assert max(_GLOSSARY_POLL_SCHEDULE) == 60
    for step in (len(_GLOSSARY_POLL_SCHEDULE), 20, 500):
        assert _next_glossary_poll_delay(step) == 60, \
            "a long stage must keep being checked every minute, not every five"


def test_the_worst_case_across_a_five_stage_chain_is_five_minutes():
    """The number that justifies the change, expressed as the thing the user
    feels: total time the chain can spend finished-but-unnoticed."""
    ceiling = _next_glossary_poll_delay(99)
    assert ceiling * 5 <= 300
    # And what it replaced, from the shipped translate schedule.
    assert _next_poll_delay(99) * 5 == 1500


def test_it_does_not_start_tighter_than_the_fastest_stage_can_finish():
    """The fastest stage in the measured run took 125 s. A check at 5 s can only
    ever find nothing, so the early steps are unchanged from translate's."""
    assert _GLOSSARY_POLL_SCHEDULE[0] >= 30
    assert _next_glossary_poll_delay(0) == 30


def test_the_two_schedules_are_separate_objects():
    """A later edit that pointed the chain back at `_POLL_SCHEDULE` would undo
    this silently — the poller would still work, just slowly again."""
    assert _GLOSSARY_POLL_SCHEDULE is not _POLL_SCHEDULE
    assert _GLOSSARY_POLL_SCHEDULE != _POLL_SCHEDULE


def test_the_chain_poller_uses_its_own_delay_everywhere():
    """Four sites back off: a transient error, a missing key, an ordinary
    pending check, and a batch the provider is still cancelling. All four must
    use the chain's schedule, or one path quietly keeps the five-minute tail."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "app" / "glossary_batch.py").read_text(encoding="utf-8")
    body = src.split("async def poll_glossary_batches", 1)[1] \
              .split("\nasync def ", 1)[0]
    assert body.count("_next_glossary_poll_delay(step)") == 4
    assert "_next_poll_delay(" not in body, \
        "a backoff site still uses translate's five-minute schedule"


def test_a_cancelling_glossary_batch_is_asked_again_not_collected():
    """`cancelling` is not terminal: the results of whatever finished first are
    published only when the batch reaches a terminal state, so collecting one
    fetches nothing. It arrived with STATUS_CANCELLING (0.3.6) and only
    app/jobs.py grew a branch for it — here it fell through to the
    completed/expired arm and was marked ready_to_collect."""
    from pathlib import Path
    from app.job_runner import _POLLABLE_GLOSSARY_BATCH_STATUSES
    src = (Path(__file__).resolve().parent.parent
           / "app" / "glossary_batch.py").read_text(encoding="utf-8")
    body = src.split("async def poll_glossary_batches", 1)[1] \
              .split("\nasync def ", 1)[0]
    assert "if new_status == STATUS_CANCELLING:" in body, \
        "a cancelling glossary batch is collected instead of re-checked"
    # …and it must be parked on a status the scheduler actually wakes for.
    branch = body.split("if new_status == STATUS_CANCELLING:", 1)[1] \
                 .split("continue", 1)[0]
    assert 'status="polling"' in branch, \
        "the cancelling branch parks the row on a status of its own"
    assert "polling" in _POLLABLE_GLOSSARY_BATCH_STATUSES


@pytest.mark.parametrize("step", [0, 1, 2, 3, 4, 99])
def test_every_delay_is_positive_and_bounded(step):
    d = _next_glossary_poll_delay(step)
    assert 0 < d <= 60


def test_a_negative_step_does_not_underflow():
    """`_poll_step` reads a column that can be absent on a resumed row."""
    assert _next_glossary_poll_delay(-5) == _next_glossary_poll_delay(0)


# ── One call, not two ───────────────────────────────────────────────────────

class _CountingBatches:
    """Counts retrieves so the test measures round trips, not just results."""

    def __init__(self, status, counts):
        self.retrieves = 0
        self._status = status
        self._counts = counts

    def retrieve(self, _id):
        self.retrieves += 1
        return type("B", (), {
            "processing_status": self._status,
            "status": self._status,
            "request_counts": self._counts,
        })()


def _counts(**kw):
    return type("RC", (), kw)()


def test_anthropic_status_and_counts_cost_one_retrieve(monkeypatch):
    """Both facts live on the same batch object. Asking twice was two HTTPS
    round trips for one read — tolerable at five minutes, wrong at sixty
    seconds, which is what the chain now runs."""
    import app.batch_providers as bp

    api = _CountingBatches("in_progress",
                           _counts(processing=6, succeeded=6, errored=0,
                                   canceled=0, expired=0))
    monkeypatch.setattr(bp, "_anthropic_client", lambda k: object())
    monkeypatch.setattr(bp, "_anthropic_batches_api", lambda c: api)

    status, progress = bp.check_batch_status_with_progress("anthropic", "b", "k")
    assert api.retrieves == 1, "status and counts still cost two calls"
    assert status == bp.STATUS_PENDING
    assert progress == {"total": 12, "completed": 6, "succeeded": 6, "failed": 0}


def test_openai_status_and_counts_cost_one_retrieve(monkeypatch):
    import app.batch_providers as bp

    api = _CountingBatches("in_progress", _counts(total=4, completed=3,
                                                  failed=1))
    monkeypatch.setattr(bp, "_openai_client",
                        lambda k: type("C", (), {"batches": api})())

    status, progress = bp.check_batch_status_with_progress("openai", "b", "k")
    assert api.retrieves == 1
    assert status == bp.STATUS_PENDING
    # `started` rides along because the stub's status is "in_progress": the
    # poller still sees one flat STATUS_PENDING, but the UI can now tell a batch
    # that has begun from one still sitting in a queue. Anthropic's arm carries
    # no such key — it has no signal that separates the two.
    assert progress == {"total": 4, "completed": 4, "succeeded": 3, "failed": 1,
                        "started": True}


def test_the_status_mapping_is_not_reimplemented():
    """The combined read must call the SAME mapping the status-only check does.
    A provider renaming a state has to break one place, not two."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "app" / "batch_providers.py").read_text(encoding="utf-8")
    body = src.split("def check_batch_status_with_progress", 1)[1] \
              .split("\ndef ", 1)[0]
    for fn in ("_anthropic_status_of", "_openai_status_of"):
        assert fn in body, f"{fn} is not reused — the vocabulary now has two copies"
    # And the status-only checks must go through the same helpers.
    assert "return _anthropic_status_of(" in src
    assert "return _openai_status_of(" in src


def test_a_failed_retrieve_reaches_the_caller(monkeypatch):
    """Only the COUNTS may degrade quietly. Swallowing a failed status read
    would report a live batch as pending for ever."""
    import app.batch_providers as bp

    class _Boom:
        def retrieve(self, _id):
            raise RuntimeError("503")

    monkeypatch.setattr(bp, "_anthropic_client", lambda k: object())
    monkeypatch.setattr(bp, "_anthropic_batches_api", lambda c: _Boom())
    with pytest.raises(RuntimeError):
        bp.check_batch_status_with_progress("anthropic", "b", "k")


def test_unusable_counts_degrade_without_losing_the_status(monkeypatch):
    """A provider that reports no counts (Gemini) or a malformed object must
    still yield a usable status — the progress bar is cosmetic, the status is
    what advances the chain."""
    import app.batch_providers as bp

    api = _CountingBatches("ended", None)
    monkeypatch.setattr(bp, "_anthropic_client", lambda k: object())
    monkeypatch.setattr(bp, "_anthropic_batches_api", lambda c: api)

    status, progress = bp.check_batch_status_with_progress("anthropic", "b", "k")
    assert status == bp.STATUS_COMPLETED
    assert progress is None


def test_an_unintegrated_provider_falls_back_to_two_calls(monkeypatch):
    """This is an optimisation, not a capability — Mistral and Gemini have no
    combined arm and must keep working."""
    import app.batch_providers as bp

    calls: list[str] = []
    monkeypatch.setattr(bp, "check_batch_status",
                        lambda *a: calls.append("status") or bp.STATUS_PENDING)
    monkeypatch.setattr(bp, "batch_progress",
                        lambda *a: calls.append("progress") or None)
    status, progress = bp.check_batch_status_with_progress("mistral", "b", "k")
    assert status == bp.STATUS_PENDING
    assert progress is None
    assert calls == ["status", "progress"]
