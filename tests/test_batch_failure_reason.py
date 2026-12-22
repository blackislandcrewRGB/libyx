"""A failed batch must arrive carrying the provider's own reason.

Reported from a real 0.3.7 install: three OpenAI glossary chains failed within a
minute of submission and the whole of what the app could say was "openai
glossary batch reported failure". Nothing in the bug report, the log tail or the
UI named a cause, and the one that matters most in that shape — an account-level
batch queue limit — is invisible from everywhere else in the app, because batch
limits are separate from the realtime limits that make a key look healthy.

The reason was on the batch object the whole time. These pin that Libyx reads
it, and that reading it can never be what turns a reported failure into a crash.
"""
from __future__ import annotations

import pathlib
import types

import app.batch_providers as bp

REPO = pathlib.Path(__file__).resolve().parents[1]


def _fake_openai(monkeypatch, batch) -> None:
    monkeypatch.setattr(
        bp, "_openai_client",
        lambda key: types.SimpleNamespace(
            batches=types.SimpleNamespace(retrieve=lambda _id: batch)),
    )


def test_the_openai_queue_limit_reaches_the_user(monkeypatch):
    """The exact shape OpenAI returns when the account's enqueued-token budget
    is full — the failure this was written for."""
    batch = types.SimpleNamespace(errors=types.SimpleNamespace(data=[
        types.SimpleNamespace(
            code="token_limit_exceeded",
            message="Enqueued token limit reached for gpt-5.4-mini",
            param=None, line=None),
    ]))
    _fake_openai(monkeypatch, batch)
    why = bp.batch_failure_reason("openai", "batch_x", "sk-test")
    assert why is not None
    assert "token_limit_exceeded" in why
    assert "Enqueued token limit" in why


def test_a_dict_shaped_errors_payload_reads_the_same(monkeypatch):
    """The SDK hands back objects; a raw HTTP path hands back dicts. Both are
    the same fact and neither may be the one that reads as 'no reason given'."""
    _fake_openai(monkeypatch, types.SimpleNamespace(
        errors={"data": [{"code": "invalid_request", "message": "bad body"}]}))
    why = bp.batch_failure_reason("openai", "batch_x", "sk-test")
    assert why == "invalid_request bad body"


def test_no_errors_object_is_no_reason_not_a_crash(monkeypatch):
    _fake_openai(monkeypatch, types.SimpleNamespace(errors=None))
    assert bp.batch_failure_reason("openai", "batch_x", "sk-test") is None


def test_a_raising_provider_never_masks_the_failure(monkeypatch):
    """This runs on the failure branch. If it raised, a reported failure would
    become an unhandled exception in the poll loop — strictly worse than the
    silence it exists to fix."""
    def boom(_key):
        raise RuntimeError("provider down")
    monkeypatch.setattr(bp, "_openai_client", boom)
    assert bp.batch_failure_reason("openai", "batch_x", "sk-test") is None


def test_an_unknown_provider_answers_none(monkeypatch):
    assert bp.batch_failure_reason("nosuch", "id", "key") is None


def test_both_failure_branches_ask_why():
    """The glossary chain and the translate batch had the same blind spot, and
    fixing one of them would leave the other reporting a dead end."""
    for name in ("app/glossary_batch.py", "app/jobs.py"):
        src = (REPO / name).read_text(encoding="utf-8")
        body = src.split("if new_status == STATUS_FAILED:", 1)[1][:2600]
        assert "batch_failure_reason(" in body, (
            f"{name}'s failure branch still reports a bare 'reported failure'"
        )
        assert ".withReason" in body, (
            f"{name} reads the reason but does not render it — resolveError "
            "shows the localized key, so a reason that never reaches a key "
            "never reaches the screen"
        )


def test_the_reason_has_somewhere_to_go_in_english():
    """A key the frontend renders with no {{reason}} slot would drop it."""
    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for key in ("error.batchJobReportedFailure.withReason",
                "error.glossaryBatchReportedFailure.withReason"):
        assert key in en, f"{key} is missing — the reason renders as nothing"
        assert "{{reason}}" in en[key]
        assert "{{provider}}" in en[key]


def test_openai_file_not_yet_visible_detector():
    """OpenAI's exact wording for the batch-validator-can't-see-its-own-upload
    bug (community reports as recent as 2026-08-28) must be recognized — and
    nothing else with an unrelated `invalid_request` code should false-positive
    into the friendlier message."""
    from app.jobs import _is_openai_file_not_yet_visible

    real = ("invalid_request Cannot find file file-Example00000000000001, or "
            "organization org-Example0000000000000001 does not have access "
            "to it.")
    assert _is_openai_file_not_yet_visible(real)
    assert not _is_openai_file_not_yet_visible(
        "token_limit_exceeded Enqueued token limit reached for gpt-5.4-mini")
    assert not _is_openai_file_not_yet_visible("invalid_request bad body")


def test_jobs_failure_branch_special_cases_the_file_visibility_bug():
    """Same shape as test_both_failure_branches_ask_why: pin that the OpenAI
    file-visibility bug reaches its own friendlier key rather than falling
    into the generic `.withReason` message, which never explains that it
    isn't the user's account or key."""
    src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    body = src.split("if new_status == STATUS_FAILED:", 1)[1][:2600]
    assert "_is_openai_file_not_yet_visible" in body
    assert "openaiFileNotYetVisible" in body


def test_the_file_visibility_key_has_a_reason_slot_in_english():
    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    key = "error.batchJobReportedFailure.openaiFileNotYetVisible"
    assert key in en, f"{key} is missing — the reason renders as nothing"
    assert "{{reason}}" in en[key]


def test_a_lost_submit_answer_is_not_reported_as_nothing_created():
    """[R10] The provider may have committed the batch and lost the response.
    The message used to say Libyx "could not hand your book" to the queue and
    end on "Start the run again." — an assertion about money that is false
    exactly when it costs the user twice. It may name the uncertainty; it may
    not assert the negative."""
    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    msg = en["error.batchSubmitFailed"]
    assert "could not confirm" in msg, (
        "the message asserts what happened at the provider; a lost response "
        "means Libyx does not know"
    )
    assert "already being billed" in msg, "the double-bill risk goes unmentioned"
    assert not msg.rstrip().endswith("Start the run again."), (
        "a bare 'start it again' is the instruction that double-bills"
    )
    # The English fallback the sidecar writes must not contradict the catalog.
    src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    assert "was not confirmed — " in src
    assert "Batch submit to {provider} failed" not in src
