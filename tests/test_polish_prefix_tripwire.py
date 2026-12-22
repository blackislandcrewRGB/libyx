"""Prompt-cache prefix stability is checked in production, not only in dev.

The polish stable prefix must be byte-identical across every call in a book
run — that is what makes Anthropic's prompt cache engage. When it drifts the
provider silently stops caching: no error, no warning, just full input price
on every call instead of ~10%. Nothing else in the codebase enforces this;
the split between stable prefix and dynamic suffix is maintained by
discipline and comments alone.

The check existed but was gated on LIBYX_CACHE_DEBUG=1 and only ran on the
tuple return path, so production was unwatched and the no-source/no-critic
path was unwatched even in dev.

These tests pin the three properties that make it safe to leave on:
  1. it never fires on a stable prefix,
  2. it does NOT raise in production — a cost diagnostic must not fail a
     paid job — but does raise under LIBYX_CACHE_DEBUG=1 for dev/tests,
  3. it reports once, not once per chapter.
"""

from __future__ import annotations

import pytest

from app import polish_prompts
from app.polish_prompts import build_polish_system_prompt


@pytest.fixture(autouse=True)
def _reset_tripwire_state(monkeypatch):
    """The check keys off module-level state; isolate it per test."""
    monkeypatch.setattr(polish_prompts, "_PREFIX_HASH_FIRST", None)
    monkeypatch.setattr(polish_prompts, "_PREFIX_DRIFT_REPORTED", False)
    monkeypatch.delenv("LIBYX_CACHE_DEBUG", raising=False)
    monkeypatch.delenv("EPYX_CACHE_DEBUG", raising=False)
    yield


def _build(custom: str = "", source: str | None = None):
    return build_polish_system_prompt(
        target_language="Swedish",
        intensity="standard",
        glossary=None,
        custom_instructions=custom,
        source_context=source,
    )


def test_stable_prefix_never_fires(caplog):
    """The normal case: same inputs every chapter, nothing logged."""
    for _ in range(5):
        _build(custom="Keep the register formal.", source="Chapter source text.")
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_drift_is_reported_but_does_not_raise(caplog):
    """A drifting prefix must not fail the job.

    The run is still correct — just more expensive — so this logs and
    continues. Raising here would turn a cost regression into a failed
    translation the user already paid for.
    """
    _build(custom="First instruction.", source="src")
    with caplog.at_level("ERROR"):
        _build(custom="DIFFERENT instruction.", source="src")

    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert "stable_prefix hash changed" in errors[0].message


def test_drift_reported_once_not_per_chapter(caplog):
    """A noisy alarm is an alarm someone switches off.

    Without the latch a book-long drift logs one identical line per chapter.
    """
    _build(custom="First.", source="src")
    with caplog.at_level("ERROR"):
        for i in range(10):
            _build(custom=f"Drifting {i}.", source="src")

    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1


def test_drift_raises_under_cache_debug(monkeypatch):
    """Dev and tests still want the hard stop."""
    monkeypatch.setenv("LIBYX_CACHE_DEBUG", "1")
    _build(custom="First.", source="src")
    with pytest.raises(AssertionError, match="stable_prefix hash changed"):
        _build(custom="Second.", source="src")


def test_str_return_path_is_checked(caplog):
    """The previously-unwatched path.

    With no source context and no critic feedback the builder returns a bare
    str, and that return bypassed the check entirely — so a polish run
    without source-aware context was never watched at all, in any mode.
    """
    first = _build(custom="First.", source=None)
    assert isinstance(first, str), "this test must exercise the str path"

    with caplog.at_level("ERROR"):
        second = _build(custom="Second.", source=None)
    assert isinstance(second, str)

    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1, "the str path must be watched too"
