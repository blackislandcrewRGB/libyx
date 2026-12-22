"""Whose prose is in the fixtures — the D-610 gate's third half (D-642).

The artefact gate reads a run's output. The source gate reads paths. Neither
can see third-party prose reproduced in a tracked file, and D-640 measured one:
a real magazine's article text in a doc and in a PDF fixture, with both gates
green.

**This gate is an inventory, not a classifier, and that is a measured
conclusion rather than a preference.** Four mechanical rules were tried first
[measured 2026-09-08]: any prose span ≥ 25 words gave 10 539 candidates in 799
files; excluding docstrings, i18n catalogues and UI copy gave 306 in 208; word
runs with no code punctuation gave 1 045 in 154; 8-word runs shared between a
`tests/` file and a `docs/` file gave 716 file pairs. None converged, and the
offence that started this is **thirteen words long** — indistinguishable by any
rule from a test's own assertion message.

So the gate finds every tracked file under `tests/` carrying a prose run of 40+
words — nine files, small enough for a person to read — and requires each to
declare where its words came from. It cannot tell; it makes somebody say.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from prose_provenance import (  # noqa: E402
    MIN_WORDS, PROVENANCE, VALID, _longest_run, check, scan)


def test_every_prose_bearing_fixture_declares_its_provenance() -> None:
    problems = check()
    assert problems == [], "\n".join(problems)


def test_no_file_is_declared_third_party() -> None:
    """The value exists so the inventory can record a known exposure without
    pretending it is gone. Nothing may sit there quietly."""
    bad = sorted(k for k, (kind, _why) in PROVENANCE.items()
                 if kind == "third-party")
    assert bad == [], f"third-party prose still tracked: {bad}"


@pytest.mark.parametrize("rel", sorted(PROVENANCE))
def test_each_claim_is_a_valid_kind_with_a_reason(rel: str) -> None:
    kind, why = PROVENANCE[rel]
    assert kind in VALID
    assert len(why) > 15, "a provenance claim without a reason is not a claim"


def test_the_magazine_prose_is_gone() -> None:
    """D-643. Named people out of a real magazine issue, and the headline
    fragments around them, were fixtures in four files and two documents.
    Grepped rather than reasoned about, because the point is absence."""
    out = subprocess.run(
        ["git", "-C", str(REPO), "grep", "-lI", "-e", "Burnham",
         "-e", "Karoline Leavitt", "-e", "This charming man",
         "-e", "Republican policies", "--", ".",
         # the decision log records what was removed, and this file has to
         # carry the search terms to search for them
         ":(exclude)docs/state/decisions.md",
         ":(exclude)docs/state/decisions-archive.md",
         ":(exclude)tests/test_prose_provenance.py"],
        capture_output=True, text=True, encoding="utf-8")
    assert out.stdout.strip() == "", (
        f"the magazine's text is back in: {out.stdout}")


@pytest.mark.parametrize("text,expected", [
    ("I went to the woods because I wished to live deliberately, to front only "
     "the essential facts of life, and see if I could not learn what it had to "
     "teach me, and not, when I came to die, discover that I had not lived at "
     "all.", True),
    ("assert result.articles[0].text.count('x') == 6", False),
    ("<html xmlns='http://www.w3.org/1999/xhtml'><body><p>x</p></body></html>", False),
])
def test_the_run_detector_separates_a_sentence_from_an_expression(
        text: str, expected: bool) -> None:
    """The one mechanical judgement the gate does make: code punctuation ends a
    prose run. Everything harder than that is delegated to the manifest."""
    assert (_longest_run(text) >= MIN_WORDS) is expected


def test_the_scan_still_finds_something() -> None:
    """A gate that has stopped seeing anything passes for the wrong reason. If
    this ever hits zero, the detector broke — it is not that the fixtures got
    shorter."""
    assert len(scan()) >= 5


def test_it_runs_as_a_script() -> None:
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "prose_provenance.py")],
        capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stdout
    assert "0 problem(s)" in out.stdout


def test_the_three_uncovered_categories_are_still_named_in_the_docstring():
    """The gate's holes are load-bearing documentation, not a footnote.

    D-642 named three: short quotations (the threshold is 40 words and the
    known offence is 13), `docs/` (every investigation quotes tool output and
    its own argument, and the candidate set does not converge), and prose
    outside `tests/` including prompt strings in `app/`. A future edit that
    widens the gate should delete the matching line here on purpose; one that
    quietly drops the paragraph turns three named holes back into three
    oversights.
    """
    import prose_provenance

    doc = (prose_provenance.__doc__ or "")
    uncovered = doc.split("## What it does not cover", 1)
    assert len(uncovered) == 2, (
        "the module docstring no longer states what the gate does not cover")
    body = uncovered[1]
    for phrase in ("Short quotations", "`docs/`", "outside `tests/`"):
        assert phrase in body, f"{phrase!r} is no longer named as uncovered"
    assert f"threshold is {MIN_WORDS}" in body or str(MIN_WORDS) in body, (
        "the short-quotation hole no longer states the threshold it leaves open")
