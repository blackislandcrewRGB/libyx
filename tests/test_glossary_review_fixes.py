"""Bug-hunt findings G1, G2 and G3 — the glossary review (part 5).

**G1** — the glossary phase was uncancellable. `build_glossary_fast` is not one
call but up to seven: Pass 1a, the candidate pass, name routing, the term pass
(itself one call per 130 k characters), two top-ups and the exclusion audit.
None of them read the cancel flag, and the translate job's first check is the
chapter loop — which runs after the whole phase. Measured over 40 real books:
a median of 4 and a maximum of 11 term-pass slices, so a cancel could pay for
roughly 15 calls with deep terms on.

**G2** — `dedupe_glossary_entries` shipped inside `_log_answer_normalisation`,
so it only ever cleaned a FRESH extraction. The backfill script migrated the
two normalisers either side of it in that same helper and skipped it, leaving
93 duplicate entries across 18 of the user's 74 books.

**G3** — `select_pass1a_samples` gave every chapter `max_chars // n` and never
redistributed what a short chapter left unspent, while its docstring claimed
the opposite. Over 34 real books above the cap a redistributing allocator
recovers a median 8 221 characters and a maximum of 55 731 — 37 % of the
sampling budget on the worst book.
"""

from __future__ import annotations

import asyncio
import inspect
from unittest.mock import AsyncMock, patch

import pytest

from app.glossary import (
    FastGlossary,
    build_glossary_fast,
    dedupe_glossary_entries,
    select_pass1a_samples,
)


# ── G1: every paid step honours the cancel flag ─────────────────────────


def _stop_after(n: int):
    """A should_stop that returns False n times, then True for ever."""
    calls = {"n": 0}

    async def _should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] > n

    return _should_stop, calls


def _run_fast(**kwargs):
    """Drive build_glossary_fast with every paid step stubbed and counted."""
    seen: list[str] = []

    async def _pass1a(*_a, **_kw):
        seen.append("pass1a")
        return FastGlossary(names=["Alice"], terms=[], idiomatic_phrases=[])

    async def _step(name):
        async def _f(*_a, **_kw):
            seen.append(name)
            return 0
        return _f

    with (
        patch("app.glossary._call_json_schema", side_effect=_pass1a),
        patch("app.glossary.classify_candidates",
              new=AsyncMock(side_effect=lambda *a, **k: seen.append("candidates"))),
        patch("app.glossary.top_up_name_renderings",
              new=AsyncMock(side_effect=lambda *a, **k: seen.append("name_topup") or 0)),
        patch("app.glossary.top_up_term_forms",
              new=AsyncMock(side_effect=lambda *a, **k: seen.append("term_topup") or 0)),
        patch("app.term_pass.run_term_pass",
              new=AsyncMock(side_effect=lambda *a, **k: seen.append("term_pass") or 0)),
    ):
        result = asyncio.run(build_glossary_fast(
            "book text", "test/model", "svenska",
            chapters=["chapter one", "chapter two"],
            deep_terms=True,
            **kwargs,
        ))
    return result, seen


def test_every_paid_step_runs_when_not_cancelled() -> None:
    """The baseline the cancel test is measured against."""
    _res, seen = _run_fast()
    assert seen == ["pass1a", "candidates", "term_pass",
                    "name_topup", "term_topup"]


def test_a_cancel_stops_the_chain_and_keeps_what_was_paid_for() -> None:
    """G1. Cancel lands right after Pass 1a: nothing downstream should be
    called, and the names Pass 1a already returned must survive — the caller
    gets a partial glossary, not an exception."""
    should_stop, _calls = _stop_after(0)
    result, seen = _run_fast(should_stop=should_stop)
    assert seen == ["pass1a"], f"kept spending after the cancel: {seen}"
    assert result.names == ["Alice"], "discarded what Pass 1a was paid for"


def test_a_cancel_partway_stops_at_the_next_step() -> None:
    """The flag is read between steps, so a cancel that lands during the
    candidate pass stops before the term pass — the widest fan-out."""
    should_stop, _calls = _stop_after(1)
    _res, seen = _run_fast(should_stop=should_stop)
    assert seen == ["pass1a", "candidates"]


def test_a_raising_should_stop_does_not_sink_the_extraction() -> None:
    """A broken flag must not cost the user the glossary they are paying for."""
    async def _boom() -> bool:
        raise RuntimeError("runner is gone")

    _res, seen = _run_fast(should_stop=_boom)
    assert seen == ["pass1a", "candidates", "term_pass",
                    "name_topup", "term_topup"]


def test_the_term_pass_checks_between_slices() -> None:
    """The reason G1 was worth fixing: this step is a loop of paid calls, a
    measured median of 4 and max of 11 over real books. A check only before
    the pass would still buy all eleven."""
    from app import term_pass

    src = inspect.getsource(term_pass.run_term_pass)
    body = src.split("for index in range", 1)[1]
    assert "should_stop" in body, (
        "run_term_pass checks the flag only outside its slice loop"
    )


@pytest.mark.parametrize("site", ["app/jobs.py", "cli/sidecar.py"])
def test_the_call_sites_pass_the_flag(site: str) -> None:
    """A flag no caller supplies is a flag that does nothing."""
    from pathlib import Path

    src = Path(site).read_text(encoding="utf-8")
    calls = src.count("await build_glossary_fast(")
    wired = src.count("should_stop=lambda: runner.is_cancelled(job_id)")
    assert calls and wired >= calls, (
        f"{site}: {calls} call(s) to build_glossary_fast, {wired} wired"
    )


# ── G2: the backfill migrates the deduper too ───────────────────────────


def test_the_backfill_runs_the_deduper() -> None:
    """It shipped in the same helper as the two normalisers the script already
    migrated, and was the one left behind — 93 duplicate entries across 18 of
    74 books were still on disk because of it."""
    from pathlib import Path

    src = Path("scripts/backfill_glossary_annotations.py").read_text(
        encoding="utf-8")
    assert "dedupe_glossary_entries" in src


def test_the_backfill_dedupes_after_stripping_annotations() -> None:
    """Order matters: stripping an editorial note can turn two entries into
    one key (`Zip (Charlie)` → `Zip`), so a deduper that ran first misses
    them. Same order `_log_answer_normalisation` uses."""
    from pathlib import Path

    src = Path("scripts/backfill_glossary_annotations.py").read_text(
        encoding="utf-8")
    body = src.split("def normalise", 1)[1]
    assert body.index("strip_entry_annotations") < body.index(
        "dedupe_glossary_entries")


def test_the_backfill_removes_a_real_duplicate() -> None:
    """End to end through the script's own `normalise`, on the shape the
    library actually carries: the same name returned twice."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "_backfill", Path("scripts/backfill_glossary_annotations.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    stored = {
        "names": ["Tomas Bergen", "Marnock", "tomas bergen"],
        "terms": [], "idiomatic_phrases": [], "name_renderings": [],
    }
    out, changed = mod.normalise(stored)
    assert out["names"] == ["Tomas Bergen", "Marnock"]
    assert changed.get("names (duplicate)") == 1


def test_dedupe_keeps_the_first_whole_entry() -> None:
    """D-235's rule, which the backfill inherits: first occurrence wins WHOLE.
    Filling a blank `suggested_translation` from a later copy looks free and
    silently flips polish's "(preserve exactly)" into "translate as X"."""
    from app.glossary import TermEntry

    class _R:
        names: list = []
        terms = [
            TermEntry(term="Increate", suggested_translation=None,
                      description="first"),
            TermEntry(term="increate", suggested_translation="Den Oskapade",
                      description="second"),
        ]
        name_renderings: list = []

    r = _R()
    removed = dedupe_glossary_entries(r)
    assert removed == {"terms": 1}
    assert len(r.terms) == 1
    assert r.terms[0].suggested_translation is None
    assert r.terms[0].description == "first"


# ── G3: the sampler spends its whole budget ─────────────────────────────


def _prose(marker: str, length: int) -> str:
    """A chapter `_is_prose_chapter` accepts: ≥500 chars, few digits."""
    body = f"{marker} " + "ord om saker och ting. " * 400
    return body[:max(length, 500)]


def test_short_chapters_hand_their_budget_back() -> None:
    """The core of G3. Two chapters at the prose floor and one long one: the
    flat `max_chars // n` capped all three at 1000 and sent 2 010 of a 3 000
    -char budget. The long chapter should now absorb what the short ones
    cannot use."""
    chapters = [_prose("A", 500), _prose("B", 500), _prose("C", 5000)]
    out = select_pass1a_samples(chapters, 3000)
    assert len(out) >= 2990, f"only spent {len(out)} of 3000"
    assert out.startswith("A ")
    assert "\n\nB " in out and "\n\nC " in out


def test_an_even_book_is_unchanged() -> None:
    """Redistribution must be a no-op when there is nothing to redistribute."""
    chapters = [_prose("A", 5000), _prose("B", 5000)]
    out = select_pass1a_samples(chapters, 2000)
    # Not exactly 2000: each slice is `.strip()`ped, so a cut landing on a
    # space loses a character. Long-standing, cosmetic, unrelated to G3.
    assert 1998 <= len(out) <= 2000
    assert out.startswith("A ")
    assert "\n\nB " in out[995:1010]


def test_a_book_under_the_cap_is_returned_whole() -> None:
    a, b = _prose("A", 600), _prose("B", 600)
    assert select_pass1a_samples([a, b], 100_000) == f"{a}\n\n{b}"


def test_every_chapter_is_still_represented() -> None:
    """The point of the sampler is spread — names that appear only late must
    reach the extraction. Redistribution must not starve the tail."""
    chapters = [f"chapter{i} " + "x" * 400 for i in range(20)]
    out = select_pass1a_samples(chapters, 4000)
    for i in range(20):
        assert f"chapter{i} " in out, f"chapter {i} fell out of the sample"


def test_more_chapters_than_characters_still_returns_something() -> None:
    """A degenerate budget used to round the per-chapter share to zero and
    sample the book as the empty string — in the old code too."""
    assert select_pass1a_samples(["abc"] * 50, 10)
    assert select_pass1a_samples([], 100) == ""
    assert select_pass1a_samples(["abc"] * 5, 0) == ""


def test_the_result_never_exceeds_the_cap() -> None:
    for cap in (1, 7, 100, 999):
        chapters = ["a" * 3, "b" * 250, "c" * 17, "d" * 900]
        assert len(select_pass1a_samples(chapters, cap)) <= cap
