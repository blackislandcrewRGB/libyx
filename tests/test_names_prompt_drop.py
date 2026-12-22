"""The bare NAMES list leaves the prompt on Latin-script targets.

MEASURED (session 203, D-244's outstanding experiment): *River of Salt*, EN→SV,
160 blocks, two arms differing only in `names`, two reps each — 0.205/0.205 with
the list, 0.231/0.231 without. The +0.026 is one entity of 39, `Halloway`,
which is not in the list, so removing the list cannot explain it. Of the 12
entities that ARE in the list, zero changed classification.

Two invariants matter more than the saving:
  * a NON-Latin target keeps the list — there it is the companion of the
    transliteration channel;
  * storage is never touched, or the series chain and the name-form top-up break.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.translator import prune_and_rank_glossary

TEXT = "Wallace walked to Marnock. Wallace saw Marnock again, and Ireland too. " * 5
JOBS_PY = Path(__file__).resolve().parents[1] / "app" / "jobs.py"


def _glossary():
    return {
        "names": ["Wallace", "Marnock", "Ireland"],
        "terms": [{"term": "Marnock", "description": "a place", "suggested_translation": ""}],
        "schema_version": "2.0",
    }


def test_latin_target_drops_the_names_list():
    out = prune_and_rank_glossary(_glossary(), TEXT, "Swedish")
    assert out["names"] == []
    assert out["terms"], "only the NAMES list goes — terms carry answers"


@pytest.mark.parametrize("language", ["Russian", "Japanese", "Arabic", "Korean"])
def test_non_latin_target_keeps_the_names_list(language):
    out = prune_and_rank_glossary(_glossary(), TEXT, language)
    assert set(out["names"]) == {"Wallace", "Marnock", "Ireland"}


def test_omitting_the_language_keeps_the_list():
    """The safe default, chosen deliberately: a caller that forgets loses 234
    tokens; the opposite default would silently strip the list from a Japanese
    run."""
    assert prune_and_rank_glossary(_glossary(), TEXT)["names"]


def test_the_stored_glossary_is_never_mutated():
    g = _glossary()
    prune_and_rank_glossary(g, TEXT, "Swedish")
    assert g["names"] == ["Wallace", "Marnock", "Ireland"], (
        "the caller's glossary was mutated — the series chain and the name-form "
        "top-up both read this back"
    )


def test_unreadable_book_still_drops_on_a_latin_target():
    """`_rank_glossary` returns the input object untouched when it cannot rank.
    The name drop does not depend on the source text, so it must still apply —
    and must still copy first."""
    g = _glossary()
    out = prune_and_rank_glossary(g, "", "Swedish")
    assert out["names"] == []
    assert g["names"] == ["Wallace", "Marnock", "Ireland"]


def test_no_names_key_is_survivable():
    assert prune_and_rank_glossary({"terms": []}, TEXT, "Swedish") == {"terms": []}


# ── the wiring ──────────────────────────────────────────────────────────────

def test_every_ranked_glossary_call_site_passes_the_language():
    """The ranking is called from four places in jobs.py. The parameter is
    positional and required, so a missed site raises — but a site that passes
    something ELSE for it would type-check and silently mis-gate, so pin the
    argument by name too.

    The call sites go through `_ranked_glossary_async` (the thread + phase-label
    wrapper, §5.1 of docs/LONG_SERIES_SCALE_INVESTIGATION.md). Matching the
    wrapper rather than `_ranked_glossary` is deliberate: a site that reverted to
    the bare synchronous call would block the event loop for the length of the
    scan, and this guard should notice that rather than pass.
    """
    src = JOBS_PY.read_text(encoding="utf-8")
    calls = re.findall(r"_ranked_glossary_async\((.*?)\)\s*,\s*name_policy", src, re.S)
    assert len(calls) == 4, f"expected 4 call sites, found {len(calls)}"
    for args in calls:
        assert args.rstrip().endswith("target_language"), (
            f"call site does not pass target_language last: {args!r}"
        )
    # No production site may invoke the synchronous function directly — without
    # this a FIFTH site could take the blocking path and the count above would
    # still read 4. The wrapper itself hands the function to `asyncio.to_thread`
    # as a reference (`_ranked_glossary,`), never in call form, so the expected
    # number of call-form matches outside the `def` is zero.
    assert re.findall(r"(?<!def )\b_ranked_glossary\(", src) == [], (
        "a call site invokes _ranked_glossary directly — that blocks the event "
        "loop for the length of the scan; go through _ranked_glossary_async"
    )
