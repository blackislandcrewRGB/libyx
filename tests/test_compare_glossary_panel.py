"""The glossary-adherence panel in Compare versions.

Two halves, because the feature has two ways to break.

**Behaviour** (`test_scoring_*`): the matcher and the four filters, exercised by
running the SHIPPED `src/compare-glossary.ts` under Node. Source inspection
cannot tell whether a stem rule works; only running it can. The module is
deliberately DOM-free so this is possible at all — the viewer owns turning
chapters into aligned blocks, this owns what the blocks mean.

**Wiring** (`test_wiring_*`): the panel is only as good as its inputs, and every
one of the four filters is enforced at a different layer. Three of them live in
`main.ts` (chapter scoping, the call from `compareApplyPairing`, per-book reset)
and cannot be seen from the module.

WHY THE FILTERS ARE PINNED AT ALL: `app/glossary_check.py` is the same idea
without them and is gated off by default (`app/jobs.py:1914`) because it produced
~4 false positives per chapter. The filters are the difference, each measured
over a 52-book library — see docs/GLOSSARY_ADHERENCE_IN_COMPARE_INVESTIGATION.md.
Dropping one silently turns this feature back into that one.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODULE = REPO / "src/compare-glossary.ts"
# Imported by absolute path below. node's ESM loader reads a bare Windows
# path as a URL scheme ("C:" -> ERR_UNSUPPORTED_ESM_URL_SCHEME) and refuses
# it; a file:// URL is the one specifier form both platforms accept.
MODULE_URL = MODULE.as_uri()


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _module() -> str:
    return MODULE.read_text(encoding="utf-8")


def _html() -> str:
    return (REPO / "index.html").read_text(encoding="utf-8")


def _en() -> dict:
    return json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


# ── Behaviour: run the shipped module ───────────────────────────────────────

_node = shutil.which("node")
_needs_node = pytest.mark.skipif(_node is None, reason="node not on PATH")


def _score(glossary: dict, pairs: list[tuple[str, str]], *,
           prompt: str | None = None, same_lang: bool = False) -> dict:
    """Run scoreGlossary over `pairs` and return the report as plain data.

    Every pair is its own chapter, so the `chapters` column is exercised too.
    """
    payload = {
        "glossary": glossary,
        "prompt": prompt,
        "leftLower": [a.lower() for a, _ in pairs],
        "rightLower": [b.lower() for _, b in pairs],
        "chapterOf": list(range(len(pairs))),
        "blockOf": [0] * len(pairs),
        "chaptersScored": len(pairs),
        "chaptersSkipped": 0,
    }
    script = textwrap.dedent(f"""
        import {{ readFileSync }} from "node:fs";
        import {{ glossProbes, scoreGlossary }} from {json.dumps(MODULE_URL)};
        const d = JSON.parse(readFileSync(0, "utf-8"));
        const rep = scoreGlossary(d, glossProbes(d.glossary, d.prompt ?? null),
                                  {str(same_lang).lower()});
        console.log(JSON.stringify({{
          flagged: rep.flagged, untold: rep.untold, imperfect: rep.imperfect,
          notEnough: rep.notEnough, steady: rep.steady,
          consistencySum: rep.consistencySum,
          hits: rep.hits, total: rep.total,
          rows: rep.rows.map((r) => ({{
            source: r.probe.source, target: r.probe.target, kind: r.probe.kind,
            hits: r.hits, total: r.total, chapters: r.chapters,
            told: r.probe.told, consistency: r.consistency,
            ownWord: r.ownWord, drift: r.drift,
          }})),
        }}));
    """)
    proc = subprocess.run(
        [_node, "--experimental-strip-types", "--input-type=module", "--eval", script],
        input=json.dumps(payload), capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _ranges(hay: str, form: str) -> list[list[int]]:
    """Run the shipped glossFormRanges and return the spans it marks."""
    script = textwrap.dedent(f"""
        import {{ readFileSync }} from "node:fs";
        import {{ glossFormRanges }} from {json.dumps(MODULE_URL)};
        const d = JSON.parse(readFileSync(0, "utf-8"));
        console.log(JSON.stringify(glossFormRanges(d.hay, d.form)));
    """)
    proc = subprocess.run(
        [_node, "--experimental-strip-types", "--input-type=module", "--eval", script],
        input=json.dumps({"hay": hay, "form": form}),
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _census(glossary: dict) -> dict:
    script = textwrap.dedent(f"""
        import {{ readFileSync }} from "node:fs";
        import {{ glossCensus, glossProbes }} from {json.dumps(MODULE_URL)};
        const g = JSON.parse(readFileSync(0, "utf-8"));
        console.log(JSON.stringify({{
          ...glossCensus(g), probes: glossProbes(g, null).length,
        }}));
    """)
    proc = subprocess.run(
        [_node, "--experimental-strip-types", "--input-type=module", "--eval", script],
        input=json.dumps(glossary), capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _terms(*pairs: tuple[str, str]) -> dict:
    return {"terms": [{"term": s, "suggested_translation": t} for s, t in pairs]}


_SIX = 6   # one over GLOSS_MIN_BLOCKS, so a probe scores at all


@_needs_node
def test_scoring_counts_the_paragraphs_that_carry_the_target_form():
    """The base case, and the unit: paragraphs, not word instances."""
    pairs = [("Shadowthrone rose.", "Skuggtronet reste sig.")] * _SIX
    rep = _score(_terms(("Shadowthrone", "Skuggtronet")), pairs)
    assert len(rep["rows"]) == 1
    row = rep["rows"][0]
    assert (row["hits"], row["total"], row["chapters"]) == (_SIX, _SIX, _SIX)
    assert rep["flagged"] == 0


@_needs_node
def test_scoring_matches_suffix_inflection_but_not_a_different_word():
    """Swedish inflects by suffix, so `Brobrännarna` must satisfy
    `Brobrännare` — cause (C) of the old check's false positives. A genuinely
    different word must still miss, or the rule would match everything."""
    good = [("The Bridgeburners came.", "Brobrännarna kom.")] * _SIX
    assert _score(_terms(("Bridgeburners", "Brobrännare")), good)["rows"][0]["hits"] == _SIX

    bad = [("The Crimson Guard came.", "Scharlakansgardet kom.")] * _SIX
    row = _score(_terms(("Crimson Guard", "Det karmosinröda gardet")), bad)["rows"][0]
    assert row["hits"] == 0 and row["total"] == _SIX


@_needs_node
def test_scoring_is_word_order_independent_across_the_target_form():
    """A multi-word term the target language reorders is the same term. Demanding
    the whole string in sequence is exactly cause (C)."""
    pairs = [("the Deck of Dragons", "kortleken över drakar")] * _SIX
    assert _score(_terms(("Deck of Dragons", "drakarnas kortlek")), pairs)["rows"][0]["hits"] == _SIX


@_needs_node
def test_scoring_gates_on_a_whole_word_in_the_source():
    """`ash` must not fire on `crash`: a substring gate would invent occurrences
    in paragraphs that never mention the term."""
    pairs = [("The car crashed.", "Bilen kraschade.")] * _SIX
    assert _score(_terms(("ash", "aska")), pairs)["rows"] == []


@_needs_node
def test_scoring_handles_non_ascii_word_boundaries():
    """`\\b` in JS is ASCII-only, so `\\bCandrakīrti\\b` does not mean what it
    reads as — the boundary after `ī` is not where a regex would put it. The
    module hand-rolls the check for that reason; this fails if it goes back."""
    pairs = [("Candrakīrti argued.", "Månkännaren hävdade.")] * _SIX
    rep = _score(_terms(("Candrakīrti", "Månkännaren")), pairs)
    assert rep["rows"], "the source gate never found a name with a macron"
    assert (rep["rows"][0]["total"], rep["rows"][0]["hits"]) == (_SIX, _SIX)


# ── The four filters ────────────────────────────────────────────────────────

@_needs_node
def test_filter1_a_bare_name_is_never_scored():
    """FP cause (A): names the target language localises. A bare `names` entry
    also carries no target form, so there is nothing to score against."""
    gl = {"names": ["India", "Socrates"], "terms": []}
    pairs = [("India and Socrates", "Indien och Sokrates")] * _SIX
    assert _score(gl, pairs)["rows"] == []


@_needs_node
def test_filter1_name_renderings_ARE_scored():
    """The other half of filter 1: `name_renderings` carries a real target form,
    is the same source→target shape, and on the reference book supplies its
    heaviest row (Adjunct → Adjunkt, 297/297)."""
    gl = {"name_renderings": [
        {"source": "Toc the Younger", "target_rendering": "Toc den yngre"}]}
    pairs = [("Toc the Younger left.", "Toc den yngre gick.")] * _SIX
    rep = _score(gl, pairs)
    assert len(rep["rows"]) == 1
    assert rep["rows"][0]["kind"] == "name"
    assert rep["rows"][0]["hits"] == _SIX


@_needs_node
def test_filter1_idiomatic_phrases_ARE_scored():
    """Third scoreable source, added after measurement (89.3% over 90 entries
    library-wide, level with terms). Held back at first because the old check
    calls idioms its most false-positive-prone class — but that check matched the
    phrase literally in the target, which is the part that failed. Leaving them
    out meant a book with 15 phrases silently checked none of them."""
    gl = {"idiomatic_phrases": [
        {"phrase": "white lies", "suggested_translation": "vita lögner"}]}
    pairs = [("He told white lies.", "Han sa vita lögner.")] * _SIX
    rep = _score(gl, pairs)
    assert len(rep["rows"]) == 1
    assert rep["rows"][0]["kind"] == "phrase"
    assert rep["rows"][0]["hits"] == _SIX


@_needs_node
def test_filter2_preserve_exactly_entries_are_dropped():
    """FP cause (B). An entry whose target equals its source demands the source
    word inside the target text; measured at 99.8% library-wide, it cannot fail
    and only dilutes the rate."""
    pairs = [("The cogito again.", "Cogito igen.")] * _SIX
    assert _score(_terms(("cogito", "cogito")), pairs)["rows"] == []
    assert _score(_terms(("cogito", "COGITO")), pairs)["rows"] == [], \
        "case-only difference is still preserve-exactly"


@_needs_node
def test_filter4_an_entry_below_the_floor_is_not_scored():
    """Under five paragraphs a percentage overstates what was seen."""
    few = [("Shadowthrone rose.", "Något annat.")] * 4
    assert _score(_terms(("Shadowthrone", "Skuggtronet")), few)["rows"] == []
    enough = [("Shadowthrone rose.", "Något annat.")] * 5
    assert len(_score(_terms(("Shadowthrone", "Skuggtronet")), enough)["rows"]) == 1


# ── Accounting for the entries that never make the table ────────────────────
#
# The user-visible defect this prevents: a book whose editor shows 91 names,
# 92 terms and 15 phrases announced "all 10 entries", a true sentence about a
# number nothing on screen explained.

@_needs_node
def test_every_probe_is_either_a_row_or_counted_as_too_rare():
    """The invariant the accounting line rests on. If a probe can vanish without
    landing in either bucket, the panel's arithmetic silently stops adding up."""
    gl = _terms(("alpha", "aaaa"), ("beta", "bbbb"), ("gamma", "cccc"))
    pairs = ([("alpha beta", "aaaa bbbb")] * _SIX      # both score
             + [("gamma", "cccc")] * 2)                # too rare
    rep = _score(gl, pairs)
    assert len(rep["rows"]) == 2 and rep["notEnough"] == 1


@_needs_node
def test_an_entry_absent_from_the_book_counts_as_too_rare_not_as_missing():
    """Zero occurrences is "fewer than five", not a separate silent case — a
    glossary term the book never uses must still be accounted for."""
    gl = _terms(("alpha", "aaaa"), ("nowhere", "zzzz"))
    rep = _score(gl, [("alpha only", "aaaa bara")] * _SIX)
    assert len(rep["rows"]) == 1 and rep["notEnough"] == 1


@_needs_node
def test_census_counts_the_entries_that_carry_no_target_form():
    """The two buckets that never even become probes."""
    gl = {
        "names": ["Pris", "Maury", "Toc the Younger"],
        "name_renderings": [
            {"source": "Toc the Younger", "target_rendering": "Toc den yngre"}],
        "terms": [
            {"term": "simulacrum", "suggested_translation": "simulakrum"},
            {"term": "cogito", "suggested_translation": "cogito"},
            {"term": "persona"},
        ],
        "idiomatic_phrases": [
            {"phrase": "white lies", "suggested_translation": "vita lögner"}],
    }
    c = _census(gl)
    # Pris and Maury; Toc the Younger has a rendering, so it IS checkable.
    assert c["bareNames"] == 2
    # cogito (target repeats source) and persona (no target at all) say the same
    # thing: keep this word.
    assert c["preserveExactly"] == 2
    # simulacrum + Toc the Younger + white lies
    assert c["probes"] == 3


# ── The headline count ──────────────────────────────────────────────────────

@_needs_node
def test_a_near_perfect_entry_is_not_a_headline_flag():
    """68 of 69 is not a finding. Counting every imperfect row instead put 33 of
    Orchards of the Moon's 108 entries in the sentence; at the flag threshold the
    reference library gives a median of one flag per flagged book."""
    pairs = ([("The Coin turned.", "Myntet vände.")] * 9
             + [("The Coin turned.", "Slanten vände.")])
    rep = _score(_terms(("Coin", "Myntet")), pairs)
    assert rep["rows"][0]["hits"] == 9 and rep["rows"][0]["total"] == 10
    assert rep["flagged"] == 0, "9/10 must not be a headline flag"
    assert rep["imperfect"] == 1, "...but it must still be counted somewhere"


@_needs_node
def test_a_mostly_overridden_entry_is_a_headline_flag():
    pairs = ([("homicide unit", "mordroteln")] * 9
             + [("homicide unit", "dödande enhet")])
    rep = _score(_terms(("homicide", "dödande")), pairs)
    assert rep["flagged"] == 1 and rep["imperfect"] == 0


@_needs_node
def test_an_entry_the_prompt_never_carried_is_counted_apart():
    """A withheld entry is a disagreement with the LIST, not with the model.
    Blaming a model for an entry it never saw is the specific wrongness this
    separation exists to prevent."""
    pairs = [("homicide unit", "mordroteln")] * _SIX
    rep = _score(_terms(("homicide", "dödande")), pairs,
                 prompt="terms:\n  murder → mord\n")
    assert rep["rows"][0]["told"] is False
    assert rep["untold"] == 1 and rep["flagged"] == 0


@_needs_node
def test_told_is_null_when_no_prompt_was_recorded():
    """Absent is not the same as withheld — 30 of 58 translated books have no
    recorded prompt, and reporting them as "never sent" would be a fabrication."""
    pairs = [("homicide unit", "mordroteln")] * _SIX
    rep = _score(_terms(("homicide", "dödande")), pairs, prompt=None)
    assert rep["rows"][0]["told"] is None
    assert rep["untold"] == 0 and rep["flagged"] == 1


@_needs_node
def test_told_needs_a_whole_word_not_a_substring():
    """`Now` occurs inside `know` in any prompt ever written. A false "the model
    was told" removes the one marker that explains a low score."""
    pairs = [("Now, listen.", "Nu, lyssna.")] * _SIX
    rep = _score(_terms(("Now", "Nuet")), pairs, prompt="you already know this")
    assert rep["rows"][0]["told"] is False


@_needs_node
def test_rows_are_sorted_worst_first():
    """The table is read top-down and the flag list is short by design."""
    gl = _terms(("alpha", "aaaa"), ("beta", "bbbb"))
    pairs = ([("alpha beta", "aaaa bbbb")] * _SIX
             + [("alpha beta", "aaaa zzzz")] * _SIX)
    rows = _score(gl, pairs)["rows"]
    assert rows[0]["source"] == "beta" and rows[1]["source"] == "alpha"


# ── The same-language direction ─────────────────────────────────────────────

@_needs_node
def test_polish_direction_gates_on_the_form_the_translation_used():
    """Translation⇄polished asks a different question: of the paragraphs where
    the translation had used the glossary's word, how many still do? It never
    touches the source, which is why it has no "the term is also an ordinary
    word" failure mode."""
    pairs = ([("Detektiverna kom.", "Detektiverna kom.")] * 5
             + [("Detektiverna kom.", "Utredarna kom.")] * 5)
    rep = _score(_terms(("detectives", "detektiver")), pairs, same_lang=True)
    row = rep["rows"][0]
    assert (row["hits"], row["total"]) == (5, 10)


@_needs_node
def test_polish_direction_ignores_paragraphs_the_translation_never_had_it_in():
    """The denominator is what the translation put there, not what the source
    said — a paragraph polish was never given the term in cannot lose it."""
    pairs = ([("Detektiverna kom.", "Detektiverna kom.")] * _SIX
             + [("Poliserna kom.", "Poliserna kom.")] * 20)
    rep = _score(_terms(("detectives", "detektiver")), pairs, same_lang=True)
    assert rep["rows"][0]["total"] == _SIX


# ── Consistency: the question adherence cannot answer ───────────────────────
#
# `The Crimson Guard` scores 0/24 against the suggested `Det karmosinröda
# gardet` while reading `Scharlakansgardet` in 92% of those paragraphs. That is
# a correct, perfectly steady rendering, and adherence alone calls it a total
# failure — which is exactly backwards about which artifact needs fixing.

# A book, so the entry under test is a minority of it. Not decoration: the
# rendering is found by LIFT against the book's own background, so a fixture
# where the entry covers every paragraph gives its own word a background
# frequency of 1.0 and no lift at all. Real books are nothing like that — the
# heaviest entry in the reference library is in 5.6% of paragraphs — but the
# limit is real and worth stating: an entry occupying most of a book cannot have
# its rendering detected this way.
_FILLER = [("nothing to see", f"ingenting att se {i}") for i in range(40)]


@_needs_node
def test_an_entry_the_book_overrides_steadily_reads_as_steady():
    """Adherence 0, consistency 1. The distinguishing case for the whole idea."""
    pairs = [("the Crimson Guard rode", f"Scharlakansgardet red {i}")
             for i in range(10)] + _FILLER
    rep = _score(_terms(("Crimson Guard", "Det karmosinröda gardet")), pairs)
    row = next(r for r in rep["rows"] if r["source"] == "Crimson Guard")
    assert row["hits"] == 0
    assert row["consistency"] == 1.0
    assert rep["steady"] == 1, "a steady override must be separable from drift"


@_needs_node
def test_an_entry_the_book_renders_every_which_way_is_not_steady():
    """The other half: no glossary form AND no word of its own."""
    words = ["alfaord", "betaord", "gammaord", "deltaord", "epsilonord",
             "zetaord", "etaord", "thetaord", "jotaord", "kappaord"]
    pairs = [("the Crimson Guard rode", f"{w} red") for w in words] + _FILLER
    rep = _score(_terms(("Crimson Guard", "Det karmosinröda gardet")), pairs)
    row = next(r for r in rep["rows"] if r["source"] == "Crimson Guard")
    assert row["hits"] == 0
    assert row["consistency"] <= 0.2
    assert rep["steady"] == 0


@_needs_node
def test_consistency_never_reads_below_adherence():
    """The glossary's own form is one of the candidates, so an entry followed
    everywhere is by definition rendered the same way everywhere. A consistency
    below adherence would mean the two measures disagree about the same text."""
    pairs = [("simulacrum here", f"simulakrum här {i}") for i in range(8)] + _FILLER
    row = next(r for r in _score(_terms(("simulacrum", "simulakrum")), pairs)["rows"]
               if r["source"] == "simulacrum")
    assert row["hits"] == 8 and row["consistency"] == 1.0


@_needs_node
def test_an_ordinary_word_does_not_count_as_a_rendering():
    """Lift against the book's own background is what keeps a common word from
    posing as the entry's rendering — no hand-built stopword list would be
    trustworthy across 40 target languages. Here `sedan` is everywhere in the
    book, so it must not make a wandering entry look steady."""
    filler = [("nothing here", f"sedan hände något {i}") for i in range(40)]
    probe = [("the Crimson Guard rode", f"sedan {w}ord red")
             for w in ["alfa", "beta", "gamma", "delta", "epsi", "zeta"]]
    rep = _score(_terms(("Crimson Guard", "Det karmosinröda gardet")),
                 probe + filler)
    row = next(r for r in rep["rows"] if r["source"] == "Crimson Guard")
    assert row["consistency"] <= 0.2, \
        "a word common to the whole book was counted as this entry's rendering"


@_needs_node
def test_the_book_level_rate_is_weighted_by_paragraphs_not_by_entry():
    """A five-paragraph entry must not count as much as a fifty-paragraph one.

    The per-entry mean is what made the earlier attempt at a book grade useless:
    it reads 100% on any book whose only two scoreable entries happen to be
    clean, which measures the sample rather than the translation."""
    heavy = [("simulacrum here", f"simulakrum här {i}") for i in range(50)]
    light = [("the Crimson Guard rode", f"nagot annat {i}") for i in range(5)]
    rep = _score(_terms(("simulacrum", "simulakrum"),
                        ("Crimson Guard", "Det karmosinröda gardet")),
                 heavy + light + _FILLER)
    assert rep["total"] == 55 and rep["hits"] == 50
    # Per-entry mean would be 50%; weighted by paragraphs it is 50/55.
    assert abs(rep["hits"] / rep["total"] - 50 / 55) < 1e-9
    # Consistency is weighted the same way, and cannot read below adherence.
    weighted = rep["consistencySum"] / rep["total"]
    assert weighted >= rep["hits"] / rep["total"] - 1e-9


@_needs_node
def test_background_frequency_counts_blocks_not_repetitions():
    """A word repeated inside one paragraph is still ONE paragraph's worth of
    evidence. Counting repetitions instead doubles the background, halves the
    lift, and the entry's own rendering stops clearing the bar — a steady
    override would silently read as drift.

    Sized so the two ways of counting land on opposite sides: per block the lift
    is 7.5, per occurrence 3.75, against a bar of 5. The target paragraph holds
    NOTHING but the repeated rendering — an earlier draft said "Scharlakansgardet
    mötte Scharlakansgardet" and passed under the mutation anyway, because
    `mötte` was a second distinctive token that cleared the bar on its own."""
    probe = [("the Crimson Guard rode", "Scharlakansgardet Scharlakansgardet")] * 8
    filler = [("nothing", f"ingenting alls {i}") for i in range(52)]
    row = next(r for r in _score(_terms(("Crimson Guard", "Det karmosinröda gardet")),
                                 probe + filler)["rows"]
               if r["source"] == "Crimson Guard")
    assert row["consistency"] == 1.0, \
        "repetition inside a paragraph was counted as extra background evidence"


# ── Column scroll sync ──────────────────────────────────────────────────────

def _geom(script_body: str) -> object:
    script = textwrap.dedent(f"""
        import {{ glossRowAt, glossSyncTarget, glossCentreOn }} from {json.dumps(MODULE_URL)};
        {script_body}
    """)
    proc = subprocess.run(
        [_node, "--experimental-strip-types", "--input-type=module", "--eval", script],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@_needs_node
def test_scroll_sync_keeps_the_same_paragraph_at_the_top_of_both_columns():
    """The reported symptom: the two texts sat a paragraph apart.

    Ratio sync (`from.scrollTop / fromMax * toMax`) agrees only at the very top
    and the very bottom. This case is its BEST one — the two columns have
    identical total heights — and it still drifts, because the paragraphs are
    anti-correlated: long on the left where they are short on the right, which
    is what translation does. Block-anchored must not drift at all."""
    body = """
      const n = 40, out = [];
      const lt = [], rt = [];
      let a = 0, b = 0;
      for (let i = 0; i < n; i++) {
        lt.push(a); rt.push(b);
        a += i % 2 === 0 ? 200 : 20;
        b += i % 2 === 0 ? 20 : 200;
      }
      const lEnd = a, rEnd = b;              // identical totals
      const view = 400;
      let ratioWorst = 0, blockWorst = 0;
      for (let p = 1; p < 20; p++) {
        const y = (p / 20) * (lEnd - view);
        const iL = glossRowAt(lt, y);
        const iRatio = glossRowAt(rt, (y / (lEnd - view)) * (rEnd - view));
        const iBlock = glossRowAt(rt, glossSyncTarget(lt, rt, y, lEnd, rEnd));
        ratioWorst = Math.max(ratioWorst, Math.abs(iRatio - iL));
        blockWorst = Math.max(blockWorst, Math.abs(iBlock - iL));
      }
      console.log(JSON.stringify({ ratioWorst, blockWorst, sameTotals: lEnd === rEnd }));
    """
    r = _geom(body)
    assert r["sameTotals"], "the fixture must be ratio sync's best case"
    assert r["ratioWorst"] >= 1, "fixture no longer reproduces the drift it was built for"
    assert r["blockWorst"] == 0, "block-anchored sync drifted — the reported bug is back"


@_needs_node
def test_scroll_sync_is_continuous_within_a_paragraph():
    """Snapping to the row's top instead of interpolating would make a slow
    scroll jump from paragraph to paragraph."""
    body = """
      const lt = [0, 100, 200], rt = [0, 500, 600];
      const mid = glossSyncTarget(lt, rt, 50, 300, 700);
      const start = glossSyncTarget(lt, rt, 0, 300, 700);
      console.log(JSON.stringify({ start, mid }));
    """
    r = _geom(body)
    assert r["start"] == 0
    assert r["mid"] == 250, "half-way down a row must land half-way down its twin"


@_needs_node
def test_centring_a_row_clamps_at_the_top_of_the_column():
    """The first paragraph cannot be centred; asking for it must not produce a
    negative scrollTop (which silently becomes 0 and desyncs the pair)."""
    body = """
      const tops = [0, 100, 200];
      console.log(JSON.stringify({
        // Row 0 with a 400px viewport: centring would need a negative offset.
        first: glossCentreOn(tops, 0, 300, 400),
        // Row 2 with a 120px viewport: 200 - (120-100)/2 = 190.
        late: glossCentreOn(tops, 2, 300, 120),
      }));
    """
    r = _geom(body)
    assert r["first"] == 0
    assert r["late"] == 190


def test_wiring_the_jump_places_both_columns_itself():
    """Two scrollIntoView calls fire two scroll events, so the sync handler
    repositions whichever column was placed first and the pair settles wherever
    the ratio said. That is how the jump used to land the texts a paragraph
    apart, and it is why the jump sets both scrollTops under a lock."""
    # The jump moved into `compareJumpToBlock`, shared with the search-hit jump —
    # which had the same defect and had never been fixed. The property under test
    # is unchanged; only where it lives is.
    body = _ts().split("function compareJumpToBlock(", 1)[1].split("\nfunction ", 1)[0]
    assert "compareScrollToBlock(block)" in body
    caller = _ts().split("function compareGlossJump(", 1)[1].split("\nfunction ", 1)[0]
    assert "compareJumpToBlock(" in caller
    # Comments stripped first: the comment here NAMES the call it warns against,
    # so the raw text would fail on its own explanation.
    code = re.sub(r"//.*", "", body + caller)
    assert "scrollIntoView" not in code, "back to scrollIntoView — it fights the sync handler"
    place = _ts().split("function compareScrollToBlock(", 1)[1].split("\nfunction ", 1)[0]
    assert "compareScrollLock = true" in place, "the jump must suppress the sync handler"


def test_wiring_geometry_is_remeasured_when_the_columns_change():
    """Stale tops point at the previous chapter's paragraphs."""
    src = _ts()
    render = src.split("function compareRenderChapter(", 1)[1].split("\nfunction ", 1)[0]
    assert "compareMeasureGeom()" in render, "a new chapter renders against stale geometry"
    assert "compareGeom = null" in render, \
        "a chapter with only one side must clear the pairing, not keep the old one"
    opened = src.split("async function openCompareDialog(", 1)[1].split("\nfunction ", 1)[0]
    assert 'addEventListener("resize"' in opened, \
        "a width change re-wraps every paragraph and invalidates every measured top"


# ── Wiring: the parts the module cannot see ─────────────────────────────────

def test_wiring_filter3_scopes_to_chapters_the_run_translated():
    """FP cause the module cannot enforce: apparatus the run passed through
    untranslated. Without this The Reckoning reads 45% adherence and 55% "kept the
    English"; with it, 100% and 0% — the whole difference was an inline TOC.
    Same population compareRenderCrossSummary already scopes to."""
    src = _ts()
    body = src.split("function compareGlossBlocks(", 1)[1].split("\nfunction ", 1)[0]
    assert 'ch.state !== "translated" && ch.state !== "gaps"' in body, \
        "the chapter-state gate is gone — the panel now scores untranslated apparatus"
    assert "L.length !== R.length" in body, \
        "unaligned chapters must be skipped, as the columns skip them"


def test_wiring_the_panel_is_rendered_for_every_pairing():
    body = _ts().split("function compareApplyPairing(", 1)[1].split("\nfunction ", 1)[0]
    # Via the bar, which is the one entry point that redraws every chip: the
    # panel became the glossary CHIP's drawer, and the chip is drawn with the
    # others (compareAppendSharedChips).
    assert "compareRenderQualityBar()" in body
    shared = _ts().split("function compareAppendSharedChips(", 1)[1].split("\n}", 1)[0]
    assert "compareRenderGlossaryPanel()" in shared


def test_wiring_per_book_state_is_cleared_on_open():
    """A stale glossary or a cached report from the previous book would score one
    book's text against another book's list."""
    body = _ts().split("async function openCompareDialog(", 1)[1].split("\nfunction ", 1)[0]
    for reset in ("compareGlossaryDoc = null",
                  "compareGlossPromptText = null",
                  "compareGlossPolishPromptText = null",
                  "compareGlossReports.clear()"):
        assert reset in body, f"{reset} missing — reports leak between books"


def test_wiring_uses_existing_commands_only():
    """The whole feature is three plain file reads. A new sidecar spawn or a
    model call here would be a cost the panel has no business incurring."""
    body = _ts().split("async function compareLoadGlossary(", 1)[1].split("\nfunction ", 1)[0]
    assert 'invoke<string>("get_glossary"' in body
    assert '"get_translate_prompt"' in body and '"get_polish_prompt"' in body
    rust = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    for cmd in ("async fn get_glossary(", "async fn get_translate_prompt(",
                "async fn get_polish_prompt("):
        assert cmd in rust, f"{cmd} is gone — the panel's input disappeared"


def test_wiring_the_jump_target_is_addressable():
    """`show →` scrolls to a paragraph by index, which only works if BOTH render
    paths stamp the index — the cross-language branch and the same-language one,
    including its unchanged-block shortcut."""
    body = _ts().split("function compareBuildColumns(", 1)[1].split("\nfunction ", 1)[0]
    # Three branches, two columns each: cross-language, same-language changed,
    # and same-language UNCHANGED — the last is the one a jump most often lands
    # on, since a paragraph polish left alone is exactly where a glossary term
    # survived. Named per variable so deleting any single branch is caught, and
    # counted so deleting one column of a branch is caught too.
    for var in ("lEl", "rEl", "lSame", "rSame"):
        assert f"{var}.dataset.cmpBlock = String(i)" in body, \
            f"{var} stops carrying the block index — show → lands nowhere"
    assert body.count("dataset.cmpBlock = String(i)") >= 6, \
        "a render branch stopped stamping one of its two columns"


def test_wiring_the_panel_cannot_be_crushed_by_the_flex_column():
    """Reported live: the panel showed as a 2px amber hairline with nothing
    clickable, and "vanished" after pressing show → (which loads a longer
    chapter). Cause: .compare-glossary is a flex item in .compare-inner, and its
    `overflow: hidden` — needed to clip the border-radius — resolves the
    automatic minimum size to ZERO, so the column crushes it instead of the
    scrollable columns. Measured at 5px tall with 20px of header text inside.
    The columns carry `flex: 1 1 auto` and their own scrollbars; they are what
    should absorb a short window."""
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    # The banner became the quality bar and its shared drawer. Both sit exactly
    # where the banner sat, so both inherit the hazard.
    for sel in (".compare-quality {", ".compare-quality-panel {"):
        _assert_unshrinkable(css, sel)


def _assert_unshrinkable(css: str, sel: str) -> None:
    block = css.split(sel, 1)[1].split("}", 1)[0]
    # Strip comments first. The comment in that block EXPLAINS the rule and so
    # contains the very string being asserted — without this the test passes on
    # its own prose after the declaration is deleted. (It did.)
    decls = re.sub(r"/\*.*?\*/", "", block, flags=re.S)
    assert re.search(r"flex:\s*0\s+0\s+auto", decls) or \
        re.search(r"flex-shrink:\s*0", decls), \
        f"{sel} is shrinkable again — it will collapse to a hairline"


def test_wiring_the_row_badge_reads_the_consistency_figure():
    """The badge is the only place the steady/wandering distinction reaches the
    reader. Hard-coding either side turns every override into the same verdict,
    which is the conflation the measure exists to undo."""
    body = _ts().split("function compareGlossRowEl(", 1)[1].split("\nfunction ", 1)[0]
    assert "row.consistency >= GLOSS_STEADY_MIN" in body
    assert "compare.gloss.ownWord" in body and "compare.gloss.varies" in body
    # ...and only where it changes the reading: an entry the book mostly follows
    # needs no second percentage.
    assert "row.hits / row.total < GLOSS_FLAG_MAX_SHARE" in body


def test_wiring_the_book_rates_never_ship_without_their_caveat():
    """The number the user asked for, and the sentence that keeps it honest.

    Measured: the split-half gap WITHIN one book is 4–6% at the median and up to
    24% at p90, while the spread BETWEEN books is 7.6% — so a few points between
    two books is noise. Worse, the same model translating the same book twice
    scored 96.4% and 79.7%. The rates describe this text; presented bare they
    would read as a model score, which the data cannot support."""
    body = _ts().split("function compareRenderGlossaryPanel(", 1)[1].split("\nfunction ", 1)[0]
    assert 't("compare.gloss.rates"' in body
    assert 'compare.gloss.rates.caveat' in body, \
        "the rates would render as a bare score"
    en = _en()
    caveat = en["compare.gloss.rates.caveat"].lower()
    assert "not a score" in caveat and "ranked" in caveat, \
        "the caveat stopped saying the two things it exists to say"


def test_wiring_the_body_explains_where_the_other_entries_went():
    """Without this the row count reads as the size of the glossary."""
    body = _ts().split("function compareGlossAccount(", 1)[1].split("\nfunction ", 1)[0]
    assert "glossCensus(compareGlossaryDoc)" in body
    assert "report.notEnough" in body
    panel = _ts().split("function compareRenderGlossaryPanel(", 1)[1].split("\nfunction ", 1)[0]
    assert "compareGlossAccount(report)" in panel, \
        "the accounting line is computed but never rendered"


def test_wiring_markup_and_ids_match_the_code():
    html, src = _html(), _ts()
    for el_id in ("compare-quality", "compare-quality-panel",
                  "compare-glossary-body"):
        assert f'id="{el_id}"' in html, f"{el_id} missing from index.html"
        assert f'"{el_id}"' in src, f"{el_id} not read by main.ts"


def test_wiring_every_string_has_an_english_key():
    """The 42 language files are regenerated only at a version bump, so a missing
    key here ships as a raw key on screen in every language including English."""
    en, src = _en(), _ts()
    used = set(re.findall(r't\("(compare\.gloss\.[^"]+)"', src))
    assert used, "the panel stopped using t() — strings are hard-coded"
    missing = sorted(k for k in used if k not in en)
    assert not missing, f"missing from en.json: {missing}"


def test_wiring_the_headline_reads_the_flag_count_not_every_imperfect_row():
    """The distinction the threshold exists for. Reading `imperfect` (or the row
    count) into the headline is the regression this guards."""
    body = _ts().split("function compareRenderGlossaryPanel(", 1)[1].split("\nfunction ", 1)[0]
    assert "const off = report.flagged;" in body


# ── Behaviour: where the panel points ───────────────────────────────────────
# glossFormRanges is the positional twin of glossFormPresent, and the reason it
# is built on the same two pieces (content words, stems) is that the panel would
# otherwise highlight something the SCORE was not computed from — evidence for a
# different claim than the one the row makes.

@_needs_node
def test_ranges_widen_a_stem_to_the_whole_inflected_word():
    """A stem is a PREFIX (`kupol` of `kupolen`). Marking the prefix alone
    underlines half a word, which reads as a typo rather than as a finding."""
    hay = "Han gick in i kupolen och stannade."
    spans = _ranges(hay, "kupol")
    assert len(spans) == 1, spans
    s, e = spans[0]
    assert hay[s:e] == "kupolen"


@_needs_node
def test_ranges_agree_with_the_matcher_about_absence():
    """Nothing marked where the scorer found nothing — otherwise a row that
    scored a miss would still light up on the translation side."""
    assert _ranges("Han gick in i valvet.", "kupol") == []
    assert _ranges("anything at all", "") == []


@_needs_node
def test_ranges_find_every_occurrence():
    hay = "Kupolen stod kvar. Ingen mindes kupolen."
    spans = _ranges(hay, "kupol")
    assert [hay[s:e] for s, e in spans] == ["Kupolen", "kupolen"]


@_needs_node
def test_overlapping_spans_are_merged():
    """A two-word form can match twice inside one compound, and two ranges over
    the same characters paint the same word twice."""
    hay = "Skuggtronet reste sig."
    spans = _ranges(hay, "skugga tron")
    assert len(spans) == 1, spans
    assert hay[spans[0][0]:spans[0][1]] == "Skuggtronet"


@_needs_node
def test_ranges_are_case_insensitive_like_the_score():
    hay = "KUPOLEN"
    assert _ranges(hay, "kupol") == [[0, 7]]


# ── Drift: where the book stopped using its own word ────────────────────────
#
# A book-wide share cannot say "and then it stopped", which is the failure the
# community corpus reports most often (a name that changes half-way through).
# The rule that ships was chosen by measurement over 30 real books — see the
# comment block above `glossDrift` — and the last test here pins the rule that
# was REJECTED, because the two differ only in where the candidate token comes
# from and it would be an easy thing to undo by accident.

_FILLER = [(f"Nothing to see in passage {i} of the manuscript.",
            f"Ingenting att se i stycke {i} av manuskriptet.") for i in range(100)]

# Surroundings that repeat NOTHING between occurrences. The first attempt at
# these fixtures shared a verb across every line, and the shared verb won the
# lift test outright — it was in 16 of 16 of the entry's paragraphs against the
# rendering's 10, and rare enough in the book at large to pass. The measurement
# names that same weakness as the one real false positive in ten (a character
# called Fred inside the `wizard` paragraphs), so a fixture that reproduces it
# tests the weakness rather than the rule.
_PLACES = ["Aldershot", "Bexington", "Corfelow", "Dunmorrow", "Elsminster",
           "Fenwarden", "Garrowick", "Halloway", "Ivyholme", "Jarrowfield",
           "Kestrelby", "Larkmoor", "Mossgate", "Norrowend", "Overhythe",
           "Pellworth", "Quarrenden", "Rothersay"]


def _wraith(rendered: list[bool]) -> list[tuple[str, str]]:
    """One paragraph per flag: True renders the term, False leaves it English.
    Every paragraph names a different place, so the only token that can repeat
    across them is the rendering itself."""
    out = []
    for i, ok in enumerate(rendered):
        place = _PLACES[i % len(_PLACES)]
        out.append((f"The wraith entered {place}.",
                    f"Vålnaden kom in i {place}." if ok
                    else f"The wraith kom in i {place}."))
    return out


def _drift_row(rep: dict, source: str) -> dict | None:
    for r in rep["rows"]:
        if r["source"] == source:
            return r["drift"]
    raise AssertionError(f"{source} was not scored at all")


@_needs_node
def test_drift_reports_where_the_book_stopped_using_its_word():
    """Ten chapters render the term, six leave it in the source language. The
    book-wide share is 63% — respectable enough to pass unnoticed, which is the
    whole reason this exists."""
    gloss = {"terms": [{"term": "wraith", "suggested_translation": "vålnad"}]}
    pairs = _wraith([True] * 10 + [False] * 6) + _FILLER
    d = _drift_row(_score(gloss, pairs), "wraith")
    assert d is not None, "ten paragraphs then nothing is exactly the case"
    assert d["cut"] == 10
    assert d["nBefore"] == 10 and d["nAfter"] == 6
    assert d["shareBefore"] == 1.0 and d["shareAfter"] == 0.0
    assert d["word"] == "vålnaden", "the surface form, not the stem it matched by"


@_needs_node
def test_a_term_used_all_the_way_through_does_not_drift():
    gloss = {"terms": [{"term": "wraith", "suggested_translation": "vålnad"}]}
    pairs = _wraith([True] * 16) + _FILLER
    assert _drift_row(_score(gloss, pairs), "wraith") is None


@_needs_node
def test_a_tail_too_short_to_judge_does_not_drift():
    """Three paragraphs at the end is a coincidence, not a change of mind.
    Measured: dropping the floor to three takes findings from 0.33 to 0.57 per
    book and starts pulling in entries whose tail is an index rather than
    prose."""
    gloss = {"terms": [{"term": "wraith", "suggested_translation": "vålnad"}]}
    pairs = _wraith([True] * 10 + [False] * 3) + _FILLER
    assert _drift_row(_score(gloss, pairs), "wraith") is None


@_needs_node
def test_a_gradual_decline_does_not_drift():
    """The rule reports abandonment, not erosion. An entry that merely gets
    patchier is what `consistency` already describes, and firing here as well
    would put a second badge on every long book."""
    gloss = {"terms": [{"term": "wraith", "suggested_translation": "vålnad"}]}
    pairs = _wraith([True] * 10 + [True, False] * 4) + _FILLER
    assert _drift_row(_score(gloss, pairs), "wraith") is None


@_needs_node
def test_a_topical_word_that_only_dominates_the_tail_is_not_drift():
    """THE REGRESSION THAT MATTERS. The rejected rule asked each side of the
    split for its own dominant token, and so reported the setting of the story
    changing as a term drifting — measured over 30 books, it returned `Quality`
    moving from "from" to "make" and `preschool` moving from the name of the
    case the book is about. Here the rendering is perfect in all sixteen
    chapters while the scenery changes half-way; the token is chosen over the
    whole entry, so the scenery can never win and there is nothing to report."""
    gloss = {"terms": [{"term": "quality", "suggested_translation": "kvalitet"}]}
    pairs = ([("The quality of the work.", "Kvaliteten i verkstaden.")] * 8
             + [("The quality of the work.", "Kvaliteten i fabriken.")] * 8
             + _FILLER)
    rep = _score(gloss, pairs)
    row = next(r for r in rep["rows"] if r["source"] == "quality")
    assert row["drift"] is None, (
        "the dominant token came from one side of the split, which is the rule "
        "the measurement rejected"
    )
