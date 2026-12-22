"""The renumbered-polish-response guard.

The failure: the model merges two input blocks into one output block and
renumbers the rest of the response, so every id after the merge carries the
NEXT paragraph's prose. The id set is intact, the count is right, the XML is
valid — nothing structural can see it. 273 paragraphs across 6 books shipped
that way. See docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md.

Fixtures are synthetic, built by `tests/fixtures/build_polish_drift.py` from
the *shape* of four real batch responses: every block's id and length, and which
payload block each response block answers along with how similar it was to it.
The prose was thrown away — it was a copyrighted book (D-610) — but similarity
is the only thing the guard reads, so the decisions it makes are the decisions
it made on the real chapters. Two are renumbered, two are healthy; the healthy
ones matter as much, because a guard that fires on good polish costs money on
every book.

Where a count below differs from what the real response produced, both numbers
are given. The gaps are all of the same kind: a similarity reproduced to two
decimals is not the same similarity, so a handful of blocks sit on the other
side of a threshold from where they sat.

No LLM calls.
"""

import json
import random
from pathlib import Path

import pytest

from app.translator import (
    _DRIFT_MIN_CHARS,
    _DRIFT_WINDOW,
    _block_similarity,
    _candidate_drift_offsets,
    _char_ngrams,
    _drift_segments,
    _flag_drifted_ids,
    _strip_tags_regex,
    realign_polished_blocks,
)

FIXTURES = Path(__file__).parent / "fixtures" / "polish_drift"


def _load(name):
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return data["payload"], data["response"], data


def _grams(payload, response):
    """The two n-gram maps realign_polished_blocks builds internally, so the
    window-vs-probe tests can drive the pieces directly."""
    def _mk(blocks):
        out = {}
        for b in blocks:
            text = _strip_tags_regex(b.get("html") or "").strip()
            if len(text) >= _DRIFT_MIN_CHARS:
                out[int(b["id"])] = _char_ngrams(text)
        return out
    return _mk(payload), _mk(response)


def _score(payload, blocks):
    """(blocks matching their own source, blocks matching something else)."""
    src = {b["id"]: _char_ngrams(_strip_tags_regex(b["html"]).strip())
           for b in payload}
    src_len = {b["id"]: len(_strip_tags_regex(b["html"]).strip()) for b in payload}
    ok = wrong = 0
    for b in blocks:
        bid = b["id"]
        if bid not in src or src_len[bid] < 15:
            continue
        s = _block_similarity(
            src[bid], _char_ngrams(_strip_tags_regex(b["html"]).strip()))
        if s >= 0.45:
            ok += 1
        else:
            wrong += 1
    return ok, wrong


# ── the healthy responses must be returned untouched ────────────────────

@pytest.mark.parametrize("name", ["clean_claude", "clean_gpt54"])
def test_healthy_response_is_passed_through_unchanged(name):
    """The expensive failure mode is a false positive: re-indexing a correct
    response would scramble a chapter, and dropping ids would pay for rescue
    calls on every book. A healthy response must come back identical.
    """
    payload, response, _meta = _load(name)
    result = realign_polished_blocks(payload, response, chapter=name)
    assert result.realigned is False
    assert result.segments == ()
    assert result.dropped == ()
    assert result.blocks == response, "healthy response was modified"


# ── the renumbered responses must be detected and repaired ──────────────

def test_single_segment_renumbering_is_detected_and_repaired():
    """The canonical case. The model merged input blocks 19 and 20 into its id
    19 and shifted every id from 20 to 89 down by one; id 90 onward resynced.
    71 of 88 scoreable blocks carried the wrong paragraph.
    """
    payload, response, _meta = _load("renumbered_plus1")
    before_ok, before_wrong = _score(payload, response)
    assert (before_ok, before_wrong) == (17, 71), "fixture drifted"

    result = realign_polished_blocks(payload, response, chapter="p02_c04")

    assert result.realigned is True
    assert result.segments == ((20, 90, 1),), (
        f"expected one +1 segment covering 20..90, got {result.segments}"
    )
    after_ok, after_wrong = _score(payload, result.blocks)
    # 87/0 on the real response. The two that stay "wrong" here are blocks the
    # repair moved to the right id, whose reproduced similarity to that id
    # landed a little under 0.45 — they are correctly placed and scored as if
    # they were not, which is the conservative direction for this test.
    assert (after_ok, after_wrong) == (85, 2), f"repair changed: {after_ok}/{after_wrong}"

    # The two seams a re-index cannot fill: the merged block has no polish of
    # its own, and the response ends one id short of the payload. Both must be
    # absent so the caller's rescue loop redoes them.
    returned = {b["id"] for b in result.blocks}
    assert 20 not in returned, "the merge seam must go to rescue"
    assert 93 not in returned, "the tail seam must go to rescue"


def test_two_segments_with_different_offsets():
    """The same response drifts by +1 in one region and by +2 in another. A single global offset would mis-repair the second region,
    so segments are detected independently.
    """
    payload, response, _meta = _load("renumbered_two_segments")
    before_ok, before_wrong = _score(payload, response)
    result = realign_polished_blocks(payload, response, chapter="ch027")

    assert result.realigned is True
    offsets = sorted({o for _f, _l, o in result.segments})
    assert offsets == [1, 2], f"expected both a +1 and a +2 segment: {result.segments}"
    after_ok, after_wrong = _score(payload, result.blocks)
    # 50 -> 12 on the real truncated response, 47 -> 4 on the untruncated
    # chapter. Neither reaches zero and the guard is not the reason: 200
    # characters is enough to place a block but not always enough to separate
    # two adjacent ones in the alternating-flag region at the tail. What the
    # assertion holds is the direction and the size of the repair.
    assert (before_wrong, after_wrong) == (52, 18), (
        f"repair changed: {before_wrong} -> {after_wrong}"
    )
    assert after_ok > before_ok


# ── the pieces, so a failure localises ──────────────────────────────────

def test_similarity_is_symmetric_never_min():
    """`|A∩B| / min(|A|,|B|)` is degenerate on short blocks: a three-word
    heading scores 1.00 against any long paragraph containing those words. The
    first library replay used it and reported drift in 20 books; every small
    count was a heading posing as its neighbour's source. Jaccard cannot do
    that, and this test is what stops it coming back.
    """
    heading = _char_ngrams("Naturens konstnärskap")
    paragraph = _char_ngrams(
        "Naturens konstnärskap är inte konst i egentlig mening, utan något "
        "vi läser in i den när vi betraktar den.")
    assert _block_similarity(heading, paragraph) < 0.35
    assert _block_similarity(heading, paragraph) == _block_similarity(
        paragraph, heading)
    assert _block_similarity(heading, heading) == 1.0
    assert _block_similarity(set(), paragraph) == 0.0


def test_a_run_needs_three_consecutive_ids():
    """One flagged block is noise — two exist in the whole 51 705-block library
    and both were false positives. Three consecutive ids agreeing on the same
    offset is a renumbering.
    """
    flagged_two = {5: (1, 0.0, 0.9), 6: (1, 0.0, 0.9)}
    assert _drift_segments(list(range(10)), flagged_two) == []
    flagged_three = {5: (1, 0.0, 0.9), 6: (1, 0.0, 0.9), 7: (1, 0.0, 0.9)}
    assert _drift_segments(list(range(10)), flagged_three) == [(5, 7, 1)]
    # Different offsets do not add up to a run.
    mixed = {5: (1, 0.0, 0.9), 6: (2, 0.0, 0.9), 7: (1, 0.0, 0.9)}
    assert _drift_segments(list(range(10)), mixed) == []


def test_short_unflagged_gaps_are_bridged_but_long_ones_are_not():
    """Not every shifted block flags — a two-word line has no signal. Those
    gaps sit inside a region whose ids agree on both sides, and leaving them
    out would keep the neighbour's prose in the middle of a repaired chapter.
    Bounded so it cannot swallow a genuine re-sync.
    """
    ids = list(range(12))
    flagged = {2: (1, 0.0, 0.9), 3: (1, 0.0, 0.9),
               8: (1, 0.0, 0.9), 9: (1, 0.0, 0.9), 10: (1, 0.0, 0.9)}
    # gap 4..7 is four ids — bridged into one segment
    assert _drift_segments(ids, flagged) == [(2, 10, 1)]
    wide = {2: (1, 0.0, 0.9), 3: (1, 0.0, 0.9), 4: (1, 0.0, 0.9),
            10: (1, 0.0, 0.9), 11: (1, 0.0, 0.9)}
    # gap 5..9 is five ids — too wide, and the second run is too short anyway
    assert _drift_segments(ids, wide) == [(2, 4, 1)]


def test_empty_and_degenerate_inputs_do_not_raise():
    payload = [{"id": 0, "html": "<p>a</p>"}]
    assert realign_polished_blocks(payload, []).blocks == []
    assert realign_polished_blocks([], [{"id": 0, "html": "x"}]).blocks == [
        {"id": 0, "html": "x"}]
    junk = [{"id": "nope", "html": "x"}, {"html": "no id"}, {"id": 0}]
    assert realign_polished_blocks(payload, junk).blocks == junk


# ── the offset is not bounded by the window (D-361) ─────────────────────

def test_renumbering_further_away_than_the_window_is_still_repaired():
    """Chapter c016 — the case that proved a fixed window is the wrong shape
    for this check.

    One 154-block request against a 164-block payload. The model merged TEN
    pairs, shifted ids 67..153 by +10 and ended the response ten ids short, so
    the source that explains each drifted block sits two positions outside
    `_DRIFT_WINDOW`. The guard shipped the chapter untouched — the run's own
    counter recorded `polish_response_realigned: 0` — and the user got 8 lost
    and 4 duplicated paragraphs in a finished book.
    """
    payload, response, meta = _load("renumbered_plus10")
    before_ok, before_wrong = _score(payload, response)

    result = realign_polished_blocks(payload, response, chapter="c016")

    assert result.realigned is True
    assert result.segments == ((67, 153, 10),), (
        f"expected one +10 segment covering 67..153, got {result.segments}"
    )
    assert result.segments == tuple(
        tuple(s) for s in meta["expected_segments"]
    ), "fixture and guard disagree"
    after_ok, after_wrong = _score(payload, result.blocks)
    assert after_wrong < before_wrong, (
        f"repair did not help: {before_wrong} -> {after_wrong}"
    )
    assert after_ok > before_ok


def test_the_local_window_alone_cannot_see_that_response():
    """The distinguishing assertion: with the probe disabled the same fixture
    comes back clean, which is exactly what shipped. Without this test a future
    change could quietly drop the probe and every other test here would stay
    green — the other fixtures drift by +1 and +2, well inside the window.
    """
    payload, response, _meta = _load("renumbered_plus10")
    src, out = _grams(payload, response)

    windowed = _flag_drifted_ids(src, out)
    assert _drift_segments(sorted(out), windowed) == [], (
        "the ±8 window is not supposed to be able to find this one"
    )

    probed = _flag_drifted_ids(src, out, _candidate_drift_offsets(src, out))
    assert _drift_segments(sorted(out), probed) == [(67, 153, 10)]


def test_the_probe_finds_the_offset_and_believes_nothing_else():
    """It must return the one real offset, not every coincidence it saw. An
    offset it invents costs a full extra search column per block and can only
    add false positives.
    """
    payload, response, _meta = _load("renumbered_plus10")
    src, out = _grams(payload, response)
    assert _candidate_drift_offsets(src, out) == {10}


@pytest.mark.parametrize("name", ["clean_claude", "clean_gpt54"])
def test_the_probe_stays_silent_on_a_healthy_response(name):
    """Measured over 961 polished chapters the probe adds no chapter the
    unbounded search does not also find. These two are the cheap guard on that:
    a probe that fires on good polish sends real work to rescue.
    """
    payload, response, _meta = _load(name)
    src, out = _grams(payload, response)
    assert _candidate_drift_offsets(src, out) == set()


_WORDS = (
    "havet stormen fyren brevet taget spegeln gatan hunden vintern kajen "
    "ropet skuggan trappan nyckeln fonstret akern gryningen bruset klippan "
    "lyktan vagen bordet handen isen molnet doren staden regnet elden natten "
    "skogen floden berget askan traden faglarna baten kusten sanden viken"
).split()


def _paragraph(i):
    """A distinct paragraph per id. Distinctness is the whole point — an
    "obviously synthetic" filler like `f"paragraph {i}"` scores ~1.0 against
    every other block on character 3-grams, so the margin never fires and the
    test would pass against a broken guard. Measured over 60: worst cross-pair
    0.53 against a self-score of 1.0."""
    return " ".join(random.Random(i).sample(_WORDS, 12)) + "."


def _synthetic(n, start, offset, aligned_inside=()):
    """`n` source paragraphs answered by a renumbered response, in the shape a
    real one takes: aligned up to `start`, every id from there carrying the
    block `offset` further on, and the response ending `offset` ids SHORT
    because that many inputs were merged away. A response that merely *copies* a
    later block into an earlier slot is not this failure — the original slot
    would still hold its own prose and the repair would correctly prefer it.

    `aligned_inside` names ids inside the drifted span that are genuinely in
    the right place, i.e. what `_bridge_drift_gaps` can over-reach onto.
    """
    src = {i: _paragraph(i) for i in range(n)}
    out = {}
    for i in range(n - offset):
        j = i if (i < start or i in aligned_inside) else i + offset
        out[i] = src[j]
    return ({i: _char_ngrams(t) for i, t in src.items()},
            {i: _char_ngrams(t) for i, t in out.items()},
            src, out)


def test_the_probe_needs_more_than_a_couple_of_blocks_to_believe_an_offset():
    """The min-hits floor, exercised. Two sampled blocks agreeing on a far
    offset is what coincidence produces — believing it costs a search column
    per block on every chapter and can only add false positives. Three is a
    renumbering, the same threshold `_drift_segments` uses on the run length.
    """
    far = 20                                   # well outside _DRIFT_WINDOW
    # Two blocks agreeing: everything from id 5 on is aligned except 5 and 6.
    src, out, _s, _o = _synthetic(
        60, start=5, offset=far,
        aligned_inside=set(range(7, 60)),
    )
    assert _candidate_drift_offsets(src, out) == set()

    src, out, _s, _o = _synthetic(
        60, start=5, offset=far,
        aligned_inside=set(range(8, 60)),
    )
    assert _candidate_drift_offsets(src, out) == {far}


def test_the_verification_pass_can_see_the_far_offset_too():
    """A block the repair moved but should not have must still be caught.

    `_bridge_drift_gaps` deliberately fills short unflagged gaps inside a
    drifted run, and it can over-reach — an id that was genuinely aligned gets
    shifted with its neighbours. The post-repair check exists to catch exactly
    that and send it to rescue, and it can only do so if it searches the same
    offsets the repair used: the mis-shifted block now sits `offset` away from
    its own source, which the local window cannot reach.
    """
    far = 20
    src, out, src_text, out_text = _synthetic(
        60, start=5, offset=far, aligned_inside={10},
    )
    payload = [{"id": i, "html": f"<p>{t}</p>"} for i, t in src_text.items()]
    response = [{"id": i, "html": f"<p>{t}</p>"} for i, t in out_text.items()]

    result = realign_polished_blocks(payload, response, chapter="synthetic")

    assert result.realigned is True
    assert 10 + far in result.dropped, (
        "the block the bridge over-reached onto must go to rescue, not ship — "
        f"dropped={result.dropped}"
    )


def test_the_probe_is_skipped_when_the_window_already_spans_the_response():
    """Median chapter is 24 blocks. Paying for a global search there would be
    the whole cost of the fix for none of its benefit, so a response the window
    already covers must not probe at all.
    """
    small = {i: _char_ngrams(f"block number {i} with enough text to score")
             for i in range(2 * _DRIFT_WINDOW + 1)}
    assert _candidate_drift_offsets(small, small) == set()
