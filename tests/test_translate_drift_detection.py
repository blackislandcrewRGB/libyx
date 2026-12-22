"""Cross-language renumbered-response detection (translate side).

The polish check (`realign_polished_blocks`) compares char n-grams of prose
against prose in the SAME language. On translate the two sides are different
languages, so that similarity is blind by construction and is replaced —
everything downstream of it is reused.

Calibration behind the constants asserted here:
docs/TRANSLATE_DRIFT_DETECTION_INVESTIGATION.md §3 (which signals survive),
§4 (recall/FP sweep), §10.3 (precision against hand-read ground truth).
"""
import inspect

import pytest

from app.translator import (
    TranslationDriftReport,
    _bag_similarity,
    _block_similarity,
    _candidate_drift_offsets,
    _char_ngrams,
    _DRIFT_MARGIN,
    _DRIFT_RUN_LENGTH,
    _flag_drifted_ids,
    _xlang_features,
    _xlang_similarity,
    _XLANG_DRIFT_MARGIN,
    detect_translation_drift,
)


# --- English source / Swedish translation, block-aligned ------------------
# Genuine translations of each other, so a correct run must produce NO
# segments. Written for this file, and shaped like a real chapter on purpose: block lengths vary by an
# order of magnitude (dialogue turns against full paragraphs), some blocks
# carry page anchors, footnote links or years, others are plain prose. That
# variation IS the signal — see `test_uniform_prose_does_not_flag` for what
# happens when it is absent, and for the limit that test does NOT pin.
PAIRS = [
    ("<p>The door was sealed.</p>",
     "<p>Dörren var förseglad.</p>"),
    ("<p><span id=\"page41\"></span>Berg aimed the torch at the donkey, by now "
     "tired and limping badly, a strip of cloth still tied to its halter. The "
     "unexpected glare pushed it sideways against the wall.</p>",
     "<p><span id=\"page41\"></span>Berg riktade ficklampan mot åsnan, som nu var "
     "trött och haltade svårt, en tygremsa fortfarande knuten vid grimman. "
     "Det oväntade skenet tvingade den åt sidan mot väggen.</p>"),
    ("<p>&#8220;Somebody will get lost,&#8221; Lindqvist said sourly.</p>",
     "<p>&#8220;Någon kommer att gå vilse&#8221;, sa Lindqvist surt.</p>"),
    ("<p>In 1987 the mill had employed four hundred and twelve workers; by "
     "the spring of 1991 the payroll listed thirty-one.</p>",
     "<p>År 1987 hade fabriken sysselsatt fyra hundra tolv arbetare; våren "
     "1991 upptog lönelistan trettioen.</p>"),
    ("<p>He turned away and coughed.</p>",
     "<p>Han vände sig bort och hostade.</p>"),
    ("<p>Morris stepped closer, a thin and rather weary smile on his face, and "
     "patted Berg on the shoulder as though nothing at all had happened in "
     "the long hour they had spent beneath the barn.<a href=\"notes.xhtml#n7\">7</a></p>",
     "<p>Morris kom närmare, ett tunt och ganska trött leende i ansiktet, "
     "och klappade Berg på axeln som om ingenting alls hade hänt under den "
     "långa timme de tillbringat under ladan.<a href=\"notes.xhtml#n7\">7</a></p>"),
    ("<p>&#8220;What on earth was that?&#8221;</p>",
     "<p>&#8220;Vad i all världen var det?&#8221;</p>"),
    ("<p>Nobody answered him. The others had already started up the stairs, "
     "and their lamps threw long shifting shadows across the brickwork.</p>",
     "<p>Ingen svarade honom. De andra hade redan börjat gå uppför trappan, "
     "och deras lampor kastade långa skiftande skuggor över murverket.</p>"),
    ("<p><span id=\"page42\"></span>The snow was melting, but a raw draught "
     "still crept up from the quay.</p>",
     "<p><span id=\"page42\"></span>Snön höll på att smälta, men ett rått drag "
     "kröp fortfarande upp från kajen.</p>"),
    ("<p>He counted the rows again — slower this time — and stopped at the "
     "fourth, where the boards had been pried up and laid aside in a neat "
     "stack that nobody would admit to having made.</p>",
     "<p>Han räknade raderna igen — långsammare den här gången — och "
     "stannade vid den fjärde, där brädorna hade brutits upp och lagts åt "
     "sidan i en prydlig hög som ingen ville kännas vid.</p>"),
]

SOURCE = {i: src for i, (src, _tgt) in enumerate(PAIRS)}
CLEAN = {i: tgt for i, (_src, tgt) in enumerate(PAIRS)}


def renumbered(merge_at: int) -> dict[int, str]:
    """The D-360 failure: blocks `merge_at` and `merge_at`+1 came back as one
    output, and every id after it carries the NEXT source block's translation.
    The id set stays complete, which is why `_validate` cannot see this."""
    out = {}
    for i in range(len(PAIRS)):
        if i < merge_at:
            out[i] = CLEAN[i]
        elif i == merge_at:
            out[i] = CLEAN[i][:-4] + " " + CLEAN[i + 1][3:]
        elif i + 1 < len(PAIRS):
            out[i] = CLEAN[i + 1]
    return out


# --- the machinery is shared, and the polish path must be untouched -------

def test_polish_similarity_is_still_the_default():
    """Steps 2-3 parameterised the detection machinery over the similarity
    function. If a default ever changes, the polish check silently changes
    behaviour with no test of its own failing — assert the defaults directly."""
    for fn in (_candidate_drift_offsets, _flag_drifted_ids):
        params = inspect.signature(fn).parameters
        assert params["similarity"].default is _block_similarity
        assert params["margin"].default == _DRIFT_MARGIN


def test_polish_path_behaviour_unchanged_by_parameterisation():
    """Same-language n-gram inputs must still flag exactly as before: a
    response shifted by one is reported at offset +1 on every flagged id."""
    prose = [
        "The door was sealed and he had expected as much.",
        "Berg turned the lamp on the goat and the light drove it back.",
        "Morris stepped closer with a weary smile on his face.",
        "Nobody answered him and the lamps threw shadows on the brick.",
        "He counted the rows again and stopped at the fourth one.",
    ]
    src = {i: _char_ngrams(t) for i, t in enumerate(prose)}
    out = {i: _char_ngrams(t) for i, t in enumerate(prose[1:])}
    flagged = _flag_drifted_ids(src, out)
    assert flagged, "n-gram inputs must still flag through the default path"
    assert all(off == 1 for off, _own, _best in flagged.values())


def test_translate_margin_is_not_the_polish_margin():
    """§10.3: at 0.15 the cross-language check fires on 6 % of HEALTHY
    chapters. The two thresholds must never be unified."""
    assert _XLANG_DRIFT_MARGIN > _DRIFT_MARGIN
    assert _XLANG_DRIFT_MARGIN == pytest.approx(0.30)


# --- the similarity function ---------------------------------------------

def test_char_ngrams_are_blind_across_languages():
    """The premise of the whole exercise: the polish similarity scores a
    correct translation about as low as a wrong one, so it cannot be used."""
    src, tgt = PAIRS[0]
    own = _block_similarity(_char_ngrams(src), _char_ngrams(tgt))
    other = _block_similarity(_char_ngrams(src), _char_ngrams(PAIRS[1][1]))
    assert own - other < _DRIFT_MARGIN


def test_xlang_similarity_prefers_the_true_pair():
    """...and the replacement does not."""
    for i, (src, tgt) in enumerate(PAIRS):
        own = _xlang_similarity(_xlang_features(src), _xlang_features(tgt))
        nbr_i = (i + 1) % len(PAIRS)
        nbr = _xlang_similarity(
            _xlang_features(src), _xlang_features(PAIRS[nbr_i][1]))
        assert own >= nbr, f"block {i} scored its neighbour at least as high"


def test_xlang_similarity_is_symmetric_and_bounded():
    a = _xlang_features(PAIRS[0][0])
    b = _xlang_features(PAIRS[3][1])
    assert _xlang_similarity(a, b) == _xlang_similarity(b, a)
    assert 0.0 <= _xlang_similarity(a, b) <= 1.0
    assert _xlang_similarity(a, a) == pytest.approx(1.0)


def test_anchors_and_numbers_are_the_strong_signal():
    """§3: attrs/numbers separate at self 1.000 / nbr 0.000. Two blocks of
    similar shape are told apart by the anchor, which survives translation."""
    src = '<p><span id="page41"></span>He waited by the door.</p>'
    right = '<p><span id="page41"></span>Han väntade vid dörren.</p>'
    wrong = '<p><span id="page88"></span>Hon stannade vid porten.</p>'
    f = _xlang_features(src)
    assert (_xlang_similarity(f, _xlang_features(right))
            > _xlang_similarity(f, _xlang_features(wrong)))


def test_structure_signal_is_load_bearing():
    """Two blocks identical in length and punctuation, differing ONLY in their
    anchor. Without the structure term the check cannot tell them apart at all,
    which is the case anchors exist to cover."""
    from collections import Counter
    same_punct, same_len = Counter({".": 1}), 40
    a = (Counter({"t:p": 1, "a:page10": 1}), same_punct, same_len)
    b = (Counter({"t:p": 1, "a:page10": 1}), same_punct, same_len)
    c = (Counter({"t:p": 1, "a:page99": 1}), same_punct, same_len)
    assert _xlang_similarity(a, b) > _xlang_similarity(a, c)


def test_length_signal_is_load_bearing():
    """Plain prose with no anchors, numbers or inline tags — ~58 % of blocks —
    is separated by length alone. Drop the term and a one-line dialogue turn
    scores the same as the paragraph three blocks away."""
    from collections import Counter
    same_struct, same_punct = Counter({"t:p": 1}), Counter({".": 1})
    a = (same_struct, same_punct, 200)
    near = (same_struct, same_punct, 190)
    far = (same_struct, same_punct, 20)
    assert _xlang_similarity(a, near) > _xlang_similarity(a, far)


def test_bag_similarity_absent_on_both_sides_is_no_evidence():
    """None, not 0.0 — scoring "neither block has anchors" as total
    disagreement would drown the signals that did fire."""
    from collections import Counter
    assert _bag_similarity(Counter(), Counter()) is None
    assert _bag_similarity(Counter("ab"), Counter()) == 0.0
    assert _bag_similarity(Counter("ab"), Counter("ab")) == 1.0


# --- detection ------------------------------------------------------------

def test_clean_translation_is_not_flagged():
    report = detect_translation_drift(SOURCE, CLEAN, chapter="c1")
    assert not report.drifted
    assert report.segments == ()
    assert report.block_count == 0


def test_renumbered_response_is_detected():
    report = detect_translation_drift(SOURCE, renumbered(2), chapter="c1")
    assert report.drifted
    assert report.segments
    first, last, offset = report.segments[0]
    assert offset == 1, "output carries the NEXT source block"
    assert last - first + 1 >= _DRIFT_RUN_LENGTH
    assert report.block_count >= _DRIFT_RUN_LENGTH


def test_detection_never_returns_corrected_blocks():
    """The load-bearing design decision (§6.2/§10.3): at 20 % precision a
    repair corrupts four healthy chapters per real one fixed. If a `blocks`
    field ever appears here, someone is about to wire up a repair."""
    report = detect_translation_drift(SOURCE, renumbered(2))
    assert not hasattr(report, "blocks")
    assert set(TranslationDriftReport.__dataclass_fields__) == {
        "segments", "flagged"}


def test_short_blocks_are_ignored():
    """Below _DRIFT_MIN_CHARS a block carries no signal either way; including
    them would let one-word lines vote."""
    src = {0: "<p>Yes.</p>", 1: "<p>No.</p>", 2: "<p>Ok.</p>"}
    tgt = {0: "<p>Ja.</p>", 1: "<p>Nej.</p>", 2: "<p>Okej.</p>"}
    assert not detect_translation_drift(src, tgt).drifted


def test_min_chars_gate_suppresses_a_run_of_tiny_blocks():
    """The gate has to do real work, not just skip empties.

    A run of very short lines whose lengths differ enough to score each other
    better than themselves is exactly the shape that manufactures a phantom
    segment — a dialogue exchange of one-word turns. Gated out, there is no
    run; ungated, three such ids agree on an offset and the chapter is
    reported as renumbered on no evidence at all.
    """
    src = {0: "<p>Yes, sir.</p>", 1: "<p>No.</p>", 2: "<p>Maybe later on.</p>",
           3: "<p>Go.</p>", 4: "<p>Wait right here now.</p>"}
    tgt = {0: "<p>Nej.</p>", 1: "<p>Kanske senare.</p>", 2: "<p>Gå.</p>",
           3: "<p>Vänta här nu.</p>", 4: "<p>Ja, herrn.</p>"}
    assert not detect_translation_drift(src, tgt).drifted


def test_short_source_blocks_are_poor_candidates():
    """Why the source-side min-chars gate is defensive, not behavioural.

    A short source block already loses to the right one on the length term
    alone, so removing the source gate changes no current outcome — this
    asserts the property the gate is redundant WITH, not the gate itself. If
    the weights are ever retuned (§6.1) and this starts failing, the source
    gate stops being redundant and needs a behavioural test of its own.
    """
    long_src = _xlang_features(
        "<p>The long opening paragraph of the chapter runs on a while.</p>")
    short_src = _xlang_features("<p>Hi.</p>")
    long_out = _xlang_features(
        "<p>Det långa inledande stycket i kapitlet fortsätter en stund.</p>")
    assert (_xlang_similarity(long_src, long_out)
            > _xlang_similarity(short_src, long_out))


def test_isolated_flags_are_not_reported_as_a_renumbering(caplog):
    """An isolated flag must not produce the user-facing warning.

    The warning drives a job-level notice telling the reader paragraphs may be
    out of order. Firing it on one disagreeing block — which structurally
    repetitive prose produces constantly — trains the user to ignore it.
    """
    import logging
    partial = dict(CLEAN)
    partial[4] = CLEAN[5]
    with caplog.at_level(logging.INFO, logger="app.translator"):
        report = detect_translation_drift(SOURCE, partial, chapter="c1")
    assert not report.drifted
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert not warnings, f"isolated flags must not warn: {warnings}"


def test_isolated_flags_do_not_make_a_segment():
    """One or two disagreeing blocks is what coincidence produces; a
    renumbering is _DRIFT_RUN_LENGTH consecutive ids on one offset."""
    partial = dict(CLEAN)
    partial[4] = CLEAN[5]
    report = detect_translation_drift(SOURCE, partial, chapter="c1")
    assert not report.drifted


def test_empty_and_missing_inputs_are_safe():
    assert not detect_translation_drift({}, {}).drifted
    assert not detect_translation_drift(SOURCE, {}).drifted
    assert not detect_translation_drift({}, CLEAN).drifted


def test_partial_response_does_not_flag():
    """A response missing trailing ids is a different failure (rescue's job)
    and must not be reported as drift."""
    partial = {i: CLEAN[i] for i in range(5)}
    assert not detect_translation_drift(SOURCE, partial).drifted


def test_report_survives_blocks_absent_from_source():
    """Hallucinated ids must not raise — the check reports, and a crash here
    would take down a chapter that was otherwise fine."""
    tgt = dict(CLEAN)
    tgt[99] = "<p>En helt ny mening som inte finns i källan alls.</p>"
    detect_translation_drift(SOURCE, tgt)


def test_offset_direction_is_reported_correctly():
    """+1 means "this output is really the translation of the NEXT source
    block". A sign error here would point a reader at the wrong paragraph."""
    report = detect_translation_drift(SOURCE, renumbered(3))
    assert report.drifted
    assert all(off > 0 for _f, _l, off in report.segments)


def test_uniform_prose_does_not_flag():
    """Structurally identical consecutive blocks must not flag.

    Note on what this does and does NOT pin. When blocks are *identical* in
    shape, a block's own score is as high as its neighbour's, so nothing wins
    by the margin and nothing is reported — the safe outcome, asserted here.

    The real false-positive population (§10.2) is the harder middle case:
    blocks that are NEARLY alike — parallel travel passages, list-like
    paragraphs — where a neighbour can beat the block's own score by more than
    the margin. That shape resisted synthetic reproduction; it is measured on
    the real library instead (4 of 5 flags at margin 0.30), and it is the
    reason the shipped behaviour is detection-only. Do not read this test as
    evidence that structural homogeneity is handled.
    """
    uniform_src = {
        i: f"<p>Heading northwest from the {name}, we would come to the next "
           f"quarter of the city and pause there a while.</p>"
        for i, name in enumerate(
            ["Agora", "Lyceum", "Academy", "Garden", "Porch", "Gate"])
    }
    uniform_tgt = {
        i: f"<p>Om vi gick nordväst från {name} skulle vi komma till nästa "
           f"stadsdel och stanna där en stund.</p>"
        for i, name in enumerate(
            ["Torget", "Lykeion", "Akademin", "Trädgården", "Pelargången", "Porten"])
    }
    assert not detect_translation_drift(uniform_src, uniform_tgt).drifted


# --- wiring: the check must actually reach a user-visible surface ---------
#
# The first cut of this feature set `drift_segments` on the report and stopped
# there, so the realtime path detected drift and told nobody — the batch path
# was wired, the realtime path only logged. These pin both halves.

def test_realtime_path_records_drift_on_the_report():
    """translate_chapter must surface a renumbered response on the report it
    returns, not only in the log. Without this the realtime half is silent."""
    import asyncio
    from unittest.mock import patch
    from app.translator import translate_chapter

    src_blocks = [src for src, _tgt in PAIRS]
    xhtml = (
        "<?xml version='1.0' encoding='utf-8'?>"
        "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
        + "".join(src_blocks) +
        "</body></html>"
    ).encode()
    shifted = renumbered(2)

    def _fake_batch(batch, *_a, **_kw):
        return [{"id": b["id"], "html": shifted.get(b["id"], CLEAN[b["id"]])}
                for b in batch]

    with patch("app.translator._translate_batch", side_effect=_fake_batch), \
         patch("app.translator._translate_single_block", return_value=None):
        _out, _summary, report = asyncio.run(translate_chapter(
            xhtml_bytes=xhtml, target_language="Swedish",
            model="mistral/mistral-small-latest", glossary=None,
            prev_summary="",
        ))
    assert report.drift_segments, "realtime drift must reach the report"
    assert report.drift_blocks >= _DRIFT_RUN_LENGTH


def test_clean_realtime_run_records_no_drift():
    """The other half of the same wiring: a healthy chapter must leave the
    report's drift fields empty, or the badge fires on every book."""
    import asyncio
    from unittest.mock import patch
    from app.translator import translate_chapter

    xhtml = (
        "<?xml version='1.0' encoding='utf-8'?>"
        "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
        + "".join(src for src, _t in PAIRS) +
        "</body></html>"
    ).encode()

    def _fake_batch(batch, *_a, **_kw):
        return [{"id": b["id"], "html": CLEAN[b["id"]]} for b in batch]

    with patch("app.translator._translate_batch", side_effect=_fake_batch), \
         patch("app.translator._translate_single_block", return_value=None):
        _out, _summary, report = asyncio.run(translate_chapter(
            xhtml_bytes=xhtml, target_language="Swedish",
            model="mistral/mistral-small-latest", glossary=None,
            prev_summary="",
        ))
    assert report.drift_segments == ()
    assert report.drift_blocks == 0


def test_both_paths_consume_the_report():
    """Both call sites must read what the check produces.

    A source-text assertion, which is normally a smell. It is here because the
    failure it guards against is the one that actually happened: the realtime
    field was set and never read, and no behavioural test could fail, because
    the behaviour was "nothing happens".

    Be clear about its reach. It catches the realistic regression — the block
    disappearing in a refactor — and it does NOT catch the wiring being
    disabled in place (`if False and ...` survives it). The honest fix for
    that would be a behavioural test over the whole finalize loop, which is
    not worth its weight for a one-line condition; the half of the chain that
    IS behaviourally covered is translator -> report, in the two tests above.
    """
    from pathlib import Path
    jobs = Path(__file__).resolve().parents[1] / "app" / "jobs.py"
    src = jobs.read_text(encoding="utf-8")
    assert "omission_report.drift_segments" in src, (
        "realtime path must consume the report's drift fields")
    assert "drift_indices" in src, (
        "realtime path must badge the chapter tile")
    assert "detect_translation_drift(" in src, (
        "batch finalizer must run the check")
    assert "drifted_chapters" in src, (
        "batch path must collect flagged chapters for the job warning")
