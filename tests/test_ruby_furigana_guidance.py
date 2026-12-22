"""Furigana is the one inline tag "preserve every inline tag" gets wrong.

An <rt> is a pronunciation aid for a reader of the SOURCE language. Once the
text is English it is noise floating above a word, and the ruby's base is a word
like any other — but both prompts told the model that inline tags "MUST be
preserved", and neither mentioned furigana. `ruby` appeared nowhere in `app/`.

Measured on the one Japanese book that exists here — 639 ruby elements,
docs/RUBY_FURIGANA_INVESTIGATION.md:

  * 490 (76.7 %) the model dissolved correctly on its own, against the
    instruction rather than because of it;
  * 67 survived with the base still in Japanese — but 63 of those sat inside
    the 52 stranded runs and were never sent to any model at all (D-563);
  * so the ruby-specific residue among blocks that DID reach the model is
    13 of ~576 = 2.3 %.

This file pins the correction and, more importantly, pins the two things that
must NOT change with it:

  1. A Latin-source book's system prompt must be byte-identical to the one
     before this existed. The system prompt is the cached prefix; a sentence
     about Japanese appended for every book would invalidate every existing
     user's prefix once and buy nothing.
  2. The guidance must keep the clause that spares a translator's gloss. 73 of
     the 82 surviving ruby elements in that book are the model using ruby to
     put a romanisation beside a translation — <ruby>soy sauce<rt>shōyu</rt>
     </ruby> — which is good practice in the genre. A rule that said "delete
     all ruby" would destroy them.
"""

from __future__ import annotations

import inspect

import app.batch_providers as bp
from app.translator import (
    RUBY_GUIDANCE,
    _build_system,
    ruby_guidance_for,
    source_is_han_kana,
)

JA = "綺麗っていうより可愛い。オーバーオールの服装も、ここには似合わない。"
EN = "Cute, more than beautiful. Her overalls suit her very well indeed."


# ── The script gate ──────────────────────────────────────────────────────────

def test_japanese_source_is_recognised():
    assert source_is_han_kana(JA)


def test_english_source_is_not():
    assert not source_is_han_kana(EN)


def test_an_english_sentence_quoting_japanese_is_not():
    """The share threshold exists so a book that quotes a Japanese title does
    not inherit a rule written for a Japanese book. Same threshold, same reason,
    as `_expansion_ceiling`."""
    assert not source_is_han_kana(
        'The volume was titled 月が導く異世界道中 and ran to four hundred pages '
        'of ordinary English prose about it, chapter after chapter.')


def test_markup_and_markers_do_not_dilute_the_answer():
    """The sample is raw marked HTML — ASCII tags and ⟦Pn⟧ markers. Only
    letters are counted, so they cannot tip a Japanese chapter to Latin."""
    marked = ('⟦P0⟧<p class="calibre2">' + JA + '</p>⟦/P0⟧'
              '⟦P1⟧<span class="rvts">' + JA + '</span>⟦/P1⟧')
    assert source_is_han_kana(marked)


def test_empty_and_letterless_input_answers_false():
    for text in ("", "   ", "123 — 456", "<img src='x.jpg'/>"):
        assert not source_is_han_kana(text), text


def test_guidance_is_returned_only_for_a_han_kana_source():
    assert ruby_guidance_for(JA) == RUBY_GUIDANCE
    assert ruby_guidance_for(EN) == ""
    assert ruby_guidance_for("") == ""


# ── What the sentence must and must not say ─────────────────────────────────

def test_the_guidance_spares_a_translators_gloss():
    """73 of 82 surviving ruby elements were a romanisation beside a
    translation. "Delete all ruby" would have destroyed every one."""
    assert "Keep a ruby only where" in RUBY_GUIDANCE
    for word in ("romanised", "drop"):
        assert word in RUBY_GUIDANCE, word


def test_the_guidance_names_the_tag_it_is_about():
    assert "<ruby>" in RUBY_GUIDANCE and "<rt>" in RUBY_GUIDANCE


# ── The cache-prefix invariant, on both paths ───────────────────────────────

def test_batch_prompt_for_a_latin_source_is_byte_identical_to_the_legacy_one():
    legacy = bp._build_system_prompt("Swedish", None, "")
    with_sample = bp._build_system_prompt("Swedish", None, "", source_sample=EN)
    assert with_sample == legacy
    # …and equality alone would still hold if the guidance were unconditional
    # (both sides would carry it), which is exactly the mistake that costs every
    # existing user their cached prefix. Assert its absence, not just equality.
    assert "ruby" not in legacy.lower()


def test_realtime_prompt_for_a_latin_source_is_byte_identical_to_the_legacy_one():
    legacy = _build_system("Swedish", None, "")
    with_sample = _build_system("Swedish", None, "", source_sample=EN)
    assert with_sample == legacy
    assert "ruby" not in legacy.lower()


def test_batch_prompt_for_a_japanese_source_carries_the_guidance():
    p = bp._build_system_prompt("English", None, "", source_sample=JA)
    assert RUBY_GUIDANCE in p
    assert RUBY_GUIDANCE not in bp._build_system_prompt("English", None, "")


def test_realtime_prompt_for_a_japanese_source_carries_the_guidance():
    p = _build_system("English", None, "", source_sample=JA)
    assert isinstance(p, str) and RUBY_GUIDANCE in p


def test_the_realtime_guidance_rides_in_the_STABLE_prefix():
    """`_build_system` splits into (stable, dynamic) when a previous-chapter
    summary or a retry suffix is present. The guidance is a property of the
    book, not of the call, so it must be in the half that gets cached."""
    stable, dynamic = _build_system("English", None, "a previous chapter ending",
                                    source_sample=JA)
    assert RUBY_GUIDANCE in stable
    assert RUBY_GUIDANCE not in dynamic


def test_the_prefix_does_not_move_between_chapters_of_one_book():
    """Two different chapters of the same Japanese book must produce the same
    stable prefix, or the caching this rides in is worse than not having it."""
    ch1 = _build_system("English", None, "", source_sample=JA)
    ch2 = _build_system("English", None, "",
                        source_sample="彼はショウゲツさんに応えた。轟音が周囲を満たす。")
    assert ch1 == ch2


# ── The wiring ───────────────────────────────────────────────────────────────

def test_every_batch_submit_passes_a_source_sample():
    """Four provider submit functions build the prompt. One that forgot the
    sample would silently ship the un-corrected prompt for that provider only."""
    src = inspect.getsource(bp)
    assert src.count("_build_system_prompt(") == 1 + 4, (
        "a call site was added or removed — check it passes source_sample")
    assert src.count("source_sample=sample_source_text(chapters)") == 4


def test_the_sample_is_capped_and_reads_the_marked_text():
    chapters = [{"marked_text": JA * 500}, {"marked_text": EN * 500}]
    sample = bp.sample_source_text(chapters, limit=100)
    assert len(sample) == 100
    assert sample.startswith(JA[:10])


def test_the_sample_survives_a_chapter_with_no_marked_text():
    """`extract_chapter_markers` returns "" for a chapter of image plates."""
    assert bp.sample_source_text([{"marked_text": ""}, {"marked_text": JA}])
    assert bp.sample_source_text([{}]) == ""
    assert bp.sample_source_text([]) == ""


def test_realtime_derives_the_sample_from_the_chapters_own_blocks():
    src = inspect.getsource(__import__("app.translator", fromlist=["x"]))
    assert 'source_sample = " ".join(b["html"] for b in translatable_blocks' in src
    assert src.count("source_sample=source_sample") >= 4, (
        "the split-retry path forwards it too, or a half-batch loses the rule")
