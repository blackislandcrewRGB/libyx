"""Emphasis the translation dropped, put back where it is unambiguous.

870 blocks in 31 delivered books drop at least one emphasis element (1 391
spans). Most of that is out of reach: 1 251 of the spans wrap text the
translation legitimately rewrote, and re-emphasising the right target-language
words is alignment, which D-364 already refused to guess at.

What IS reachable is emphasis on text that survives verbatim — foreign terms,
publication titles, maths variables. 68 spans, 4.9 %, every one hand-read
against its source before this shipped.

The cases below are real, taken from the library sweep. No LLM calls.
"""
from __future__ import annotations

from app.translator import restore_lost_emphasis


def test_foreign_term_carried_through_verbatim():
    """The River of Salt: the Portuguese term survives, its italics do not."""
    before = ("Floods—including the yearly river surge known as "
              "<i>pororoca,</i> or “long shout”—can reach…")
    after = ("Floder – däribland den årliga högvattenvågen pororoca, "
             "som rullar in över åkrarna varje vår…")
    assert "<i>pororoca,</i>" in restore_lost_emphasis(before, after)


def test_publication_title_is_restored():
    before = 'the <em class="calibre12">Oxford English Dictionary</em> had no word'
    after = "Ordet fanns inte – Oxford English Dictionary hade det inte"
    out = restore_lost_emphasis(before, after)
    assert '<em class="calibre12">Oxford English Dictionary</em>' in out


def test_source_element_and_its_attributes_are_reused():
    """A book's own class must survive — not be replaced by a generic tag."""
    before = 'the <i class="char-i">Wager</i> affair'
    after = "den så kallade Wager-affären"
    assert '<i class="char-i">Wager</i>' in restore_lost_emphasis(before, after)


def test_translated_emphasis_is_not_a_loss():
    """`<i>eighty</i>` -> `<i>åttio</i>` is a translation. Nothing to restore,
    and nothing may be touched."""
    before = "a baker who retired <i>eighty</i> weeks ago?"
    after = "en bagare som slutade för <i>åttio</i> veckor sedan?"
    assert restore_lost_emphasis(before, after) == after


def test_ambiguous_match_is_left_alone():
    """Two candidate sites and no way to choose — do nothing rather than guess."""
    before = "the <i>Independent</i> reported that the paper was sold"
    after = "Independent rapporterade att Independent hade sålts"
    assert restore_lost_emphasis(before, after) == after


def test_text_inside_a_longer_word_is_left_alone():
    """`<i>buriti</i> palms` -> `buritipalmer`. Italicising part of a Swedish
    compound is a typographic judgement call, so it is not made."""
    before = "behind tall reeds and <i>buriti</i> palms, nettles and willows"
    after = "bakom hög vass och buritipalmer, nässlor och pilträd"
    assert restore_lost_emphasis(before, after) == after


def test_emphasis_is_never_nested_inside_emphasis():
    """The source split `<i>60</i> Minutes`; the translation emphasised the
    whole title. The count says one is missing, but the reader already has it."""
    before = 'joined <i>60</i> Minutes and promised'
    after = 'gick med i <span class="i">60 Minutes</span> och lovade'
    assert restore_lost_emphasis(before, after) == after


def test_punctuation_only_emphasis_is_skipped():
    before = 'gnashing of teeth.<span class="italic">”</span>'
    after = 'tandagnisslan.”'
    assert restore_lost_emphasis(before, after) == after


def test_visible_text_is_never_altered():
    """The one property that makes this safe to run on every block."""
    import re
    before = ('Rios <em class="calibre12">favelas</em> are no more governed '
              'than <i>Z</i> was found')
    after = "Rios favelas styrs inte mer än Z hittades"
    out = restore_lost_emphasis(before, after)
    assert re.sub(r"<[^>]+>", "", out) == re.sub(r"<[^>]+>", "", after)
    assert out != after  # …and it did do the work


def test_block_without_emphasis_is_returned_unchanged():
    before = "A plain paragraph with no markup at all."
    after = "Ett vanligt stycke helt utan markup."
    assert restore_lost_emphasis(before, after) is after


def test_running_twice_changes_nothing_the_second_time():
    before = "the <i>saudade</i> the Portuguese speak of"
    after = "den saudade portugiserna talar om"
    once = restore_lost_emphasis(before, after)
    assert restore_lost_emphasis(before, once) == once
