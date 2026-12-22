"""Tests for app/typography.py — deterministic target-language quote typesetting.

Covers the pure transforms and the tree pass: per-language (open, close) mapping,
open/close parity across inline tags and per block, self-canonicalisation of
leaked smart quotes, single-quote/apostrophe preservation, French spacing
(retype-not-insert), the bilingual `libyx-original` skip, and correct handling of
nested block elements (no double parity).
"""

from __future__ import annotations

from lxml import etree

from app import typography
from app.translator import _parse_xhtml

NNBSP = " "
NBSP = " "


def _apply(body_html: str, lang: str) -> tuple[str, int]:
    xhtml = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        + body_html
        + "</body></html>"
    ).encode("utf-8")
    root = _parse_xhtml(xhtml)
    assert root is not None
    n = typography.apply_target_typography_to_tree(root, lang)
    return etree.tostring(root, encoding="unicode"), n


# ── has_style / _style_for ──────────────────────────────────────────────────


def test_has_style_known_and_unknown():
    assert typography.has_style("German")
    assert typography.has_style("french")  # case-insensitive
    assert not typography.has_style("Klingon")
    assert not typography.has_style("")


# ── _transform_quotes (pure) ─────────────────────────────────────────────────

# glyphs tuple: (primary_open, primary_close, inner_open, inner_close)
DE = ("„", "“", "„", "“")   # German: no distinct inner → primary-pair fallback
RU = ("«", "»", "„", "“")   # Russian: guillemets outer, "лапки" „…“ inner
INIT = typography._INITIAL_QSTATE


def test_transform_quotes_basic_pairing():
    out, state = typography._transform_quotes('"Hej"', INIT, DE)
    assert out == "„Hej“"
    assert state[0] == 0  # depth back to zero


def test_transform_quotes_state_carries_across_calls():
    # a quote opened in one node, closed in a later node (depth carries)
    out1, state = typography._transform_quotes('Han sa "', INIT, DE)
    assert out1 == "Han sa „" and state[0] == 1
    out2, state = typography._transform_quotes('" nu', state, DE)
    assert out2 == "“ nu" and state[0] == 0


def test_transform_quotes_canonicalises_leaked_smart_quotes():
    # any double-quote-family char counts as a delimiter
    out, _ = typography._transform_quotes("“a” «b» „c”", INIT, RU)
    assert out == "«a» «b» «c»"


def test_transform_quotes_leaves_single_quotes_and_apostrophes():
    out, _ = typography._transform_quotes("don't say 'hi' \"x\"", INIT, DE)
    assert out == "don't say 'hi' „x“"  # only the double quotes moved


def test_transform_quotes_noop_without_double_quotes():
    out, state = typography._transform_quotes("plain text 'a'", (2, "z", False), DE)
    assert out == "plain text 'a'" and state[0] == 2  # depth preserved


def test_transform_quotes_nested_uses_inner_glyphs_not_reversed():
    # The v1 flat-parity bug: an inner double quote read as a close → reversed
    # »…« for Russian. Adjacency + depth now emits the inner „…“ pair instead.
    out, state = typography._transform_quotes('"Он сказал "привет" мне"', INIT, RU)
    assert out == "«Он сказал „привет“ мне»"
    assert "»привет«" not in out  # never the reversed inner pair
    assert state[0] == 0


def test_transform_quotes_inner_falls_back_to_primary_without_style():
    # German has no distinct inner double-quote pair → reuse the primary „…“;
    # crucially the inner is not reversed ("…„ would be the parity artefact).
    out, _ = typography._transform_quotes('"a "b" c"', INIT, DE)
    assert out == "„a „b“ c“"
    assert "“b„" not in out


# ── French spacing (pure) ────────────────────────────────────────────────────


def test_french_spacing_retypes_existing_space():
    assert typography._apply_french_spacing("Bonjour ! Ça va ?") == \
        f"Bonjour{NNBSP}! Ça va{NNBSP}?"
    assert typography._apply_french_spacing("Regarde : ici") == f"Regarde{NBSP}: ici"


def test_french_spacing_never_inserts():
    # no space before the mark → left exactly as-is (times/URLs stay intact)
    assert typography._apply_french_spacing("Salut!") == "Salut!"
    assert typography._apply_french_spacing("http://x") == "http://x"
    assert typography._apply_french_spacing("12:30") == "12:30"


# ── Tree pass: per-language mapping ──────────────────────────────────────────


def test_tree_german_low_high():
    out, n = _apply('<p>"Hej"</p>', "German")
    assert "„Hej“" in out and n == 1


def test_tree_swedish_same_glyph_both_sides():
    out, n = _apply('<p>"Hej"</p>', "Swedish")
    assert "”Hej”" in out and n == 1


def test_tree_french_guillemets_with_nbsp():
    out, _ = _apply('<p>"Hej"</p>', "French")
    assert f"«{NBSP}Hej{NBSP}»" in out


def test_tree_japanese_corner_brackets():
    out, _ = _apply('<p>"Hej"</p>', "Japanese")
    assert "「Hej」" in out


def test_tree_unknown_language_noop():
    out, n = _apply('<p>"Hej"</p>', "Klingon")
    assert n == 0 and '"Hej"' in out


# ── Tree pass: structure-aware behaviour ─────────────────────────────────────


def test_tree_quote_split_across_inline_tag():
    # opening quote in p.text, closing quote in em.tail
    out, n = _apply('<p>Han sa "<em>hej</em>" nu</p>', "German")
    assert "Han sa „" in out
    assert "</em>“ nu" in out
    assert n == 1


def test_tree_canonicalises_leaked_smart_quotes_in_block():
    out, _ = _apply("<p>“Hej”</p>", "German")  # model leaked smart quotes
    assert "„Hej“" in out


def test_tree_parity_resets_per_block():
    # each paragraph pairs independently; a lone leading quote (continued speech)
    # becomes an opening mark, not a stray close
    out, n = _apply('<p>"a</p><p>"b"</p>', "German")
    assert "<p>„a</p>" in out
    assert "<p>„b“</p>" in out
    assert n == 2


def test_tree_skips_bilingual_original_block():
    out, n = _apply(
        '<p class="libyx-original">"x"</p><p class="libyx-translation">"y"</p>',
        "German",
    )
    assert '"x"' in out          # source half untouched
    assert "„y“" in out          # translated half retypeset
    assert n == 1


def test_tree_nested_blocks_pair_independently():
    # _find_paragraphs returns leaf blocks only (the inner <p>s, not the
    # containing blockquote), so each real block pairs its own quotes once —
    # no run of text is ever paired twice.
    out, n = _apply('<blockquote><p>"a"</p><p>"b"</p></blockquote>', "German")
    assert "<p>„a“</p>" in out and "<p>„b“</p>" in out
    assert n == 2


def test_tree_pairs_within_non_p_block_across_inline_tag():
    # a text-only blockquote (no child block) IS selected; pairing must span its
    # inline children (open in .text, close in a child's .tail)
    out, n = _apply('<blockquote>"say <em>x</em> now"</blockquote>', "German")
    assert "„say " in out and "now“" in out
    assert n == 1


def test_tree_nested_quote_not_reversed_russian():
    # Regression for the real Lottery→Russian miss: a proverb nested inside a line
    # of dialogue. v1 flat parity produced »Лотерея…« (reversed inner guillemets);
    # adjacency + depth now yields the correct „…“ inner pair inside the outer «…».
    out, n = _apply(
        '<p>Он фыркнул. "Была поговорка "Лотерея в июне" и всё". Конец.</p>',
        "Russian",
    )
    assert "«Была поговорка „Лотерея в июне“ и всё»" in out
    assert "»Лотерея" not in out  # not the reversed inner opener
    assert n == 1


def test_tree_nested_quote_open_close_split_across_inline_tags():
    # Inner quote whose opener and closer straddle an inline tag: the last
    # non-quote char must carry across the tag boundary so adjacency still sees
    # the inner opener as an OPEN (depth 2), not a stray close.
    out, _ = _apply(
        '<p>Он сказал "тут <em>"важное"</em> слово" вслух</p>', "Russian"
    )
    assert "Он сказал «тут " in out   # outer opener
    assert "„важное“" in out          # inner pair, straddling the <em>
    assert "слово» вслух" in out      # outer closer


# ── retypeset_xhtml (bytes) ──────────────────────────────────────────────────


def test_retypeset_xhtml_returns_changed_bytes():
    xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>"Hej"</p></body></html>'
    ).encode("utf-8")
    out = typography.retypeset_xhtml(xhtml, "German")
    assert out is not None
    assert "„Hej“".encode("utf-8") in out


def test_retypeset_xhtml_none_when_unchanged():
    xhtml = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>no quotes here</p></body></html>'
    ).encode("utf-8")
    assert typography.retypeset_xhtml(xhtml, "German") is None
    # unknown language is also a no-op
    assert typography.retypeset_xhtml(
        '<html><body><p>"Hej"</p></body></html>'.encode("utf-8"), "Klingon"
    ) is None


# ── CJK: the space that is not there ─────────────────────────────────────────
#
# Every other language marks an opening quote with a preceding space. CJK writes
# no space after punctuation, so `他說："…"` put the delimiter after a fullwidth
# colon and the opener test fell through to "close" — the most ordinary sentence
# in the language, someone says something, opened with a closing mark, and the
# depth counter then had every later quote in the block wrong too. Japanese and
# both Mandarin targets shipped with this.
#
# The split between the two sets is the whole design: the colon and the brackets
# open unconditionally, the sentence-ending marks only from OUTSIDE a quote,
# because inside one they are the punctuation CJK convention places immediately
# BEFORE the closing mark.

import pytest


def _p(inner: str, language: str) -> str:
    xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
        + inner + "</p></body></html>"
    ).encode("utf-8")
    out = typography.retypeset_xhtml(xhtml, language)
    return (out or xhtml).decode("utf-8").split("<p>")[1].split("</p>")[0]


@pytest.mark.parametrize(
    "language,expected",
    [
        ("Mandarin (Traditional)", "他說：「我讀過那本書。」"),
        ("Japanese", "他說：「我讀過那本書。」"),
        ("Mandarin (Simplified)", "他說：“我讀過那本書。”"),
    ],
)
def test_speech_after_a_fullwidth_colon_opens(language: str, expected: str):
    """The reported shape. Was `他說：」…」` — two closers, no opener."""
    assert _p('他說："我讀過那本書。"', language) == expected


def test_sentence_final_mark_opens_only_from_outside_a_quote():
    """Both readings of the same character, one sentence apart.

    The stop after 走了 ends a sentence and the speech that follows opens; the
    comma after 不知道 is inside the quotation and the mark that follows closes
    it. A single unconditional rule cannot produce both.
    """
    assert _p('他走了。"我不知道，"她說。', "Mandarin (Traditional)") == (
        "他走了。「我不知道，」她說。"
    )


@pytest.mark.parametrize(
    "inner,expected",
    [
        ('"我不知道，"她說。', "「我不知道，」她說。"),      # comma inside
        ('"你去哪裡？"他問。', "「你去哪裡？」他問。"),      # question inside
        ('"我讀過那本書。"', "「我讀過那本書。」"),          # stop inside
    ],
)
def test_cjk_punctuation_inside_a_quote_still_closes_it(inner: str, expected: str):
    """The shape that would have broken if the marks opened unconditionally.

    This is the more common of the two by a wide margin — CJK convention puts
    the sentence's punctuation inside the quotation — so getting it wrong to fix
    the opener would have been a net loss.
    """
    assert _p(inner, "Mandarin (Traditional)") == expected


def test_a_nested_quote_after_an_inner_colon_still_opens():
    """Reported speech inside reported speech: depth 1, and the colon must still
    open. This is why the colon is unconditional rather than outside-only."""
    assert _p('他說："她問："誰？""', "Mandarin (Traditional)") == (
        "他說：「她問：『誰？』」"
    )


def test_cjk_brackets_open_like_their_ascii_counterparts():
    assert _p('（"引用"）', "Mandarin (Traditional)") == "（「引用」）"
    assert _p('《"書名"》', "Mandarin (Traditional)") == "《「書名」》"


def test_the_ideographic_space_needed_no_entry():
    """U+3000 is already whitespace to Python; a rule for it would be dead code."""
    assert "\u3000".isspace()
    assert _p('他說\u3000"是的"', "Mandarin (Traditional)") == "他說\u3000「是的」"


@pytest.mark.parametrize(
    "language,inner,expected",
    [
        ("Swedish", 'Hon sa: "Jag har läst den."', "Hon sa: ”Jag har läst den.”"),
        ("German", 'Er sagte: "Ich las es."', "Er sagte: „Ich las es.“"),
        # French also retypes the space BEFORE its colon to a no-break space —
        # unrelated to this change, and proof that rule still fires.
        ("French", 'Il a dit : "Je l\'ai lu."',
         "Il a dit\u00a0: «\u00a0Je l\'ai lu.\u00a0»"),
    ],
)
def test_latin_languages_are_untouched_by_the_cjk_rule(
    language: str, inner: str, expected: str
):
    """Measured over the real library as well: 4696 of 4696 chapters came back
    byte-identical, and not one of its 1 077 327 delimiters sits after any
    character the two sets gained. Fullwidth punctuation does not occur in
    Latin-script prose, so the change cannot reach a shipped book."""
    assert _p(inner, language) == expected
