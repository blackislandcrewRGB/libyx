"""Text that sat in no block gets an element of its own — and nothing else moves.

`app.stranded_runs.wrap_stranded_runs` is the Tier 3 of
docs/STRANDED_TEXT_INVESTIGATION.md (D-563). It closes the two classes D-561
left open — a block's own text above a nested block, and a novel typeset in
`<pre>` — plus the reported Japanese book's bare sentences between paragraphs,
by wrapping each stranded RUN in an inline `<span data-libyx-run="1">` rather
than a `<p>`. What these tests pin, in order:

  * the shapes it must reach, and what it must leave alone;
  * the two invariants that made the `<p>` unshippable — text content is
    unchanged character for character, and the block count the pairing
    consumers compare is equal on both sides because BOTH finders wrap;
  * that batch and realtime now see the same blocks, so the drift signal of
    D-562 stays quiet;
  * the `<pre>` gate: a novel is split on blank lines, a code listing is
    not touched.
"""

from __future__ import annotations

from copy import deepcopy

from lxml import etree

from app.batch_marker import _find_leaves, extract_chapter_markers, reinsert_translations
from app.bilingual import apply_bilingual_expansion
from app.stranded_runs import (
    RUN_ATTR,
    VERBATIM_ATTR,
    TRANSLATABLE_TAGS,
    is_leaf_text_element,
    wrap_stranded_runs,
)
from app.translator import _VERBATIM_ATTR, _find_paragraphs, _parse_xhtml

XHTML = "http://www.w3.org/1999/xhtml"


def xhtml(body: str, *, ns: bool = True) -> bytes:
    xmlns = f' xmlns="{XHTML}"' if ns else ""
    return (
        f"<html{xmlns}><head><title>t</title></head><body>{body}</body></html>"
    ).encode("utf-8")


def parse(body: str, **kw):
    return _parse_xhtml(xhtml(body, **kw))


def local(el) -> str:
    return el.tag.split("}")[-1]


def body_html(root) -> str:
    body = next(el for el in root.iter() if local(el) == "body")
    return etree.tostring(body, encoding="unicode")


def leaf_tags(body: str) -> list[str]:
    return [local(el) for el in _find_leaves(parse(body))]


def realtime_tags(body: str) -> list[str]:
    # Text-bearing blocks only: the realtime `//p` arm also matches an empty
    # spacer paragraph, which the batch leaf rule never lists — the D-562
    # drift signal drops those for the same reason.
    return [
        local(el) for el in _find_paragraphs(parse(body))
        if local(el) != "title" and "".join(el.itertext()).strip()
    ]


PROSE = "She read the same paragraph four times without taking any of it in."


# ── the shapes it reaches ────────────────────────────────────────────────────

def test_a_list_items_own_text_above_a_nested_list():
    body = f"<ul><li>Intro<ul><li>{PROSE}</li></ul></li></ul>"
    root = parse(body)
    assert wrap_stranded_runs(root) == 1
    assert body_html(root).count(f'<span {RUN_ATTR}="1">Intro</span>') == 1
    assert leaf_tags(body) == ["span", "li"]


def test_a_bare_sentence_between_two_paragraphs():
    # The reported book: a <ruby> and its tail, straight in <body>.
    body = (
        "<p>「なんか、凄く失礼な視線を感じる気がするわね？」</p>\n"
        "<ruby>綺麗<rt>きれい</rt></ruby>っていうより可愛い。\n"
        "<p>　オーバーオールの服装も…</p>"
    )
    elements, marked, _root = extract_chapter_markers(xhtml(body))
    assert [local(e) for e in elements] == ["p", "span", "p"]
    assert "⟦P1⟧<ruby>綺麗<rt>きれい</rt></ruby>っていうより可愛い。⟦/P1⟧" in marked


def test_prose_between_spacer_paragraphs_with_inline_markup():
    # The River of Silence: every paragraph is loose body text between empty
    # spacer <p>s, with <i> inside.
    body = (
        '<p class="s"> </p>\n<i>Title</i> is not an ordinary biography. She pays.'
        '<p class="s"> </p>\nSecond quote here.<p class="s"> </p>'
    )
    elements, marked, _root = extract_chapter_markers(xhtml(body))
    assert [local(e) for e in elements] == ["span", "span"]
    assert "⟦P0⟧<i>Title</i> is not an ordinary biography. She pays.⟦/P0⟧" in marked
    assert "⟦P1⟧Second quote here.⟦/P1⟧" in marked


def test_loose_text_in_a_section_and_in_a_non_leaf_div():
    assert leaf_tags(f"<section>{PROSE}</section>") == ["span"]
    assert leaf_tags(f"<div>Lead in.<p>{PROSE}</p></div>") == ["span", "p"]


def test_works_without_the_xhtml_namespace():
    root = parse(f"<section>{PROSE}</section>", ns=False)
    assert wrap_stranded_runs(root) == 1
    assert root.find(".//span").get(RUN_ATTR) == "1"


# ── what it leaves alone ─────────────────────────────────────────────────────

def test_a_leaf_is_never_wrapped_inside():
    # A paragraph's inline markup is its own inner HTML; no span inside it.
    for body in (
        f"<p>{PROSE} <em>{PROSE}</em></p>",
        f'<p class="c2"><span>{PROSE}</span><span><p class="c4"/></span></p>',   # Umbra
        f"<li>{PROSE}</li>",
    ):
        root = parse(body)
        assert wrap_stranded_runs(root) == 0, body
        assert RUN_ATTR not in body_html(root)


def test_whitespace_anchors_and_lone_punctuation_stay_as_they_are():
    for body in (
        '<p>One.</p><a id="ch76"> </a> <p>Two.</p>',
        "<p>One.</p>\n\n<p>Two.</p>",
        "<p>One.</p>\x93<p>Two.</p>",
        '<p>One.</p><img src="x.png"/><p>Two.</p>',
    ):
        root = parse(body)
        before = body_html(root)
        assert wrap_stranded_runs(root) == 0, body
        assert body_html(root) == before


def test_head_svg_math_and_verbatim_are_skipped():
    root = parse(
        f'<svg xmlns="http://www.w3.org/2000/svg"><text>{PROSE}</text></svg>'
        f'<section {VERBATIM_ATTR}="1">{PROSE}</section>'
        f"<section>{PROSE}</section>"
    )
    assert wrap_stranded_runs(root) == 1
    spans = [el for el in root.iter() if el.get(RUN_ATTR)]
    assert [local(s.getparent()) for s in spans] == ["section"]
    assert spans[0].getparent().get(VERBATIM_ATTR) is None


def test_verbatim_attribute_matches_the_translators():
    assert VERBATIM_ATTR == _VERBATIM_ATTR


def test_an_inline_element_holding_a_block_is_a_delimiter_not_a_member():
    # <span> wrapping a real <p>: the span cannot ride inside a run (that would
    # send the paragraph twice), so the run ends at it and the walk goes in.
    body = f"<section>Lead.<span><p>{PROSE}</p>Trail.</span></section>"
    assert leaf_tags(body) == ["span", "p", "span"]
    root = parse(body)
    wrap_stranded_runs(root)
    html = body_html(root)
    assert f'<span {RUN_ATTR}="1">Lead.</span>' in html
    assert f'<span {RUN_ATTR}="1">Trail.</span>' in html


# ── the two invariants ───────────────────────────────────────────────────────

CASES = [
    f"<ul><li>Intro<ul><li>{PROSE}</li></ul></li></ul>",
    f"<p>{PROSE}</p>\nLoose sentence.\n<p>{PROSE}</p>",
    f"<pre>{PROSE}\n{PROSE}\n\n{PROSE}\n\n\n   {PROSE}\n</pre>",
    f'<p class="s"> </p>\n<i>Title</i> is a book. <b>Bold</b> end.<p class="s"> </p>',
    f"<section>{PROSE}</section><div>Lead<p>{PROSE}</p>Tail</div>",
]


def test_text_content_is_unchanged_character_for_character():
    for body in CASES:
        root = parse(body)
        before = "".join(root.itertext())
        wrap_stranded_runs(root)
        assert "".join(root.itertext()) == before, body


def test_idempotent():
    for body in CASES:
        root = parse(body)
        first = wrap_stranded_runs(root)
        assert first >= 1, body
        snapshot = body_html(root)
        assert wrap_stranded_runs(root) == 0, body
        assert body_html(root) == snapshot


def test_leaves_never_nest_and_every_leaf_has_text():
    for body in CASES:
        leaves = _find_leaves(parse(body))
        ids = {id(el) for el in leaves}
        for el in leaves:
            assert not any(id(a) in ids for a in el.iterancestors()), body
            assert "".join(el.itertext()).strip(), body


def test_bilingual_pairing_holds_across_a_fresh_source_parse():
    # The invariant D-561 protected: bilingual parses the SOURCE fresh and
    # pairs it by index with the translated chapter. Both go through
    # `_find_paragraphs`, both get wrapped, counts agree — and the run is
    # duplicated like any other block instead of the chapter dropping to
    # monolingual.
    for body in CASES:
        source = xhtml(body)
        elements, marked, root = extract_chapter_markers(source)
        translated_root, _new, missing = reinsert_translations(
            root, elements, {i: f"T{i}" for i in range(len(elements))},
        )
        assert missing == [], body
        translated = etree.tostring(translated_root, encoding="utf-8")
        out = apply_bilingual_expansion(source, translated, css_href="x.css")
        assert b"libyx-original" in out, body
        n_src = len(_find_paragraphs(_parse_xhtml(source)))
        n_out = len([
            el for el in _find_paragraphs(_parse_xhtml(out))
            if "libyx-original" not in (el.get("class") or "")
        ])
        assert n_src == n_out, body


# ── batch and realtime agree ─────────────────────────────────────────────────

def test_batch_and_realtime_reach_the_same_blocks():
    for body in CASES:
        assert leaf_tags(body) == realtime_tags(body), body


def test_reinsert_writes_the_translation_into_the_run():
    body = f"<p>{PROSE}</p>\nLoose sentence.\n<p>{PROSE}</p>"
    elements, _marked, root = extract_chapter_markers(xhtml(body))
    translated_root, _new, missing = reinsert_translations(
        root, elements, {0: "A", 1: "<em>B</em>", 2: "C"},
    )
    assert missing == []
    html = body_html(translated_root)
    assert f'<span {RUN_ATTR}="1"><em>B</em></span>' in html
    assert "Loose sentence" not in html


# ── the <pre> gate ───────────────────────────────────────────────────────────

def test_a_pre_novel_is_split_on_blank_lines_and_the_gaps_survive():
    body = f"<pre>{PROSE}\nsecond line\n\n{PROSE}\n\n\n   {PROSE}\n</pre>"
    root = parse(body)
    assert wrap_stranded_runs(root) == 3
    html = body_html(root)
    assert html.count(f'<span {RUN_ATTR}="1" style="white-space:pre-wrap">') == 3
    assert "</span>\n\n<span" in html            # the gap is back, outside the runs
    assert "</span>\n\n\n   <span" in html
    assert f"{PROSE}\nsecond line</span>" in html  # a single newline stays inside
    leaves = _find_leaves(root)
    assert max(len("".join(el.itertext())) for el in leaves) < 2 * len(PROSE) + 20


def _wrapped(text: str, width: int = 72) -> str:
    """Hard-wrap to a margin, the way a <pre> book is typeset."""
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


def test_long_hard_wrapped_prose_passes_the_shape_test():
    # >= 20 lines, so the wrap-tightness rule actually applies rather than
    # falling back. Machine-wrapped prose measures 0.94-0.96 against a
    # threshold of 0.85.
    body = "<pre>" + "\n\n".join(_wrapped(PROSE * 6) for _ in range(4)) + "</pre>"
    root = parse(body)
    assert wrap_stranded_runs(root) == 4


# Verse and a string listing, with the line-length variance that is the actual
# signal — real poetry mixes titles, half-lines and long lines, and a real UI
# string file mixes "OK" with a sentence. Both measured on the real thing by
# scripts/diag/pre_gate_calibration.py (0.03-0.04 and 0.32 tightness); these
# fixtures are that shape, not that text.
_VERSE = """TO LIBERTY

Slowly you wander through the sleepless streets.
From your sad brow
gone is the former ray
that called us toward love and shining heights.

A fountain harmonious and high;
it plashes,
it quivers, convoking
mirages of lands undescribed and never yet seen by any waking eye.

Around it there noiselessly hover,
immerged in its silvery spray,
dragonflies,
their wings in a sparkling counterpoint to the magic display.

THE FOUNTAIN

The fountain, loftily floating its wondrous, its silvery voice,
plashes,
and quivers,
convoking mirages of love and of loss.

A day like any other. Memory dozed.
A picture in a school anthology:
an India invisible I rule,
amid grandees of times Elizabethan,
a street photographer in laic life,
and now there rolls in, as on casters, a wave."""


def test_verse_is_left_alone_although_it_reads_as_prose_to_a_symbol_count():
    # The measured hole in the pre-D-564 gate: a poem carries almost no symbol
    # characters — one real collection measured BELOW the <pre> novels — and
    # merging its lines into a paragraph destroys the only thing a poem has.
    from app.stranded_runs import _PRE_SYMBOLS_PER_KCHAR_MAX, _SYMBOL_RE
    density = (1000.0 * len(_SYMBOL_RE.findall(_VERSE))
               / len("".join(_VERSE.split())))
    assert density <= _PRE_SYMBOLS_PER_KCHAR_MAX     # the symbol gate passes it
    assert wrap_stranded_runs(parse(f"<pre>{_VERSE}</pre>")) == 0   # the shape test does not


def test_a_listing_of_natural_language_strings_is_left_alone():
    # The technical-book risk D-563 could not test for want of such a book: a
    # JSON file of UI strings reads as prose to a symbol count (13.6 per 1 000
    # measured on this repository's own en.json) and had 259 of its lines
    # merged into one block before the shape test existed.
    strings = [
        "Cancel", "Translate this book", PROSE, "Retry", PROSE[:30], PROSE * 2,
        "OK", "Choose a provider", PROSE[:45], "Settings saved", PROSE, "Done",
        "Add to pile", PROSE * 2, "Fetch pictures", PROSE[:38], "Close", PROSE,
        "Estimate cost", PROSE[:52], "Back", PROSE * 2, "Send to device",
        PROSE[:25], "Open",
    ]
    body = "{\n" + "\n".join(
        f'  "ui.key{i}.label": "{v}",' for i, v in enumerate(strings)
    ) + "\n}"
    assert wrap_stranded_runs(parse(f"<pre>{body}</pre>")) == 0


def test_a_short_pre_falls_back_to_the_symbol_test():
    # Under 20 lines the ratio is noise, so the shape test abstains rather than
    # guessing — a <pre> that small can lose little either way.
    body = f"<pre>{PROSE}\n\n{PROSE}</pre>"
    assert wrap_stranded_runs(parse(body)) == 2


def test_a_code_listing_is_not_reconstructed():
    code = (
        "def f(x):\n    return {x: [1, 2]};\n\n"
        "print(f(3))  # ok == (1)\n" * 20
    )
    root = parse(f"<pre>{code}</pre>")
    assert wrap_stranded_runs(root) == 0
    assert leaf_tags(f"<pre>{code}</pre>") == []


def test_a_pre_that_is_a_minority_of_the_chapter_is_left_alone():
    # Prose-shaped, but the chapter is the paragraphs around it; the <pre> is
    # a quotation or a listing, not the book.
    body = f"<p>{PROSE * 4}</p><pre>{PROSE}</pre><p>{PROSE * 4}</p>"
    assert leaf_tags(body) == ["p", "p"]


def test_the_pre_gate_is_judged_over_the_whole_document():
    # Evensong: a chapter is several consecutive <pre> blocks, none of them the
    # majority alone. Together they are the chapter.
    body = "".join(f"<pre>{PROSE}\n\n{PROSE}</pre>" for _ in range(4))
    assert leaf_tags(body) == ["span"] * 8


def test_a_pre_novel_is_not_reported_as_non_prose_but_a_listing_still_is():
    from app.translatability import assess_book
    novel = xhtml("<pre>" + "\n\n".join([PROSE] * 40) + "</pre>")
    code = xhtml("<pre>" + "def f(x):\n    return {x: [1, 2]};\n" * 40 + "</pre>")
    assert assess_book([("c1", "t/c1.xhtml", novel)], landmarks_map={}).nonprose_ratio == 0.0
    assert assess_book([("c1", "t/c1.xhtml", code)], landmarks_map={}).nonprose_ratio > 0.9


# ── the leaf rule moved, unchanged ───────────────────────────────────────────

def test_leaf_rule_admits_the_run_span_and_nothing_else_inline():
    root = parse(f"<section>{PROSE}<span>{PROSE}</span></section>")
    wrap_stranded_runs(root)
    run = next(el for el in root.iter() if el.get(RUN_ATTR))
    plain = next(el for el in root.iter() if local(el) == "span" and not el.get(RUN_ATTR))
    assert is_leaf_text_element(run)
    assert not is_leaf_text_element(plain)
    assert "span" not in TRANSLATABLE_TAGS


def test_a_deep_copy_keeps_the_runs():
    root = parse(CASES[0])
    wrap_stranded_runs(root)
    assert wrap_stranded_runs(deepcopy(root)) == 0
