"""Bug-hunt findings P1–P4 — text post-processing (part 6).

All four are measured against the 2511 translated chapters in one real
library (153 398 double-quote delimiters, 1 842 asterisk pairs).

**P1** — `_OPEN_BEFORE` treated a dash or ellipsis before a quote as an opener
at any nesting depth. Inside an open quote that is interrupted speech, the
commonest shape in translated fiction: `"…annorlunda än—"`. It emitted an inner
OPENING glyph where the line ends, then left the block's depth stuck so every
later quote in it was wrong too. **1 513 misreads against 3 genuine nested
opens.**

**P2** — a delimiter sitting on a space is genuinely ambiguous from lookbehind
alone: it opens in `sa han: "hej"` and closes in `" 'Botten.' "`. Padding a
quotation with spaces appeared in 20 of 74 books. A narrow lookahead re-decided
176 delimiters and balanced 176 blocks **without unbalancing one**.

**P3** — bilingual expansion duplicated `<title>` into `<head>`, which takes
exactly one. Usually masked by `reinject_original_head` replacing the whole
head, but that bails whenever the source head is unreadable or empty (E5).

**P4** — the asterisk-pair regex bridged two unrelated single asterisks — a
pseudonym convention, a footnote marker, a `* * *` scene break — into one fake
emphasis pair spanning whole sentences. With italic in the aligned original,
rule 2 wraps that span and deletes both markers. **12 bridged against 1 830
real pairs.**
"""

from __future__ import annotations

from lxml import etree

from app.asterisk_normalize import (
    Action,
    _find_asterisk_pairs_with_positions,
    classify_paragraph,
)
from app.bilingual import apply_bilingual_expansion
from app.typography import _INITIAL_QSTATE, _transform_quotes

_NS = "http://www.w3.org/1999/xhtml"

# Distinct primary and inner glyphs, so a wrong choice is visible.
_G = ("«", "»", "„", "“")


def _q(text: str) -> str:
    return _transform_quotes(text, _INITIAL_QSTATE, _G)[0]


def _depth(text: str) -> int:
    return _transform_quotes(text, _INITIAL_QSTATE, _G)[1][0]


# ── P1: a dash before a quote closes it from inside ─────────────────────


def test_interrupted_speech_closes_the_quote() -> None:
    """The shape that motivated P1, straight from the library."""
    assert _q('"Är det verkligen så annorlunda än—"') == (
        "«Är det verkligen så annorlunda än—»"
    )
    assert _q('Eric sa: "Men du vet var—"') == "Eric sa: «Men du vet var—»"


def test_a_trailing_ellipsis_closes_the_quote() -> None:
    """452 of the 1 513 misreads were the ellipsis, not the dash."""
    assert _q('"Jag menar…" sa hon.') == "«Jag menar…» sa hon."


def test_interrupted_speech_leaves_the_block_balanced() -> None:
    """The knock-on cost: a stuck depth made every LATER quote in the block
    wrong too, which is why 1 697 blocks ended unbalanced on an even count."""
    text = '"Men du vet var—" Han teg. "Sedan gick hon."'
    assert _depth(text) == 0
    assert _q(text) == "«Men du vet var—» Han teg. «Sedan gick hon.»"


def test_a_dash_still_opens_a_quote_from_outside() -> None:
    """The rule keeps its job at depth 0 — the fallback there is 'close',
    which would emit a stray closing glyph and mirror the quotation."""
    assert _q('lättvindigt—"Vad vill Oponn mig?"') == (
        "lättvindigt—«Vad vill Oponn mig?»"
    )


def test_a_bracket_still_opens_at_any_depth() -> None:
    """Brackets were left in the unconditional set on purpose: `("citat")`
    reads the same inside a quote as outside it."""
    assert _q('("citat i parentes")') == "(«citat i parentes»)"
    assert _q('"han sa ("hej") och gick"') == "«han sa („hej“) och gick»"


# ── P2: a space before a closing quote ──────────────────────────────────


def test_a_padded_quotation_closes_at_the_block_end() -> None:
    """`" 'Botten.' "` — the closing mark sits on a space. Lookbehind alone
    reads it as an opener; the block then ends stuck open."""
    assert _q("\" 'Botten.' \"") == "« 'Botten.' »"
    assert _depth("\" 'Botten.' \"") == 0


def test_a_padded_quotation_closes_before_punctuation() -> None:
    assert _q("\" 'Kathy är död' \", sa ägaren.") == "« 'Kathy är död' », sa ägaren."


def test_a_space_still_opens_a_nested_quote_before_a_word() -> None:
    """The lookahead must stay narrow: a space before a mark followed by a
    WORD is still a nested opener."""
    assert _q('"Han sa "hej" och gick."') == "«Han sa „hej“ och gick.»"


def test_consecutive_quotations_are_unaffected() -> None:
    assert _q('"a" "b"') == "«a» «b»"


def test_a_node_boundary_is_not_read_as_a_block_end() -> None:
    """Running out of characters means end-of-block only on the LAST text
    node. Elsewhere the flow continues into inline markup, and guessing
    'close' there would reverse `He said "<em>hej</em>"`."""
    # First node ends on the inner opener; the block continues.
    out1, state = _transform_quotes('Han sa "', _INITIAL_QSTATE, _G,
                                    is_last_node=False)
    assert out1 == "Han sa «"
    assert state[0] == 1, "the opener was read as a close at a node boundary"


# ── P3: bilingual must not duplicate the head title ─────────────────────


def _chapter(title: str, body: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<html xmlns="{_NS}"><head><title>{title}</title></head>'
        f"<body>{body}</body></html>"
    ).encode("utf-8")


def test_bilingual_leaves_one_title_in_head() -> None:
    """`<head>` takes exactly one `<title>`. The source-language copy made the
    output invalid XHTML and wore a class meant for grey body text."""
    out = apply_bilingual_expansion(
        _chapter("Chapter One", "<p>The dog barked.</p>"),
        _chapter("Kapitel ett", "<p>Hunden skallade.</p>"),
    )
    root = etree.fromstring(out)
    titles = root.xpath("//*[local-name()='title']")
    assert len(titles) == 1, [t.text for t in titles]
    assert titles[0].text == "Kapitel ett"


def test_bilingual_still_expands_the_body() -> None:
    """The head filter must not cost the feature its actual job."""
    out = apply_bilingual_expansion(
        _chapter("C", "<p>The dog barked.</p><h1>A Heading</h1>"),
        _chapter("K", "<p>Hunden skallade.</p><h1>En rubrik</h1>"),
    ).decode("utf-8")
    assert "Hunden skallade." in out and "The dog barked." in out
    assert "En rubrik" in out and "A Heading" in out
    assert out.count("libyx-original") == 2


# ── P4: the asterisk regex must not bridge two markers ──────────────────


def _p(inner: str):
    return etree.fromstring(f'<p xmlns="{_NS}">{inner}</p>')


def test_two_pseudonym_markers_are_not_one_emphasis_pair() -> None:
    """`Amber* och Tony*` is a book's pseudonym convention. Bridged, it became
    a pair whose content is ' och Tony' — and with italic in the original,
    rule 2 would wrap that and delete both markers."""
    pairs = _find_asterisk_pairs_with_positions(
        _p("Bland gästerna fanns paret Amber* och Tony*.")
    )
    assert pairs == [], [p[4] for p in pairs]


def test_a_bridged_pair_is_no_longer_italicised() -> None:
    """The corruption path itself, end to end."""
    decisions = classify_paragraph(
        _p("Among the guests were Amber* and <i>Tony</i>*."),
        _p("Bland gästerna fanns Amber* och Tony*."),
        chapter_file_name="c1.xhtml", para_index=0, auto_mode=True,
    )
    assert [d for d in decisions if d.action is Action.WRAP_ITALIC] == []


def test_a_scene_break_does_not_bridge_two_paragraphs() -> None:
    """`* * *` separators bridged whole sentences between them."""
    pairs = _find_asterisk_pairs_with_positions(
        _p("Hon sov. * * * Hennes kropp klädde hennes ande. * * * Hon var lit.")
    )
    assert pairs == [], [p[4] for p in pairs]


def test_real_emphasis_still_pairs() -> None:
    """1 830 of the library's 1 842 pairs are real and must be untouched —
    including one glued to the preceding word in a Swedish compound."""
    for text, want in (
        ("Han läste *Den religiösa erfarenhetens mångfald*.",
         "Den religiösa erfarenhetens mångfald"),
        ("ett naket filmstjärne*spel*", "spel"),
        ("*Coup de grâce* levererades", "Coup de grâce"),
    ):
        pairs = _find_asterisk_pairs_with_positions(_p(text))
        assert [p[4] for p in pairs] == [want], text
