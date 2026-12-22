"""Regression tests for the malformed-XML recovery cascade.

Origin: two paragraphs in work/b43d618cf6fe/output.epub were left in the
source language because Mistral Large produced unbalanced inline tags
(unclosed <span> in drop-cap-heavy paragraphs) and the strict XML parse
in _set_inner_html refused them on both batch + rescue passes.

These tests run with no LLM calls — they exercise just the parser cascade
in app/translator.py:
    _try_apply_translation()  → strict / amp-fix / recover
    _set_inner_html_recover() → recover-mode with structural + text-mass guards

Run with: python3 -m pytest tests/test_malformed_xml_recovery.py -v
"""

from unittest.mock import patch

from lxml import etree

from app.translator import (
    _set_inner_html,
    _set_inner_html_recover,
    _strip_tags_regex,
    _strip_tags_safe,
    _try_apply_translation,
    _unescape_attr_quotes,
)


# ── helpers ─────────────────────────────────────────────────────────────

_XHTML_NS = "http://www.w3.org/1999/xhtml"


def _make_p() -> etree._Element:
    """Fresh <p> element in the XHTML namespace, matching what
    translate_chapter sees from a real EPUB.
    """
    return etree.fromstring(f'<p xmlns="{_XHTML_NS}" class="pf"/>')


def _inner_text(elem: etree._Element) -> str:
    """All text content of elem and its descendants."""
    return "".join(elem.itertext())


# ── 1. The negative test that protects the fast path ────────────────────

def test_well_formed_input_uses_strict_parse_not_recover():
    """Well-formed input must succeed at the strict level. Recover-mode
    is the expensive fallback; if a future refactor accidentally calls it
    for every block, performance regresses silently (still produces correct
    output, but wastes work). This test fails loudly if that happens.

    99%+ of real-world blocks are well-formed; this is the hot path.
    """
    elem = _make_p()
    well_formed = '<span class="Drop-cap">D</span>römmar är fönstret.'

    with patch(
        "app.translator._set_inner_html_recover",
        wraps=_set_inner_html_recover,
    ) as recover_spy:
        ok, level = _try_apply_translation(elem, well_formed)

    assert ok is True
    assert level == "strict", (
        f"Well-formed input must succeed at strict level, "
        f"got level={level!r}"
    )
    recover_spy.assert_not_called()
    # Sanity: the translation actually landed in the element.
    assert "Drömmar" in _inner_text(elem)


# ── 2. The actual bug: unclosed <span> ──────────────────────────────────

def test_unclosed_span_strict_fails_recover_succeeds():
    """The Contentment Files repro: drop-cap paragraph where the model
    closed only the first <span> but left the second open. Strict parser
    rejects this; recover-mode salvages every character of translated
    text without loss.
    """
    # Verbatim shape of what Mistral returned for chapters 19/28.
    malformed = (
        '<span class="Drop-cap">D</span>'
        '<span class="Drop-cap">röm'           # ← never closed
        '<span>mar är fönstret till</span>'
        ' det undermedvetna.'
    )

    # Strict parse must fail (current/reproduced behaviour).
    elem_strict = _make_p()
    assert _set_inner_html(elem_strict, malformed) is False
    assert _inner_text(elem_strict) == "", (
        "Strict-parse failure must leave the element unmutated"
    )

    # Recover-mode must succeed and retain all translated text.
    elem_recover = _make_p()
    assert _set_inner_html_recover(elem_recover, malformed) is True
    recovered = _inner_text(elem_recover)
    assert "Drömmar är fönstret till det undermedvetna" in recovered, (
        f"Recovered text missing words: {recovered!r}"
    )


# ── 3. Recover-mode rejects block-level tags in inline context ──────────

def test_recover_rejects_block_element_in_inline_context():
    """If the model returned a <div> mid-<span> (or a <p> inside a <p>),
    recover-mode would happily produce a tree that's well-formed but
    spec-invalid for inline context. The structural guard must reject it
    so we escalate to a self-correcting LLM retry instead of injecting
    block-in-inline content into the EPUB.
    """
    # <div> inside what should be inline content.
    block_in_inline = '<span>before<div>middle</div>after</span> rest'
    elem = _make_p()
    assert _set_inner_html_recover(elem, block_in_inline) is False, (
        "Recover-mode must reject <div> in inline context"
    )
    # Element must be untouched on rejection (no partial mutation).
    assert _inner_text(elem) == ""

    # Same check for <p> inside <p>.
    p_in_inline = '<p>nested paragraph</p> followed by inline text'
    elem2 = _make_p()
    assert _set_inner_html_recover(elem2, p_in_inline) is False, (
        "Recover-mode must reject <p> inside another <p>"
    )
    assert _inner_text(elem2) == ""


# ── 3b. Model-escaped attribute quotes ──────────────────────────────────
#
# Three real blocks from job 1c92bb9b8a8b (Mistral Large, translate-batch,
# marker format). The model carried JSON escaping into a format that needs
# none, so `class=\"small\"` reached the parser. The markup is what the model
# sent; the sentences around it are written for this file (D-610) — see
# docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §3b.

ESCAPED_ATTR_BLOCKS = [
    # p01_c01 block 11 — the one that lost its final sentence for good.
    (
        'På kvällen lämnade hon honom en hopvikt lapp med två '
        'klockslag och texten *"<span class=\\"small\\">STÄNG ALLTID DEN '
        'GRÖNA GRINDEN</span>"*. Hon skrev också till en granne på *Ön* '
        'och påminde om att *"någon"* borde mata hönsen.',
        "borde mata hönsen.",
    ),
    # p01_c01 block 31 — two escaped spans in one block.
    (
        'Lindqvist visade mig ett urklipp ur en gammal lokaltidning med '
        'rubriken *"<span class=\\"small\\">STORMEN TOG BRYGGAN</span> '
        '<span class=\\"small\\">MEN LÄMNADE BÅTEN</span>"*.',
        "MEN LÄMNADE BÅTEN",
    ),
    # p02_c03 block 71 — second headline was the part that vanished.
    (
        'Kören ska också ha uppträtt utan noter i Skövde, Kalmar och '
        'Härnösand. "<span class=\\"small\\">BASARNA KOM FÖR SENT</span>", '
        'löd en rubrik. "<span class=\\"small\\">PUBLIKEN SJÖNG '
        'HELA REFRÄNGEN SJÄLV</span>", stod det i en annan.',
        "stod det i en annan.",
    ),
]


def test_escaped_attribute_quotes_apply_at_strict_level():
    """1a: the three real strings must now succeed at `strict`, with the
    tail intact. Before the unescape they raised `AttValue: " or ' expected`,
    fell through to recover-mode, and lost everything after the broken tag.
    """
    for html, tail in ESCAPED_ATTR_BLOCKS:
        elem = _make_p()
        ok, level = _try_apply_translation(elem, html)
        assert ok is True
        assert level == "strict", (
            f"escaped-attr block should parse strictly, got {level!r}"
        )
        text = _inner_text(elem)
        assert tail in text, f"tail lost: {text!r}"
        assert "small" not in text, (
            f"class name leaked into the text: {text!r}"
        )
        # The span survived as an element, not as literal text.
        assert elem.xpath("count(.//*[local-name()='span'])") >= 1


def test_guard2_rejects_the_truncation_when_unescape_is_disabled():
    """1b: with 1a switched off, recover-mode must now REJECT these blocks
    rather than accept a truncation. This is the regression that matters —
    the guard used to measure 0.0 % loss while 149 characters went missing,
    because its reference came from `_strip_tags_safe`, itself an lxml
    recover-mode parse that truncated at the same broken tag.
    """
    for html, _tail in ESCAPED_ATTR_BLOCKS:
        elem = _make_p()
        with patch("app.translator._unescape_attr_quotes", side_effect=lambda s: s):
            assert _set_inner_html_recover(elem, html) is False, (
                "recover-mode accepted a truncated block"
            )
        assert _inner_text(elem) == "", "rejected block must not mutate elem"


def test_guard2_reference_does_not_share_the_parsers_failure_mode():
    """The mechanism itself: on these strings the lxml-based stripper
    truncates exactly like the tree it is meant to check, while the regex
    stripper keeps the tail. If these ever converge again the guard is blind.
    """
    for html, tail in ESCAPED_ATTR_BLOCKS:
        via_lxml = _strip_tags_safe(html)
        via_regex = _strip_tags_regex(html)
        assert tail not in via_lxml, "lxml stripper unexpectedly kept the tail"
        assert tail in via_regex, "regex stripper lost the tail"
        assert len(via_regex) > len(via_lxml)


def test_unescape_is_narrow():
    """Only backslash-quote, only inside a tag-shaped run. Prose keeps its
    own backslashes, and text outside tags is never touched.
    """
    # Inside a tag: repaired.
    assert _unescape_attr_quotes('<a href=\\"x\\">t</a>') == '<a href="x">t</a>'
    # Outside a tag: left alone.
    assert _unescape_attr_quotes('he wrote \\"hello\\" on it') == (
        'he wrote \\"hello\\" on it'
    )
    # No escaping present: identity, and the same object (fast path).
    plain = '<em>klart</em> och färdigt'
    assert _unescape_attr_quotes(plain) is plain
    # Mixed: only the tag half changes.
    assert _unescape_attr_quotes('<i class=\\"q\\">a</i> \\"b\\"') == (
        '<i class="q">a</i> \\"b\\"'
    )


def test_guard2_still_accepts_the_shapes_it_was_calibrated_on():
    """Backstop for the reference swap. The recover cascade's documented
    baseline is ~1.6 % maximum observed text loss on malformed-but-honest
    input; those shapes must still pass with the regex reference. Measured
    over the real library: 126 424 of 126 609 translated blocks strip
    identically under both strippers, 181 agree within 5 %, and the only 4
    outliers have the regex reference *longer* (bare `&`), which can only
    make the guard stricter — never looser.
    """
    cases = [
        # The original repro: unclosed <span> mid-word.
        '<span class="Drop-cap">D</span><span class="Drop-cap">röm'
        '<span>mar är fönstret till</span> det undermedvetna.',
        # Attribute with an entity in it.
        '<a href="a.html?x=1&amp;y=2">länk</a> och text efter.',
        # Nested emphasis the model re-ordered.
        '<em>en <strong>viktig</em> sak</strong> till.',
    ]
    for html in cases:
        elem = _make_p()
        assert _set_inner_html_recover(elem, html) is True, (
            f"recover-mode regressed on: {html!r}"
        )
        assert _inner_text(elem).strip(), "recovered element is empty"


def test_stray_closing_tag_is_now_rejected_instead_of_truncated():
    """A second live instance of the same blindness, found by this change.

    `Ett stycke</em> med en vilsen tagg.` makes lxml's recover parser drop
    everything after the stray close — and the old reference dropped it too,
    so the guard saw 0 % loss and accepted a 20-of-30-character truncation.
    With an independent reference the loss is measured (66.7 %) and the block
    is refused, which sends it to the self-correcting retry instead of into
    the EPUB.

    Rejection is the correct outcome here; the cost is one extra rescue call
    on a shape the raw-response replay measured at 0.03 % of blocks.
    """
    html = 'Ett stycke</em> med en vilsen tagg.'
    assert _strip_tags_safe(html).strip() == "Ett stycke"
    assert "vilsen tagg" in _strip_tags_regex(html)
    elem = _make_p()
    assert _set_inner_html_recover(elem, html) is False
    assert _inner_text(elem) == ""


def test_bare_ampersand_reference_stays_conservative():
    """The one shape where the two strippers disagree by more than 5 % is a
    bare `&`: lxml's recover parser drops it, the regex reference keeps it.
    That makes the guard stricter, so the amp-fix rung of the cascade — which
    runs first — must still carry these blocks.
    """
    html = 'Simon & Schuster gav ut den, & det gick bra.'
    assert len(_strip_tags_regex(html)) > len(_strip_tags_safe(html))
    elem = _make_p()
    ok, level = _try_apply_translation(elem, html)
    assert ok is True and level == "amp-fix", f"got {level!r}"
    assert "Simon & Schuster" in _inner_text(elem)


# ── 4. Strict parse still succeeds on input it always handled ───────────

def test_strict_parse_unchanged_for_clean_inputs():
    """Backstop against accidental regression: a handful of straightforward
    inline-HTML shapes must continue to parse at the strict level.
    """
    cases = [
        '<em>hello</em> world',
        'plain text without any tags',
        '<a href="x.html">link</a> and <strong>bold</strong>',
        '',  # empty translation — vacuously valid
    ]
    for html in cases:
        elem = _make_p()
        assert _set_inner_html(elem, html) is True, (
            f"strict parse regressed on: {html!r}"
        )
