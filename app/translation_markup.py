"""What element names a translated chapter may contain, and what it may not.

**`<är/>` is well-formed XML.** A model that writes `<` before a word produces a
legal element name, so `app.storage.save_chapter_xhtml` — which asks only
whether the document parses — cannot see it, and its docstring says so. The
measured case turned *Förnyelsens säsong* into
`<h2>F<örnyelsens/><äsong/></h2>`: 96 occurrences in one book of 85 (D-662).

**Detection, never repair (D-664).** Recovering the text means guessing what it
was, and the measured examples have lost characters — `N<ätterna/>kyliga` has no
safe reconstruction. A sanitiser that guesses at prose is worse than a loud
failure, so this module says *this chapter is suspect and here is why*, and the
chapter is delivered unchanged. A suspect chapter is still the user's best
available text; the defect was silence, not tolerance.

**The rule** is the source document's own vocabulary plus the one below. A name
the source chapter already used is the publisher's business whatever it is;
anything else must be a name some specification defines. That two-part test is
what keeps the false-positive rate at zero — a book full of exotic-but-real
markup passes on the first clause, and an invented word fails both.

`[measured 2026-09-09, all 3 183 saved chapters in 85 work directories]`: 74
distinct names appear in a translated chapter and not in its source. **All but
the invented ones are ordinary inline XHTML the translator legitimately adds** —
`em` (74 occurrences in 5 books), `span` (18 in 3), `strong`, `b`, `q`, `i`.
Not SVG, not MathML, not `epub:switch`: the guess that those would be the risk
was wrong, and the real risk was the plainest markup there is.
"""
from __future__ import annotations

#: HTML5's element names, plus the SVG and MathML roots an EPUB may embed and
#: the handful EPUB 3 adds. Local names only — the namespace is not the
#: question, the vocabulary is.
KNOWN_ELEMENTS: frozenset[str] = frozenset("""
a abbr address area article aside audio b base bdi bdo blockquote body br
button canvas caption cite code col colgroup data datalist dd del details dfn
dialog div dl dt em embed fieldset figcaption figure footer form h1 h2 h3 h4 h5
h6 head header hgroup hr html i iframe img input ins kbd label legend li link
main map mark menu meta meter nav noscript object ol optgroup option output p
param picture pre progress q rp rt ruby s samp script section select slot small
source span strong style sub summary sup table tbody td template textarea tfoot
th thead time title tr track u ul var video wbr
acronym big center dir font frame frameset noframes strike tt applet basefont
isindex
svg g path rect circle ellipse line polyline polygon text tspan textPath defs
use symbol marker linearGradient radialGradient stop clipPath mask pattern
filter image desc metadata switch foreignObject
math mi mn mo ms mtext mrow mfrac msqrt mroot mstyle merror mpadded mphantom
mfenced menclose msub msup msubsup munder mover munderover mmultiscripts mtable
mtr mtd maligngroup malignmark mlabeledtr mspace semantics annotation
epub trigger bindings audio-control
""".split())


def unknown_element_names(
    translated: bytes, source: bytes,
) -> dict[str, int]:
    """Element names in `translated` that are neither in `source` nor known.

    Returns `{name: occurrences}`, empty when the chapter is clean. Parsed with
    `recover=True` deliberately: a chapter this is worth asking about may be
    the one that does not parse strictly, and a detector that declines to look
    at the worst input is no detector.
    """
    from lxml import etree

    from app.xml_names import local_name

    def names(data: bytes) -> dict[str, int]:
        out: dict[str, int] = {}
        try:
            root = etree.fromstring(data, etree.XMLParser(
                recover=True, no_network=True, resolve_entities=False))
        except Exception:  # noqa: BLE001 — a document we cannot read has no names
            return out
        if root is None:
            return out
        for element in root.iter():
            if isinstance(element.tag, str):
                local = local_name(element)
                out[local] = out.get(local, 0) + 1
        return out

    known = names(source)
    return {name: n for name, n in names(translated).items()
            if name not in known and name not in KNOWN_ELEMENTS}
