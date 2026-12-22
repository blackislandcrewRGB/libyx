"""Give homeless text an element of its own — without changing the block count.

The batch extractor collects LEAF elements and the realtime selector matches
BLOCK elements. Text that belongs to no such element is never sent to a model,
never comes back, is never counted as missing, and is copied into the finished
book in the source language. docs/STRANDED_TEXT_INVESTIGATION.md measured it:
five books in a 1 003-book library under 10 % coverage, and a reported Japanese
book with 52 sentences whose `<p>` the source had lost.

Two classes survived Tier 1 and Tier 2 (D-561) because the obvious fix — wrap
the loose text in a synthetic `<p>` — adds a block element, and `bilingual.py`
documents the invariant that forbids exactly that: fidelity, bilingual and
asterisk pairing walk source blocks against translated blocks BY INDEX and
require equal counts.

    <li>Intro<ul><li>…</li></ul></li>      the outer item's own text, "Intro"
    <body><p>…</p>loose sentence<p>…</p>   text between paragraphs
    <pre>whole book, blank lines between paragraphs</pre>

What this module does instead is wrap each stranded RUN — a maximal sequence of
text and inline elements between two block-level children — in an inline
`<span data-libyx-run="1">`. Three things make that safe where the `<p>` was
not:

  * Rendering is unchanged. A bare span carries no style and no box, so the
    page looks the same before and after, translated or not.
  * The block count is unchanged BETWEEN THE TWO SIDES the invariant compares.
    Wrapping is a pure function of the source tree and idempotent, and both
    finders (`batch_marker._find_leaves`, `translator._find_paragraphs`) apply
    it before selecting — so the source chapter a consumer parses fresh gets
    the same spans, in the same places, as the translated chapter it is paired
    with. Equal counts by construction, not by accident.
  * Both speed modes see the same text. The realtime selector carries an
    explicit `span[@data-libyx-run]` arm and the leaf rule admits the span, so
    the batch-vs-realtime drift signal (D-562) stays at 1.000.

`<pre>` gets one extra rule. A novel typeset as one `<pre>` per chapter (the
two such books in the library are 99.6 % and 99.9 % inside `<pre>`) has its
paragraphs separated by blank lines, and a run is split on those so no single
block is 40 000 characters. Anything whose line breaks carry meaning must NOT
be reconstructed into paragraphs and sent for translation, so a `<pre>` is
touched only when all three hold — it IS the chapter (>= 80 % of the
document's text), it does not read as code (<= 20 symbol characters per
1 000), and its lines look machine-wrapped rather than deliberate (wrap
tightness >= 0.85).

Measured by `scripts/diag/pre_gate_calibration.py`, which runs this module
over text already on the machine — the two `<pre>` novels, three ordinary
novels hard-wrapped at 72 columns, two poetry collections rejoined one line
per verse, seven code files from two projects, and seven documents of Markdown
/ CSV / JSON / YAML:

    sample                     sym/1 000   tightness   decision
    the two <pre> novels          0.5, 1.5  0.94        reconstruct
    novels wrapped at 72 cols     3.0-3.7   0.96        reconstruct
    verse, one <p> per line       0.5, 11.3 0.03-0.04   left alone
    code (Python/TS/Rust/sh)      49-116    0.36-0.81   left alone
    Markdown / CSV / YAML         34-118    0.32-0.94   left alone
    a JSON file of UI strings     13.6      0.32        left alone

The third row is why the tightness rule exists: verse passes a symbol gate
(one collection measured BELOW the novels) and loses everything when its lines
are merged. The last row is the technical-book risk D-563 could not test for
want of such a book — a listing of natural-language strings reads as prose to
a symbol count, and 259 of its lines were merged into one block before this
rule existed.

What stays stranded, deliberately: text under <head>, <script>, <style>,
<svg>, <math>; anything carry-verbatim (source_edit); a `<pre>` that fails the
prose gate. The unreachable-prose preflight still exists for those.
"""

from __future__ import annotations

import re

from lxml import etree

RUN_ATTR = "data-libyx-run"

# Mirrors `translator._VERBATIM_ATTR` — the reading view's carry-verbatim mark.
# Duplicated rather than imported because translator imports THIS module; a
# test pins the two strings equal.
VERBATIM_ATTR = "data-libyx-verbatim"

# Block-level tags whose direct text content we translate. Containers like
# <body> or <section> are skipped — only their leaf descendants count.
# `aside` and `figcaption` are here to CLOSE a divergence rather than open one:
# the realtime selector (`translator._BLOCK_SELECTOR_NS`) has carried both since
# it was written, so a sidebar or an image caption was translated on a realtime
# run and passed through untouched on a batch one — same book, same button, two
# different results depending on the speed mode.
#
# `dt`, `dd` and `caption` are deliberately NOT here. They look like obvious
# companions and they measured inert: adding each of them individually moved no
# book's coverage anywhere in the 1 003-book library, while `aside` alone took
# one book from 84.1 % to 100 % and `figcaption` another from 96.1 % to 100 %.
# A tag that changes nothing is a tag that can only cost tokens, so it stays out
# until a book asks for it. See docs/STRANDED_TEXT_INVESTIGATION.md.
TRANSLATABLE_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "div", "td", "th", "li",
    "aside", "figcaption",
})

# Subtrees no run is ever made in.
_SKIP_TAGS = frozenset({"head", "title", "script", "style", "svg", "math", "template"})

# Elements that may sit INSIDE a run. Anything else — a block, a table, an
# unknown tag — is a run delimiter: it ends the run before it and starts the
# one after, and the walk descends into it looking for runs of its own.
_INLINE_TAGS = frozenset({
    "a", "abbr", "acronym", "b", "bdi", "bdo", "big", "br", "cite", "code",
    "data", "del", "dfn", "em", "font", "i", "img", "ins", "kbd", "mark",
    "nobr", "q", "rb", "rp", "rt", "rtc", "ruby", "s", "samp", "small",
    "span", "strike", "strong", "sub", "sup", "time", "tt", "u", "var", "wbr",
})

# A run is worth wrapping when it holds at least one word character — a bare
# curly quote or a lone control character between two paragraphs is not text
# the model can translate, and a whitespace-only gap must stay a gap.
_WORD_RE = re.compile(r"\w")

# One paragraph break inside <pre>: two or more newlines with nothing but
# horizontal whitespace between them. The whole gap is matched so it can be put
# back verbatim, OUTSIDE the runs, between the paragraphs it separated.
_BLANK_LINE_RE = re.compile(r"(?:\n[ \t]*){2,}")

# The `<pre>` prose gate, in three parts. See the module docstring.
_PRE_SHARE_MIN = 0.8
_PRE_SYMBOLS_PER_KCHAR_MAX = 20.0
_SYMBOL_RE = re.compile(r"[{}\[\]();=<>|\\#$@*/_~`^]")

# Wrap tightness: median line length over the 90th percentile. Text a machine
# wrapped to a margin sits just under that margin on nearly every line, so the
# two are close to equal; text whose line breaks MEAN something — verse, a JSON
# listing, a table — has a median far below its longest lines.
_PRE_WRAP_TIGHTNESS_MIN = 0.85
# Below this many lines the ratio is noise rather than a shape, so the
# tightness test does not apply. A `<pre>` this short can lose little either way.
_PRE_MIN_LINES_FOR_SHAPE = 20

# A translated paragraph is one long line where the source had many short
# ones; `pre` would render it unbroken, off the right edge of the page.
_PRE_RUN_STYLE = "white-space:pre-wrap"


def localname(el) -> str:
    """Tag without namespace; "" for comments and processing instructions."""
    tag = el.tag if isinstance(el.tag, str) else ""
    return tag.split("}")[-1] if "}" in tag else tag


def is_run(el) -> bool:
    return isinstance(el.tag, str) and el.get(RUN_ATTR) is not None


def is_translatable_tag(el) -> bool:
    return localname(el) in TRANSLATABLE_TAGS or is_run(el)


def is_leaf_text_element(el) -> bool:
    """True if `el` is a translatable block with no nested translatable descendants.

    A leaf must:
      * have a translatable tag (paragraph, heading, list item, etc.), or be a
        stranded-run span made by `wrap_stranded_runs`
      * contain no translatable descendants THAT HOLD TEXT — checked across the
        whole subtree, not just direct children. A direct-child check let
        `<div class="...">` wrap a `<section>` that wraps `<p>` blocks, so the
        outer div was listed as a leaf alongside its own paragraphs and the
        chapter text was sent twice in the marker payload.
      * have at least some non-whitespace text content

    An EMPTY translatable descendant does not disqualify its ancestor, and that
    exception is the whole of a real book. Umbra's markup nests `<p>` inside
    `<p>`, the inner one holding nothing but `&#160;`:

        <p class="calibre2"><span>…the prose…</span>
          <span><p class="calibre4"/></span></p>

    The outer paragraph therefore had a translatable descendant, was not a leaf,
    and its prose reached no marker: 19 spine documents produced ONE leaf and 13
    marked characters, so a batch run translated 0 % of the book while a
    realtime run translated all of it. An empty descendant carries no text, so
    admitting its ancestor cannot double-send anything — the empty element
    simply rides along inside the parent's inner HTML, exactly as any other
    inline markup does. Measured: Umbra and one more book go from 0.0 % and
    0.2 % coverage to 100 %, with no change to the document tree and none to
    the block-count invariant `bilingual.py` depends on.
    """
    if not is_translatable_tag(el):
        return False
    for desc in el.iterdescendants():
        if is_translatable_tag(desc):
            if not "".join(desc.itertext()).strip():
                continue
            return False
    return bool("".join(el.itertext()).strip())


def _is_inline(el) -> bool:
    """May `el` sit inside a run? Comments ride along; a run span, a verbatim
    element, or anything holding a non-inline descendant is a delimiter."""
    if not isinstance(el.tag, str):
        return True
    if is_run(el) or el.get(VERBATIM_ATTR) is not None:
        return False
    if localname(el) not in _INLINE_TAGS:
        return False
    for desc in el.iterdescendants():
        if not isinstance(desc.tag, str):
            continue
        if (
            localname(desc) not in _INLINE_TAGS
            or is_run(desc)
            or desc.get(VERBATIM_ATTR) is not None
        ):
            return False
    return True


def _text_of(items) -> str:
    parts = []
    for x in items:
        if isinstance(x, str):
            parts.append(x)
        elif isinstance(x.tag, str):
            parts.append("".join(x.itertext()))
    return "".join(parts)


def _run_text(lead: str | None, members: list) -> str:
    parts = [lead or ""]
    for m in members:
        if isinstance(m.tag, str):
            parts.append("".join(m.itertext()))
        parts.append(m.tail or "")
    return "".join(parts)


def _make_span(parent):
    ns = etree.QName(parent).namespace if isinstance(parent.tag, str) else None
    span = parent.makeelement(f"{{{ns}}}span" if ns else "span")
    span.set(RUN_ATTR, "1")
    return span


def _compact_len(text: str) -> int:
    return len("".join(text.split()))


def _wrap_tightness(text: str) -> float | None:
    """median / 90th-percentile line length, or None when there are too few lines.

    Prose a machine hard-wrapped to a margin measures 0.94-0.96; verse and
    listings, whose line breaks carry meaning, measure 0.03-0.32. See the
    module docstring for the samples.
    """
    lengths = sorted(len(ln.rstrip()) for ln in text.split("\n") if ln.strip())
    if len(lengths) < _PRE_MIN_LINES_FOR_SHAPE:
        return None
    median = lengths[len(lengths) // 2]
    p90 = lengths[int(0.9 * (len(lengths) - 1))]
    return median / p90 if p90 else 0.0


def _pre_is_prose(root) -> bool:
    """Is this document a prose text typeset in `<pre>`?

    Judged over ALL the document's `<pre>` elements together, not one at a
    time: a chapter of *Evensong* is two to four consecutive `<pre>` blocks,
    each a quarter of the text, and none of them is "the chapter" alone.

    Three conditions, and the third exists because the first two cannot see a
    poem. Symbol density asks "is this code?", and verse answers no — the two
    poetry collections measured 11.3 and 0.5 symbols per 1 000, the second of
    them BELOW *Evensong*. Reconstructing a poem merges its lines into
    paragraphs, which is the one thing a poem cannot survive; measured at 134
    and 109 lines swallowed into a single run. Wrap tightness asks the question
    that actually matters — do these line breaks mean anything? — and separates
    the two cleanly: 0.94-0.96 for prose against 0.03-0.04 for verse.
    """
    text = "".join(
        "".join(el.itertext()) for el in root.iter() if localname(el) == "pre"
    )
    own = _compact_len(text)
    if not own:
        return False
    body = next((el for el in root.iter() if localname(el) == "body"), root)
    doc = _compact_len("".join(body.itertext()))
    share = own / doc if doc else 0.0
    if share < _PRE_SHARE_MIN:
        return False
    symbols = 1000.0 * len(_SYMBOL_RE.findall(text)) / own
    if symbols > _PRE_SYMBOLS_PER_KCHAR_MAX:
        return False
    tightness = _wrap_tightness(text)
    return tightness is None or tightness >= _PRE_WRAP_TIGHTNESS_MIN


def _wrap_runs(parent, *, in_pre: bool) -> int:
    """Wrap every run among `parent`'s children that holds a word character."""
    groups: list[tuple[object, list]] = []
    owner = None          # the delimiter whose TAIL leads the run; None = parent.text
    members: list = []
    for child in list(parent):
        if _is_inline(child):
            members.append(child)
        else:
            groups.append((owner, members))
            owner, members = child, []
    groups.append((owner, members))

    made = 0
    for owner, members in groups:
        lead = parent.text if owner is None else owner.tail
        if not _WORD_RE.search(_run_text(lead, members)):
            continue
        span = _make_span(parent)
        if owner is None:
            parent.insert(0, span)
            span.text, parent.text = parent.text, None
        else:
            parent.insert(parent.index(owner) + 1, span)
            span.text, owner.tail = owner.tail, None
        for m in members:
            span.append(m)          # moves the element, tail included
        made += 1
        if in_pre:
            made += _split_on_blank_lines(span) - 1
    return made


def _split_on_blank_lines(span) -> int:
    """Turn one `<pre>` run into one span per blank-line-separated paragraph.

    The gaps go back between the spans as plain tails, so the document's text
    is unchanged character for character. Returns how many spans replaced the
    one given (a segment with no word character becomes plain text again).
    """
    stream: list = []
    if span.text:
        stream.append(span.text)
    for child in list(span):
        tail, child.tail = child.tail, None
        stream.append(child)
        if tail:
            stream.append(tail)

    segments: list[list] = [[]]
    gaps: list[str] = []
    for item in stream:
        if not isinstance(item, str):
            segments[-1].append(item)
            continue
        parts = _BLANK_LINE_RE.split(item)
        found = _BLANK_LINE_RE.findall(item)
        for i, part in enumerate(parts):
            if part:
                segments[-1].append(part)
            if i < len(found):
                gaps.append(found[i])
                segments.append([])

    if len(segments) == 1:
        # Nothing to split: put the tails back and keep the span as it is.
        span.text = None
        last = None
        for item in stream:
            if isinstance(item, str):
                if last is None:
                    span.text = (span.text or "") + item
                else:
                    last.tail = (last.tail or "") + item
            else:
                span.append(item)
                last = item
        span.set("style", _PRE_RUN_STYLE)
        return 1

    parent = span.getparent()
    pos = parent.index(span)
    last = span.getprevious()
    parent.remove(span)

    def put_text(s: str) -> None:
        nonlocal last
        if not s:
            return
        if last is None:
            parent.text = (parent.text or "") + s
        else:
            last.tail = (last.tail or "") + s

    def put_node(node) -> None:
        nonlocal last, pos
        parent.insert(pos, node)
        pos += 1
        last = node

    made = 0
    for k, seg in enumerate(segments):
        if k:
            put_text(gaps[k - 1])
        if _WORD_RE.search(_text_of(seg)):
            new = _make_span(parent)
            new.set("style", _PRE_RUN_STYLE)
            cur = None
            for x in seg:
                if isinstance(x, str):
                    if cur is None:
                        new.text = (new.text or "") + x
                    else:
                        cur.tail = (cur.tail or "") + x
                else:
                    new.append(x)
                    cur = x
            put_node(new)
            made += 1
        else:
            for x in seg:
                if isinstance(x, str):
                    put_text(x)
                else:
                    put_node(x)
    return made


def _walk(el, pre_prose: bool | None, root) -> int:
    if not isinstance(el.tag, str):
        return 0
    name = localname(el)
    if name in _SKIP_TAGS or el.get(VERBATIM_ATTR) is not None:
        return 0
    if is_run(el) or is_leaf_text_element(el):
        return 0            # a leaf's inner HTML is sent whole; a run already is one
    if name == "pre":
        if pre_prose is None:
            pre_prose = _pre_is_prose(root)     # once per document, on first <pre>
        if not pre_prose:
            return 0
    in_pre = name == "pre" or any(localname(a) == "pre" for a in el.iterancestors())
    made = _wrap_runs(el, in_pre=in_pre)
    for child in list(el):
        if not is_run(child):
            made += _walk(child, pre_prose, root)
    return made


def wrap_stranded_runs(root) -> int:
    """Wrap every stranded run under `root` in place; return how many were made.

    Idempotent: a tree that has been wrapped has no stranded runs left, so a
    second call makes nothing and changes nothing. Text content is preserved
    character for character — only `<span data-libyx-run="1">` boundaries are
    added, and inside a prose `<pre>` a `white-space:pre-wrap` style on them.
    """
    if root is None:
        return 0
    return _walk(root, None, root)
