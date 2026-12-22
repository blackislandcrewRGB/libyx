"""The compare viewer diffs TEXT, not markup (D-348).

The bug, reported from the app and reproduced on the library's own copy of
*The Cartographer's Errand* (`1c92bb9b8a8b`, chapter `p02_00648b`):

    translated: `H<span class="small">OLMES,</span> i *De fyras tecken*`
    polished:   `H<span class="small">OLMES</span>, i <span class="i">…</span>`

`compareTokenize` walked DIRECT CHILDREN only and keyed every inline element by
its `outerHTML`, so the diff compared markup. Two ways that lied, both visible
in that one paragraph:

  * the comma moved OUT of the span. Identical word on screen, different
    `outerHTML` — so "OLMES," was struck through on the left and re-added on the
    right, a change with nothing behind it.
  * `<em>x</em>` → `<span class="i">x</span>` is a whole-token del+ins for text
    that is identical and renders identically.

Plus an empty highlighted region where two `<br/>`s had been dropped, because
whitespace was diffed as tokens of its own.

The block-level gate was never part of this: it compares `textContent`
(`isChanged` in compareBuildColumns), which is why the metrics said "~0% of
words rewritten" while the highlights said otherwise. The two now agree.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    head = f"function {name}("
    assert head in MAIN, f"{name} not found"
    return MAIN.split(head, 1)[1].split("\n}\n", 1)[0]


def test_the_tokenizer_walks_the_whole_subtree():
    """Direct children only was the root cause: text inside an inline element
    could never be compared against text outside one."""
    body = _fn("compareTokenize")
    assert "const walk = (node: Node, chain: Element[])" in body
    assert "walk(e, chain.concat(e))" in body, "inline elements are not descended into"
    assert "el.childNodes.forEach" not in body, "the direct-children walk is back"


def test_a_word_key_is_its_text_and_never_its_markup():
    """The whole fix in one assertion. A word's key is assembled from the text
    pieces it is made of, across element boundaries."""
    body = _fn("compareTokenize")
    # Every contribution to a word key, and there must be exactly one: the text.
    # Anything else in this expression — a tag name, a class, a chain depth —
    # puts markup back into the comparison, which is the whole bug.
    contribs = re.findall(r"key \+=\s*([^;]+);", body)
    assert contribs == ["part"], f"a word key is built from {contribs}, not from the text alone"
    # outerHTML survives for exactly one thing: a replaced element, which has no
    # text and for which markup IS the content.
    keys = re.findall(r"outerHTML", body)
    assert len(keys) == 1, f"outerHTML used {len(keys)}x — only the atomic case may"
    assert 'toks.push({ key: "\\u0000" + run.node.outerHTML' in body


def test_whitespace_is_carried_not_diffed():
    """Diffing it produced empty <del>s — a highlighted blank where two <br/>s
    were dropped, which reads as a rendering fault rather than as information."""
    body = _fn("compareTokenize")
    assert "lead.push(" in body
    assert "return { toks, tail: lead }" in body, "trailing whitespace is dropped"
    render = _fn("compareRenderSide")
    assert "for (const p of tok.lead) put(p, false)" in render, \
        "lead whitespace is being marked as changed"


def test_br_is_whitespace_and_images_are_atomic():
    """A <br> moving or vanishing is not a text edit; an image appearing is."""
    body = _fn("compareTokenize")
    assert 'if (tag === "br")' in body
    assert "COMPARE_ATOMIC_TAGS.has(tag)" in body
    assert '"img"' in MAIN.split("COMPARE_ATOMIC_TAGS = new Set(", 1)[1].split(")", 1)[0]


def test_equal_tokens_carry_both_sides():
    """Equal KEYS no longer imply equal markup — that is the point of the
    tokenizer — so each column must render its own pieces or the left's
    formatting is painted onto the right."""
    assert 'op: "eq"; a: CmpTok; b: CmpTok' in MAIN
    diff = _fn("compareDiffTokens")
    assert 'out.push({ op: "eq", a: a[i], b: b[j] })' in diff
    render = _fn("compareRenderSide")
    assert 'op.op === "eq" ? (side === "left" ? op.a : op.b)' in render


def test_the_renderer_rebuilds_the_inline_nesting():
    """Formatting has to survive: a word may sit under <span class="small">, and
    flattening the diff must not flatten the book."""
    render = _fn("compareRenderSide")
    assert "cloneNode(false)" in render, "the chain is cloned deep — children would double"
    assert "stack[depth].src === chain[depth]" in render, "no chain reuse; nesting is rebuilt per piece"


def test_both_columns_get_their_own_tail():
    """The two sides can end with different trailing whitespace — the polished
    side of the reported paragraph dropped two <br/>s."""
    call = MAIN.split("const ops = compareDiffTokens(lTok.toks, rTok.toks);", 1)[1][:400]
    assert 'compareRenderSide(ops, "left", lTok.tail)' in call
    assert 'compareRenderSide(ops, "right", rTok.tail)' in call


def test_the_block_gate_still_compares_text():
    """It always did, and it is why the metric line and the highlights disagreed:
    the gate was right and the highlighter was wrong. Pinned so a future change
    cannot 'fix' the disagreement from the wrong end."""
    src = MAIN.split("function compareBuildColumns", 1)[1]
    assert 'const isChanged = (l.textContent || "") !== (r.textContent || "");' in src
