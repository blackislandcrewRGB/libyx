"""The structure pass labels blocks; it never rewrites them.

Measured before it was built: four mechanical proxies for "what is this block"
all failed at 17-23% precision, because a block's shape does not carry its role
(docs/PDF_STRUCTURE_CLEANUP_INVESTIGATION.md §6c). The model does carry it —
223 hand-marked blocks, 223 correct — but a model in the import path is only
safe under conditions this file pins:

  * the answer is LABELS, never prose, so nothing it says can alter a word;
  * a window that fails is skipped, not guessed — an unjudged block is left
    exactly as it was, which is the behaviour without the pass at all;
  * a seam is never closed across verse, even if the model says to. A poem read
    as prose is the one damage here a reader could not undo by hand, and the
    measured seam precision was 100% BECAUSE the refusal backs it up.
"""

from __future__ import annotations

import asyncio

import pytest

from app import structure_pass as SP
from app.structure_pass import BlockLabel


def _labels(**kinds: str) -> dict[int, BlockLabel]:
    """{index: role} → labels, with joins_prev off unless the role ends in '+'."""
    out = {}
    for key, role in kinds.items():
        i = int(key.lstrip("b"))
        out[i] = BlockLabel(role=role.rstrip("+"), joins_prev=role.endswith("+"))
    return out


# ── the window walk ─────────────────────────────────────────────────────────

def test_every_block_is_judged_exactly_once():
    """Judged spans tile the book. A block judged twice gets two answers and a
    block judged never is silently left alone."""
    for n in (1, 39, 40, 41, 95, 400):
        judged = [i for lo, hi, _c, _d in SP._windows(n) for i in range(lo, hi)]
        assert judged == list(range(n)), n


def test_a_block_is_never_judged_without_its_neighbours():
    """Overlap is shown but not kept: role depends on what sits around it —
    a run of verse only looks like verse as a run."""
    spans = list(SP._windows(120))
    assert len(spans) > 1
    for jlo, jhi, clo, chi in spans:
        assert clo <= jlo and chi >= jhi
        if jlo > 0:
            assert clo < jlo, "no leading context"
        if jhi < 120:
            assert chi > jhi, "no trailing context"


def test_context_blocks_are_marked_as_such():
    """Unmarked, the model answers for them too and those answers are thrown
    away — paid for and discarded."""
    out = SP._render(["one", "two", "three", "four"], 0, 4, 1, 3)
    assert "[0]   [context only]" in out
    assert "[3]   [context only]" in out
    assert "[1] two" in out and "[context only]" not in out.split("[1]")[1].split("\n")[0]


def test_a_long_block_is_truncated():
    """A paragraph's role is plain from its opening. Sending all of it triples
    the bill to say what the second line already said."""
    out = SP._render(["x" * 2000], 0, 1, 0, 1)
    assert len(out) < 700 and out.endswith("…")


# ── the join plan, which is the part that rewrites a book ───────────────────

def test_a_seam_is_closed_only_when_the_model_asked():
    plan = SP.plan_joins(_labels(b0="para", b1="para+", b2="para"), 3)
    assert plan == [(0, 1, " ")]


def test_the_glue_comes_from_the_model_and_defaults_to_a_space():
    """A break inside a word needs no space ("burn" + "ing"); one between words
    needs one. Only a reader of the words can tell, so the model says which —
    as an enum, never as text. The default is the space: its error ("burn ing")
    is visible and fixable, a wrongly deleted one is neither."""
    joined = {0: BlockLabel("para", False),
              1: BlockLabel("para", True, glue="")}
    assert SP.plan_joins(joined, 2) == [(0, 1, "")]
    assert BlockLabel("para", True).glue == " "


def test_a_seam_is_never_closed_across_verse():
    """The prompt tells the model not to join verse; this refuses to anyway.
    Two defences because the damage is unrecoverable by hand — a joined poem
    has lost its line breaks and the reader cannot put them back."""
    assert SP.plan_joins(_labels(b0="verse", b1="verse+"), 2) == []
    assert SP.plan_joins(_labels(b0="verse", b1="para+"), 2) == []
    assert SP.plan_joins(_labels(b0="para", b1="verse+"), 2) == []


def test_an_unjudged_neighbour_blocks_the_seam():
    """A window that failed leaves a hole. Joining across it would act on half
    an answer."""
    assert SP.plan_joins({1: BlockLabel("para", True)}, 2) == []
    assert SP.plan_joins({0: BlockLabel("para", False)}, 2) == []


def test_the_first_block_is_never_a_continuation():
    assert SP.plan_joins(_labels(b0="para+"), 1) == []


# ── failing open ────────────────────────────────────────────────────────────

def test_a_failed_window_leaves_its_blocks_unjudged(monkeypatch):
    """Not guessed at. An unjudged block is left as it is, which is exactly the
    behaviour without this pass — the only safe way for an import step to fail."""
    async def boom(**kwargs):
        raise RuntimeError("provider said no")

    monkeypatch.setattr("app.glossary._call_json_schema", boom, raising=False)
    got = asyncio.run(SP.label_blocks(["a", "b", "c"], model="m"))
    assert got == {}


def test_an_answer_outside_the_judged_span_is_discarded(monkeypatch):
    """A model that relabels a context block is answering a question we did not
    put, and its answer would overwrite a judgement made with better context."""
    async def answer(**kwargs):
        return {"labels": [{"id": i, "role": "heading", "joins_prev": False}
                           for i in range(0, 200)]}

    monkeypatch.setattr("app.glossary._call_json_schema", answer, raising=False)
    got = asyncio.run(SP.label_blocks(["x"] * 50, model="m"))
    assert set(got) == set(range(50)), "judged span not covered, or overreach kept"


def test_an_invented_role_is_discarded(monkeypatch):
    """The schema constrains it, but a provider that ignores the schema must not
    put an unknown kind into the book."""
    async def answer(**kwargs):
        return {"labels": [{"id": 0, "role": "sidebar", "joins_prev": False},
                           {"id": 1, "role": "para", "joins_prev": False}]}

    monkeypatch.setattr("app.glossary._call_json_schema", answer, raising=False)
    got = asyncio.run(SP.label_blocks(["x", "y"], model="m"))
    assert 0 not in got and got[1].role == "para"


def test_the_roles_match_the_marking_sheet():
    """The model is scored against a human on the same question, so the two
    vocabularies have to be the same one."""
    truth = (__import__("pathlib").Path("scripts/diag/structure_truth.py")
             .read_text(encoding="utf-8"))
    listed = truth.split("LABELS = (", 1)[1].split(")", 1)[0]
    for role in SP.ROLES:
        assert f'"{role}"' in listed, f"{role} is not a label a human can mark"


def test_the_pass_never_asks_for_prose_back():
    """The whole safety argument. The schema has no string field that could
    carry text, so a model cannot return a rewritten sentence even if asked."""
    def strings(node):
        if isinstance(node, dict):
            if node.get("type") == "string" and "enum" not in node:
                yield node
            for v in node.values():
                yield from strings(v)
        elif isinstance(node, list):
            for v in node:
                yield from strings(v)

    assert list(strings(SP._SCHEMA)) == [], "the schema can carry free text"


# ── applying the labels ─────────────────────────────────────────────────────
#
# The first prototype of this rebuilt <body> from the p and h* elements it
# recognised, and a real book came out 2759 word occurrences lighter: the source
# held 142 blockquote, 12 dt, 12 dd, section and code, and everything that was
# not a matched block tag was dropped. epubcheck was clean and every chapter
# read correctly — only a word diff found it (§6e). These tests are that diff,
# made permanent.

def _doc(body: str) -> bytes:
    return (f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}'
            "</body></html>").encode()


def _body(out: bytes) -> str:
    return out.decode().split("<body>", 1)[1].rsplit("</body>", 1)[0]


def test_markup_the_pass_does_not_understand_survives_untouched():
    """THE REGRESSION. A definition list and a code element are not blocks this
    pass has an opinion about, and the prototype deleted both."""
    doc = _doc("<p>prose</p><dl><dt>term</dt><dd>gloss</dd></dl><code>x=1</code>")
    out, tally = SP.apply_labels(doc, {0: BlockLabel("para", False)})

    assert "<dt>term</dt>" in _body(out) and "<dd>gloss</dd>" in _body(out)
    assert "<code>x=1</code>" in _body(out)
    assert tally["refused"] == 0


def test_a_quotation_stays_inside_its_blockquote():
    """Joining two paragraphs inside a blockquote must not lift them out of it:
    the quotation's indent is the only thing marking it as quoted."""
    doc = _doc("<blockquote><p>a sentence that breaks</p><p>in two here.</p></blockquote>")
    out, _t = SP.apply_labels(doc, {0: BlockLabel("para", False),
                                    1: BlockLabel("para", True, " ")})

    assert "<blockquote><p>a sentence that breaks in two here.</p></blockquote>" in _body(out)


def test_inline_markup_survives_a_join():
    """A block whose sentence continues may carry an <em> or a note reference.
    Stringifying it to join would lose the markup or double-escape it."""
    doc = _doc("<p>he called it <em>disgust</em> and</p><p>meant it.</p>")
    out, _t = SP.apply_labels(doc, {0: BlockLabel("para", False),
                                    1: BlockLabel("para", True, " ")})

    assert "<em>disgust</em>" in _body(out)
    assert "and meant it." in _body(out)


def test_verse_in_a_heading_is_demoted_as_well_as_classed():
    """The defect that started this: sixteen lines of a poem set as sixteen
    <h2>. Classing them without demoting them leaves every one a heading in the
    table of contents."""
    doc = _doc("<h2>As Turnip Dumplings, Pride of Pots,</h2><h2>Which tho' with Salt</h2>")
    out, tally = SP.apply_labels(doc, {0: BlockLabel("verse", False),
                                       1: BlockLabel("verse", False)})

    assert "<h2" not in _body(out), _body(out)
    assert _body(out).count('class="libyx-verse"') == 2
    assert tally["demoted"] == 2 and tally["verse"] == 2


def test_a_missed_heading_is_promoted():
    doc = _doc("<p>THE SENSES</p>")
    out, tally = SP.apply_labels(doc, {0: BlockLabel("heading", False)})
    assert "<h2>THE SENSES</h2>" in _body(out) and tally["promoted"] == 1


def test_the_glue_joins_a_broken_word_without_a_space():
    doc = _doc("<p>the sulphurous pit, burn</p><p>ing, scalding</p>")
    out, _t = SP.apply_labels(doc, {0: BlockLabel("para", False),
                                    1: BlockLabel("para", True, "")})
    assert "burning, scalding" in _body(out)


# ── the invariant, and the refusal it powers ────────────────────────────────

def test_the_ink_is_what_is_conserved():
    """Not words: an empty glue merges two tokens into one ("burn"+"ing"), which
    a word count would call a loss. The non-whitespace CHARACTERS are the thing
    both glues leave alone, and any deletion or reordering breaks."""
    assert SP._ink("burn") + SP._ink("ing") == SP._ink("burning")
    assert SP._ink("cold  preserved\n") == SP._ink(" coldpreserved ")
    assert SP._ink("abc") != SP._ink("acb")


def test_a_change_that_would_lose_text_is_refused(monkeypatch):
    """The guard the prototype did not have. If the invariant fails the document
    is returned as it arrived — a pass that cannot prove it kept every character
    does not get to change the book."""
    def eat(into, other, glue):
        parent = other.getparent()
        if parent is not None:
            parent.remove(other)          # drops `other` entirely

    monkeypatch.setattr(SP, "_absorb", eat)
    doc = _doc("<p>first half</p><p>second half</p>")
    out, tally = SP.apply_labels(doc, {0: BlockLabel("para", False),
                                       1: BlockLabel("para", True, " ")})

    assert out == doc, "a lossy result was returned instead of the input"
    assert tally["refused"] == 1
    assert all(v == 0 for k, v in tally.items() if k != "refused")


def test_an_unparseable_document_is_left_alone():
    out, tally = SP.apply_labels(b"<p>not xml", {0: BlockLabel("para", False)})
    assert out == b"<p>not xml" and tally["refused"] == 0


def test_no_labels_means_no_change():
    doc = _doc("<p>a</p>")
    assert SP.apply_labels(doc, {})[0] == doc


def test_a_seam_with_text_between_it_is_skipped_not_refused():
    """Found by the guard, in this pass's own code. Loose text between the two
    halves is not lost by joining them — it is REORDERED, landing after the
    joined block. The invariant catches that, but refusing the whole document
    over one seam is too blunt: the seam alone is skipped."""
    doc = _doc("<div><p>before</p>LOOSE<p>after.</p></div>")
    out, tally = SP.apply_labels(doc, {0: BlockLabel("para", False),
                                       1: BlockLabel("para", True, " ")})
    assert tally["refused"] == 0 and tally["joined"] == 0
    assert "LOOSE" in _body(out)
    assert "<p>before</p>" in _body(out), "the seam was closed anyway"


def test_a_seam_across_two_parents_is_skipped():
    """Two halves in different containers are not a page break; one of them is
    quoted and the other is not, or one is in a section the other is outside."""
    doc = _doc("<blockquote><p>quoted and</p></blockquote><p>not quoted.</p>")
    _out, tally = SP.apply_labels(doc, {0: BlockLabel("para", False),
                                        1: BlockLabel("para", True, " ")})
    assert tally["joined"] == 0 and tally["refused"] == 0


def test_a_seam_is_never_closed_onto_a_heading():
    """Reported from a real book. The extractor had merged a subheading with the
    first words of the paragraph under it into one block; the model called that
    block a heading, which it opens with — and the seam then pulled the rest of
    the paragraph in. The reader got a whole paragraph in heading weight."""
    assert SP.plan_joins(_labels(b0="heading", b1="para+"), 2) == []
    assert SP.plan_joins(_labels(b0="para", b1="heading+"), 2) == []


def test_a_long_block_is_not_promoted_to_a_heading():
    """The cap is not judging headings — every genuine one in the marked sheets
    is 35 characters or fewer. It refuses the single outcome a reader cannot
    live with: a paragraph set in heading weight."""
    long = "Moss spreads across the northern wall, but not evenly along all " \
           "its length, and it is far harder for lichen to settle there than ivy."
    assert len(long) > SP.MAX_PROMOTE_CHARS
    out, tally = SP.apply_labels(_doc(f"<p>{long}</p>"),
                                 {0: BlockLabel("heading", False)})
    assert "<h2" not in _body(out), _body(out)
    assert tally["promoted"] == 0 and tally["too_long_to_promote"] == 1


def test_a_real_heading_is_still_promoted():
    out, tally = SP.apply_labels(_doc("<p>PLANT VS. ANIMAL</p>"),
                                 {0: BlockLabel("heading", False)})
    assert "<h2>PLANT VS. ANIMAL</h2>" in _body(out) and tally["promoted"] == 1
