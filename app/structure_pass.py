"""Ask a model what each PDF-extracted block IS, and let code act on the answer.

WHY A MODEL, measured rather than assumed. Four independent mechanical proxies
were tried on this problem and all four failed the same way — they measure a
block's shape (length, type size, position) and conclude something about its
role. The shape does not carry the role: among blocks under 60 characters the
hand-marked truth is 87 caption, 57 prose, 50 verse, 23 list item, 16 heading
and 15 scrambled. Best mechanical precision reached was 23%. See
docs/PDF_STRUCTURE_CLEANUP_INVESTIGATION.md §3, §6b and §6c.

THE SHAPE OF THE PASS, and the reason for it. The model NEVER rewrites the
book. It returns a label per block and a flag saying whether that block
finishes the sentence the previous one began; the caller joins, demotes and
wraps. A pass that regenerated the prose could drop or alter a sentence with
nothing to notice, and Libyx's guards against that live in the translation path,
not here — so the cheapest safe design is also the only one worth building.
Measured at ~$0.18 a book against ~$0.67 for rewriting (§4).

It runs BEFORE translation. A sentence a PDF cut in two reaches the translator
as a finished clause today, which is a quality cost and not only a cosmetic one
— and repairing structure after translation means paying for the translation
twice.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

#: What a block can be. Deliberately few: a taxonomy nobody can apply
#: consistently measures the labeller, not the book. These are the seven the
#: ground-truth sheets use (`scripts/diag/structure_truth.py`), so the model is
#: scored against a human on exactly the same question.
ROLES = ("para", "heading", "verse", "listitem", "caption", "front", "scrambled")

#: Blocks per request. Big enough that the model sees a run of verse as a run,
#: small enough that one bad answer costs little to redo. The window carries
#: OVERLAP either side so a block near the edge is still judged in context.
WINDOW = 40
OVERLAP = 4

#: Tokens for the answer. One label is ~12 tokens of JSON, so a window of 40
#: needs ~500; the ceiling is generous because a truncated answer costs a whole
#: window and the tokens are only billed if used.
MAX_TOKENS = 2000

_SYSTEM = """\
You are given consecutive text blocks extracted from a PDF of a printed book, \
in reading order. The extractor cannot tell a heading from a line of verse set \
in display type, or a caption from a paragraph, because it only sees position \
and type size. You can read the words, so you can.

For each block return its role and whether it continues the previous one.

Roles:
- para: running prose.
- heading: a chapter or section title.
- verse: a line of poetry, or a line of dialogue or drama set as its own block.
- listitem: one item of a list.
- caption: a picture or table caption, a figure label, a source citation.
- front: title page, copyright page, table of contents, a running head — matter \
a reader does not read as prose.
- scrambled: the words of two columns, or of a caption and the body, interleaved \
into one block so the text no longer reads in order. Use this only when the \
block genuinely does not read as continuous language.

joins_prev is true when this block finishes a sentence or a word that the \
previous block began, because a page or column break cut it. It is FALSE for a \
line of verse following another line of verse: a poem's line breaks are the \
author's and must not be joined. It is false for the first block you are shown.

join tells us HOW to close that seam, and matters only when joins_prev is true:
- space: the break fell between two words ("...something cold" + "preserved meat").
- none: the break fell inside a single word ("...the sulphurous pit, burn" + \
"ing, scalding"), so the halves must meet with nothing between them.

Return one entry for every block id you are given, and change no text."""

_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["labels"],
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "role", "joins_prev"],
                "properties": {
                    "id": {"type": "integer"},
                    "role": {"type": "string", "enum": list(ROLES)},
                    "joins_prev": {"type": "boolean"},
                    # An ENUM, not a string: the model says how to close the
                    # seam, never what the joined text becomes. Discovered by
                    # applying the labels — a page break inside a word ("burn"
                    # + "ing, scalding") and one between words ("cold" +
                    # "preserved meat") need different glue, and only a reader
                    # of the words can tell which.
                    "join": {"type": "string", "enum": ["space", "none"]},
                },
            },
        }
    },
}


@dataclass(frozen=True)
class BlockLabel:
    """One block's judged role. `joins_prev` is about the seam, not the block."""

    role: str
    joins_prev: bool
    #: How to close the seam when `joins_prev`: " " between words, "" inside a
    #: word. Defaults to a space — the commoner case, and the one whose error
    #: ("burn ing") a reader can see and fix, unlike a wrongly deleted space.
    glue: str = " "


def _windows(n: int) -> Iterable[tuple[int, int, int, int]]:
    """(judge_from, judge_to, context_from, context_to) over n blocks.

    The judged span is what the answer is kept for; the context span is what the
    model is shown. Overlap is shown but not kept, so no block is judged twice
    and none is judged without its neighbours — the two failure modes a plain
    chunking has.
    """
    start = 0
    while start < n:
        end = min(start + WINDOW, n)
        yield start, end, max(0, start - OVERLAP), min(n, end + OVERLAP)
        start = end


def _render(texts: Sequence[str], lo: int, hi: int, judge_lo: int, judge_hi: int) -> str:
    """The user message: numbered blocks, with the context ones marked as such.

    Truncated at 600 characters a block. A paragraph's role is obvious from its
    opening; sending 1500 characters of it would triple the bill to tell the
    model something it knew by the second line.
    """
    out = []
    for i in range(lo, hi):
        body = texts[i].strip().replace("\n", " ")
        if len(body) > 600:
            body = body[:600] + "…"
        tag = "" if judge_lo <= i < judge_hi else "   [context only]"
        out.append(f"[{i}]{tag} {body}")
    return "\n\n".join(out)


async def label_blocks(
    texts: Sequence[str],
    *,
    model: str,
    on_progress=None,
    on_error=None,
    should_stop=None,
) -> dict[int, BlockLabel]:
    """Judge every block. Returns index → label; missing indices were not judged.

    A window that fails or answers short is LOGGED AND SKIPPED, never guessed at:
    the caller treats an unjudged block as "leave exactly as it is", which is the
    behaviour without this pass at all. Failing open is the whole safety
    property — a structure pass that mangles a chapter because one request
    timed out would be worse than no pass.

    `on_error` hears each failed window's exception, so a caller can tell the
    reader WHY nothing happened rather than only that it did not. `should_stop`
    is asked before each window: a rejected key fails every window the same way,
    and a book is fifty of them.
    """
    from app.glossary import _call_json_schema

    out: dict[int, BlockLabel] = {}
    spans = list(_windows(len(texts)))
    for n, (jlo, jhi, clo, chi) in enumerate(spans, start=1):
        if should_stop is not None and should_stop():
            break
        user = _render(texts, clo, chi, jlo, jhi)
        try:
            payload = await _call_json_schema(
                model=model,
                system_prompt=_SYSTEM,
                user_content=user,
                schema=_SCHEMA,
                schema_name="block_roles",
                max_tokens=MAX_TOKENS,
                caller="structure_pass",
            )
        except Exception as exc:  # noqa: BLE001 — one window must not sink a book
            logger.warning("structure pass: blocks %d-%d not judged (%s)",
                           jlo, jhi - 1, exc)
            if on_error:
                on_error(exc)
            if on_progress:
                on_progress(n, len(spans))
            continue
        for row in (payload or {}).get("labels") or []:
            try:
                i = int(row["id"])
                role = str(row["role"])
            except (KeyError, TypeError, ValueError):
                continue
            # Only inside the judged span, and only a role we asked for. A model
            # that relabels a context block, or invents a role, is answering a
            # question we did not put — and its answer is not kept.
            if not (jlo <= i < jhi) or role not in ROLES:
                continue
            out[i] = BlockLabel(
                role=role,
                joins_prev=bool(row.get("joins_prev")),
                glue="" if row.get("join") == "none" else " ",
            )
        if on_progress:
            on_progress(n, len(spans))
    return out


def plan_joins(labels: dict[int, BlockLabel],
               count: int) -> list[tuple[int, int, str]]:
    """Which seams to close, as (earlier, later, glue) in reading order.

    A seam is closed only when BOTH sides were judged and neither is verse: the
    model is asked not to join verse, and this refuses to anyway. A poem read as
    prose is the one damage from this pass a reader could not undo by hand.
    """
    joins: list[tuple[int, int, str]] = []
    for i in range(1, count):
        here, prev = labels.get(i), labels.get(i - 1)
        if here is None or prev is None or not here.joins_prev:
            continue
        if here.role == "verse" or prev.role == "verse":
            continue
        # …nor onto a heading, in either direction. A heading does not continue
        # into prose and prose does not continue into a heading. Reported from a
        # real book: the extractor had merged a subheading with the opening of
        # the paragraph under it into ONE block, the model called that block a
        # heading (reasonably — it opens with one), and the seam then absorbed
        # the rest of the paragraph into it. The reader got a whole paragraph
        # set in heading weight.
        if here.role == "heading" or prev.role == "heading":
            continue
        joins.append((i - 1, i, here.glue))
    return joins


def summarise(labels: dict[int, BlockLabel], count: int) -> dict:
    """What the pass would do, for a receipt the reader sees before it happens."""
    from collections import Counter

    roles = Counter(l.role for l in labels.values())
    return {
        "judged": len(labels),
        "blocks": count,
        "roles": dict(roles),
        "joins": len(plan_joins(labels, count)),
    }


# ── applying the labels ─────────────────────────────────────────────────────
#
# THE RULE, learned by breaking it. The first prototype rebuilt `<body>` from the
# `p` and `h*` elements it recognised, and the book came out 2759 word
# occurrences lighter: the source held 142 `<blockquote>`, 12 `<dt>`, 12 `<dd>`,
# `<section>` and `<code>`, and everything that was not a matched block tag was
# silently dropped. `epubcheck` was clean and the chapters read correctly — only
# a word-count diff found it. See docs/PDF_STRUCTURE_CLEANUP_INVESTIGATION.md §6e.
#
# So: edit the existing tree IN PLACE. Never rebuild the document. That rule is
# already in this codebase twice — `proofReplaceInHtml` walks text nodes so it
# cannot touch markup, and `_patch_nav` edits nodes rather than rewriting — and
# the prototype ignored both.
#
# And the function checks its own work: if the character invariant below does not
# hold, it returns the INPUT. A structure pass that cannot prove it kept the
# text must not be allowed to have an opinion about it.

#: Which elements carry a block of text. Deliberately not `dt`/`dd`/`li` — those
#: are already structured, and a book that has them did not need this pass for
#: them.
BLOCK_TAGS = ("p", "h1", "h2", "h3", "h4", "h5", "h6")

#: What each role becomes. A role that only needs a class keeps its tag, so a
#: quotation inside a `<blockquote>` stays inside it.
_CLASS_FOR = {"verse": "libyx-verse", "caption": "libyx-caption"}

#: Longest block this will PROMOTE to a heading. Measured over the hand-marked
#: sheets: every genuine heading is 35 characters or fewer, median 15, and the
#: single longer one (54) is a subheading the extractor had merged with the
#: opening of the paragraph under it. The cap is set far above the real range
#: because it is not trying to judge headings — it is refusing the one outcome a
#: reader cannot live with, a paragraph set in heading weight. A block this long
#: that the model calls a heading is prose with a heading glued to its front,
#: and the honest answer is to leave its tag alone rather than to guess where
#: the heading ends.
MAX_PROMOTE_CHARS = 120


def _ink(text: str) -> str:
    """Every non-whitespace character, in order.

    THE INVARIANT. Unchanged by both glues — "cold" + " " + "preserved" and
    "burn" + "" + "ing" both leave the ink alone — and broken by any deletion,
    duplication or reordering. Whitespace is the one thing this pass may change,
    because joining two blocks is exactly a whitespace edit.
    """
    return "".join(text.split())


def _blocks(root):
    """Every block element in document order, wherever it sits in the tree."""
    from lxml import etree

    ns = "{http://www.w3.org/1999/xhtml}"
    want = set(BLOCK_TAGS) | {ns + t for t in BLOCK_TAGS}
    return [el for el in root.iter() if isinstance(el.tag, str) and el.tag in want]


def _absorb(into, other, glue: str) -> None:
    """Move `other`'s content onto the end of `into`, then unlink `other`.

    Nodes are MOVED, not serialised and re-parsed: a block whose sentence
    continues may carry an `<em>` or a note reference, and stringifying it would
    either lose the markup or double-escape it.
    """
    tail = list(into)
    if other.text:
        if tail:
            tail[-1].tail = (tail[-1].tail or "") + glue + other.text
        else:
            into.text = (into.text or "") + glue + other.text
    elif glue and (list(other) or other.text):
        if tail:
            tail[-1].tail = (tail[-1].tail or "") + glue
        else:
            into.text = (into.text or "") + glue
    for child in list(other):
        into.append(child)
    parent = other.getparent()
    if parent is not None:
        # `other`'s own tail is text that followed it in ITS parent and belongs
        # to neither block — hand it to whatever now precedes that position,
        # rather than dropping it. This is one of the ways the prototype lost text.
        if other.tail:
            prev = other.getprevious()
            if prev is not None:
                prev.tail = (prev.tail or "") + other.tail
            else:
                parent.text = (parent.text or "") + other.tail
        parent.remove(other)


def _adjacent(first, second) -> bool:
    """True when nothing with text in it sits between the two blocks.

    A seam is a page or column break, so the two halves are neighbours. When
    they are not — a stray line of loose text between them, a figure, a block
    this pass does not handle — joining them would step over whatever is in the
    way and change the reading order.
    """
    if first.getparent() is not second.getparent():
        return False
    node = first
    while True:
        if node.tail and node.tail.strip():
            return False
        node = node.getnext()
        if node is None:
            return False
        if node is second:
            return True
        if "".join(node.itertext()).strip():
            return False


def apply_labels(xhtml: bytes, labels: dict[int, BlockLabel]) -> tuple[bytes, dict]:
    """Rewrite one document's structure from its labels. Returns (bytes, tally).

    Returns the INPUT unchanged when nothing was judged, when nothing would
    change, or when the ink invariant fails. The last case is the important one:
    it is the guard that the prototype did not have.
    """
    from lxml import etree

    tally = {"joined": 0, "verse": 0, "listitem": 0, "caption": 0,
             "demoted": 0, "promoted": 0, "too_long_to_promote": 0, "refused": 0}
    if not labels:
        return xhtml, tally
    try:
        root = etree.fromstring(xhtml)
    except Exception:
        logger.warning("structure pass: document not parseable, left alone")
        return xhtml, tally

    before = _ink("".join(root.itertext()))
    blocks = _blocks(root)
    ns = "{http://www.w3.org/1999/xhtml}"

    def bare(el) -> str:
        return el.tag.split("}")[-1]

    # Seams first, latest first so earlier indices stay valid.
    for a, b, glue in reversed(plan_joins(labels, len(blocks))):
        if a >= len(blocks) or b >= len(blocks):
            continue
        if not _adjacent(blocks[a], blocks[b]):
            # Something with text in it sits between them. Closing the seam
            # would move that text AFTER the joined block, which is a reordering
            # rather than a loss — the ink invariant catches it, but it would
            # then refuse the whole document over one seam. Skip this seam only.
            logger.debug("structure pass: seam %d-%d has text between it", a, b)
            continue
        _absorb(blocks[a], blocks[b], glue)
        blocks[b] = None
        tally["joined"] += 1

    # Then the roles, on what survived.
    for i, el in enumerate(blocks):
        if el is None:
            continue
        lab = labels.get(i)
        if lab is None:
            continue
        tag, role = bare(el), lab.role
        pre = ns if el.tag.startswith("{") else ""
        # The tag first, and it turns on ONE question: is this a heading? Any
        # other role in an h-tag is prose in heading's clothing, which is the
        # defect that started all of this — sixteen lines of a poem set as
        # sixteen `<h2>`. Classing them without demoting them would have left
        # every one of them a heading in the table of contents.
        if role == "heading" and tag == "p":
            # Plain length, spaces included — that is how the ground-truth
            # sheets measure a block, so it is the number the cap was justified
            # against. Ink length would silently be a tighter cap than the
            # measurement says.
            if len(" ".join("".join(el.itertext()).split())) > MAX_PROMOTE_CHARS:
                tally["too_long_to_promote"] += 1
            else:
                el.tag = pre + "h2"
                tally["promoted"] += 1
        elif role != "heading" and tag.startswith("h"):
            el.tag = pre + "p"
            tally["demoted"] += 1
        # Then the class, which is additive and independent of the tag.
        if role in _CLASS_FOR:
            el.set("class", _CLASS_FOR[role])
            tally[role] += 1
        elif role == "listitem":
            el.set("class", "libyx-listitem")
            tally["listitem"] += 1

    # The book's own prolog, not a fresh one: a document that loses its
    # `<!DOCTYPE html>` is one a strict reader may render in quirks mode.
    from app.source_edit import _serialise

    out = _serialise(root, xhtml)
    if _ink("".join(etree.fromstring(out).itertext())) != before:
        # The whole safety property. A pass that cannot prove it kept every
        # character does not get to change the book.
        logger.error("structure pass: text would have changed — document left alone")
        tally = {k: 0 for k in tally}
        tally["refused"] = 1
        return xhtml, tally
    return out, tally


# ── a whole book ────────────────────────────────────────────────────────────
#
# The reader chooses which documents the pass reads, and that choice is the
# main lever on its price: the notes, the bibliography and the index of a
# scholarly book are routinely a third of its blocks, and a reader who only
# reads the chapters has no reason to pay for them.

#: Documents run side by side. Each one's windows stay in order — a document is
#: judged in context — but nothing ties one chapter's calls to the next's.
#: `_acompletion_with_backoff` holds the per-provider limits underneath.
CONCURRENCY = 4

#: Failed windows in a row, with none succeeding, before the book is abandoned.
#: A rejected key, an unknown model or an exhausted quota fails every window the
#: same way, and fifty identical failures cost a reader minutes to learn what
#: the first one already said.
GIVE_UP_AFTER = 3


def _is_skipped_document(href: str, item_id: str, properties: str) -> bool:
    """Documents the pass never reads, whatever the reader ticked.

    The navigation document is Libyx's to keep in step, not prose; the colophon
    is Libyx's own page, and its headings are headings — a run over a finished
    book demoted all four of them to paragraphs.
    """
    if "nav" in properties.split():
        return True
    name = href.rsplit("/", 1)[-1].lower()
    return "colophon" in name or "colophon" in item_id.lower()


def spine_documents(epub_bytes: bytes) -> list[tuple[str, str]]:
    """(manifest id, zip path) of every document the pass may read, in spine order."""
    import io
    import posixpath
    import zipfile

    from lxml import etree

    from app.epub_resplit import _find_opf_path, _q

    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        opf_path = _find_opf_path(zin)
        opf_dir = posixpath.dirname(opf_path)
        opf = etree.fromstring(zin.read(opf_path))
        names = set(zin.namelist())
    manifest = opf.find(_q("manifest"))
    spine = opf.find(_q("spine"))
    if manifest is None or spine is None:
        return []
    items = {it.get("id"): it for it in manifest.iter(_q("item"))}
    out: list[tuple[str, str]] = []
    for ref in spine.iter(_q("itemref")):
        item = items.get(ref.get("idref"))
        if item is None:
            continue
        if (item.get("media-type") or "") != "application/xhtml+xml":
            continue
        href = item.get("href") or ""
        item_id = item.get("id") or ""
        if _is_skipped_document(href, item_id, item.get("properties") or ""):
            continue
        full = posixpath.normpath(posixpath.join(opf_dir, href) if opf_dir else href)
        if full in names:
            out.append((item_id, full))
    return out


def _block_texts(xhtml: bytes) -> list[str] | None:
    """The text of each block `apply_labels` will address, in the same order.

    The SAME partition, from the same function: an index from any other block
    list would name a different paragraph (D-404).
    """
    from lxml import etree

    try:
        root = etree.fromstring(xhtml)
    except Exception:  # noqa: BLE001 — an unparseable document is left alone
        return None
    return [" ".join("".join(el.itertext()).split()) for el in _blocks(root)]


@dataclass
class BookResult:
    """What a whole-book run did. `epub_bytes` is the input when nothing changed."""

    epub_bytes: bytes
    documents: int = 0
    changed: int = 0
    blocks: int = 0
    judged: int = 0
    tally: dict | None = None
    #: The first failure, worded by the provider. Enough to tell a reader why.
    error: str = ""
    failed_windows: int = 0
    stopped: bool = False


def window_count(epub_bytes: bytes, chapter_ids: set[str] | None = None) -> int:
    """How many requests a run over these documents makes — the progress total."""
    import io
    import zipfile

    total = 0
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        for item_id, name in spine_documents(epub_bytes):
            if chapter_ids is not None and item_id not in chapter_ids:
                continue
            texts = _block_texts(zin.read(name)) or []
            total += sum(1 for _ in _windows(len(texts)))
    return total


async def restructure_epub(
    epub_bytes: bytes,
    *,
    model: str,
    chapter_ids: set[str] | None = None,
    on_progress=None,
) -> BookResult:
    """Label and apply, document by document. Never raises for one bad document.

    `chapter_ids` are manifest ids — the address the reading view already uses
    for a chapter. None means every document the pass may read.
    """
    import asyncio
    import io
    import zipfile

    from app.source_edit import _replace_entry

    docs = [(i, n) for i, n in spine_documents(epub_bytes)
            if chapter_ids is None or i in chapter_ids]
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        raw = {n: zin.read(n) for _i, n in docs}
    texts = {n: _block_texts(raw[n]) for _i, n in docs}
    total = sum(sum(1 for _ in _windows(len(t or []))) for t in texts.values())

    result = BookResult(epub_bytes=epub_bytes, documents=len(docs),
                        tally={k: 0 for k in ("joined", "verse", "listitem",
                                              "caption", "demoted", "promoted",
                                              "too_long_to_promote", "refused")})
    state = {"done": 0, "ok": 0}

    def progress(_n: int, _of: int) -> None:
        state["done"] += 1
        if on_progress:
            on_progress(state["done"], total)

    def failed(exc: Exception) -> None:
        result.failed_windows += 1
        if not result.error:
            result.error = str(exc)

    def stop() -> bool:
        if (state["done"] - result.failed_windows == 0
                and result.failed_windows >= GIVE_UP_AFTER):
            result.stopped = True
        return result.stopped

    gate = asyncio.Semaphore(CONCURRENCY)
    labelled: dict[str, dict[int, BlockLabel]] = {}

    async def one(name: str) -> None:
        blocks = texts[name]
        if not blocks:
            return
        async with gate:
            if stop():
                return
            labelled[name] = await label_blocks(
                blocks, model=model, on_progress=progress,
                on_error=failed, should_stop=stop)

    await asyncio.gather(*(one(n) for _i, n in docs))

    current = epub_bytes
    for _i, name in docs:
        result.blocks += len(texts[name] or [])
        labels = labelled.get(name) or {}
        result.judged += len(labels)
        if not labels:
            continue
        out, tally = apply_labels(raw[name], labels)
        for k, v in tally.items():
            result.tally[k] = result.tally.get(k, 0) + v
        if out != raw[name]:
            current = _replace_entry(current, name, out)
            result.changed += 1
    if result.changed:
        # The marks written above are only visible with rules for them, and a
        # book imported before `app/pdf_style.py` has none. Once per book.
        from app.pdf_style import ensure

        current = ensure(current)
    result.epub_bytes = current
    return result
