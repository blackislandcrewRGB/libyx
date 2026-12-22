"""Behaviour fingerprint of every path that reads, walks or writes `book.toc`.

The TOC normalisation (`docs/TOC_NORMALISATION_INVESTIGATION.md`) turns
`book.toc` into an owned type behind `app/epub_backend.py`. "No behaviour
change" is the whole claim, so it needs a fingerprint that fails when the
behaviour changes and does not fail for any other reason.

The session-362 adapter harness proved the *production write path*: it hashed
every zip entry of the delivered EPUB, which carries nav.xhtml and toc.ncx and
therefore the TOC's order, nesting, hrefs, titles and NCX ids. This extends it
to the six consumers those bytes never reach — the paid TOC translation, the
preview prune (written to a file, not merely projected: it empties the TOC for
a sixth of the library, and what that empties into is decided at write time),
the Part overlay, the cached-TOC replay, all three pdf_epub builders and the
afterword — and adds an explicit in-memory projection so a structural
change is named rather than inferred from a byte diff.

**`uid` is deliberately not in the projection.** Phase 0 §3 measured it as a
write-time artefact: `None` on read for all 167 nav-bearing books, synthesised
by `ensure_toc_uids`, `None` again when the output is re-read. Hashing it would
produce diffs that mean nothing. It is not unproven, though — the synthesised
uids are the `navPoint id` attributes in `toc.ncx`, whose bytes are hashed
separately under `written.ncx`, which is what catches a change to
`ensure_toc_uids`' counter (Phase 0 §8.1).

Read-only with respect to the corpus and WORK_DIR: books are opened, never
written back, and every output goes to the path given by `--out` plus a
private temporary directory.

Two layers, because they cost three orders of magnitude apart:

  * a **sweep** of the read side over every book in the corpus (~26 s) — both
    `ignore_ncx` settings and the title map, hashed per book (§5.4 item 8);
  * a **deep sample** taken all the way to written files: the stratified 120
    plus, via `--include`, whatever set the change under test is predicted to
    affect. Naming that set is not a convenience. Stratifying on standing
    classes has twice failed to contain the books actually changing, and a
    fingerprint that misses them is not a proof of anything but the rest.

Usage (repo root, the venv interpreter — `python3` lacks the deps):

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/toc_fingerprint.py \
        --out /tmp/toc-before.json --include /tmp/affected.txt

    # after the change
    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/toc_fingerprint.py \
        --out /tmp/toc-after.json --include /tmp/affected.txt
    diff /tmp/toc-before.json /tmp/toc-after.json && echo IDENTICAL

`--include` takes a JSON list of book filenames or one per line, so a probe
under `scripts/diag/` can write the set and the commit brief can point at it.

Determinism is a precondition, not an assumption: run it twice on an untouched
tree and diff the two outputs before trusting a third run. `dcterms:modified`
is pinned, the LLM is replaced by a pure function of the input, and every
mapping is written sorted.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import warnings
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import corpus  # noqa: E402  (scripts/ is on the path above)

import app.epub as appepub  # noqa: E402
from app.colophon import inject_colophon  # noqa: E402
from app.epub import (  # noqa: E402
    _build_toc_title_map, epub_safe_write, prune_toc_to_href, safe_read_epub,
    spine_documents_from_book,
)
from app.epub_backend import (  # noqa: E402
    TocHeading, TocLeaf, documents, is_ncx, is_toc_link, is_toc_section)
from app.polish_prompts import build_polish_system_prompt  # noqa: E402
from app.rebuild import _apply_cached_toc, harvest_toc_titles  # noqa: E402
from app.translatability import _derive_part_map, _walk_toc_parts  # noqa: E402
from app.jobs import select_preview_chapter  # noqa: E402
from app.translation_notes import inject_afterword  # noqa: E402
from app.translator import (  # noqa: E402
    _build_system, _build_system_message, _build_toc_system_prompt,
    translate_book_toc,
)

#: The colophon body is fixed so the injection is a function of the book alone.
COLOPHON_XHTML = (
    "<?xml version='1.0' encoding='utf-8'?>"
    "<html xmlns='http://www.w3.org/1999/xhtml'><head><title>c</title></head>"
    "<body><section epub:type='copyright-page' "
    "xmlns:epub='http://www.idpf.org/2007/ops'><p>fixed colophon</p></section>"
    "</body></html>"
)
AFTERWORD_XHTML = (
    "<?xml version='1.0' encoding='utf-8'?>"
    "<html xmlns='http://www.w3.org/1999/xhtml'><head><title>a</title></head>"
    "<body><p>fixed afterword</p></body></html>"
)
#: Any `mkdtemp` path, whatever the platform spells it — the one thing an
#: error message can carry that differs between two runs of one tree.
_TMPDIR_RE = re.compile(r"(?:/private)?(?:/var/folders/[^\s'\"]+?|/tmp)/tmp\w+")

@functools.lru_cache(maxsize=1)
def _corpus_roots() -> tuple[str, ...]:
    """The shelf's directories, longest first, so a nested root is replaced
    before its parent swallows it.

    Resolved on first use rather than at import. `corpus.roots()` exits the
    process when `LIBYX_CORPUS` is unset, and this module is imported by
    `tests/test_fingerprint_errstr_redacts_the_shelf.py`; an import that can
    end the run is not something a test suite should have to arrange around.
    """
    return tuple(sorted((str(r) for r in corpus.roots()), key=len, reverse=True))
#: What follows `<corpus>` once the root has been substituted: the shelf's
#: category folders and the book's own file name. It runs to the next quote
#: rather than to the next space, because both carry spaces — a category is
#: `2. Mellan (35-75k ord)` and a title is a title — and stopping at a space
#: left most of the path standing. An unquoted path therefore takes the rest
#: of the message with it, which over-redacts; that is the right way round for
#: a rule whose whole job is to not leak.
_CORPUS_PATH_RE = re.compile(r"""<corpus>[^'"]*""")

# ── the leak guard ──────────────────────────────────────────────────────────
#
# D-610 says four things must never be committed, and one of them is "paths and
# names out of a single machine". Five instances of that class have now been
# found in this harness and its neighbours, and every one was found because a
# person went looking — `errstr` substituting the root and leaving the shelf
# behind it standing was the fifth. None was found by a test, because the only
# thing that ever failed was a diff, and a diff is happy with a leak as long as
# both runs leak identically.
#
# So the artefact checks itself. Not as advice in a docstring: as a condition
# the run reports and exits non-zero on.

#: Fields whose values ARE book file names, by construction. The artefact is
#: indexed by book — `_meta.files` is the sample, `_all` and the deep sample are
#: keyed by name — and an index is not a leak. Dict KEYS are never checked for
#: the same reason; only values are.
_INDEX_FIELDS = {
    ("_meta", "files"),
    ("_meta", "unreadable"),
    ("_meta", "outputs_without_ncx"),
    ("_meta", "sample", "included_missing"),
}

#: What a leaked string looks like without knowing whose machine it came from.
#: `.epub` is here because the one thing an EPUB's own internals never contain
#: is another EPUB's file name — every href inside a book is `.xhtml`, `.css`,
#: `.ncx` or an image — so a `.epub` in a VALUE came from the shelf.
_LEAK_RES = (
    ("an absolute path", re.compile(
        r"/(?:Users|home|Volumes|var/folders|private/var|private/tmp|tmp)/")),
    ("a home directory", re.compile(r"\$HOME|~/[A-Za-z]")),
    # Windows is Fas 2 and the release pipeline already builds for it, so a
    # future artefact can be measured on a machine whose paths none of the
    # rules above can see. One regex now beats finding out later.
    ("a Windows path", re.compile(r"[A-Za-z]:\\|\\Users\\|%USERPROFILE%", re.I)),
)
#: Any file name ending `.epub` or `.pdf`, captured so the next rule can ask
#: WHOSE it is.
_BOOK_FILE_RE = re.compile(r"[^/\s'\"]+\.(?:epub|pdf)\b", re.I)
#: …and the ones that are the harness's, not the shelf's. Every file this probe
#: writes has a constant name inside a `mkdtemp` that `errstr` already redacts
#: to `<tmp>`, so `<tmp>/preview.epub` says nothing about a machine. Measured:
#: without this the D-629 pair reported 6 offences and all 6 were these.
_OWN_FILES = {"preview.epub", "out.epub", "harvest-delivered.epub",
              "pdf-book.epub", "pdf-article.epub", "pdf-magazine.epub",
              "fixture.pdf"}


@functools.lru_cache(maxsize=512)
def _component(token: str) -> re.Pattern:
    """`token` where a path would put it: bounded by `/`, or the whole string.

    A corpus root is itself an absolute path and matches as one component
    chain; a category folder only counts when something walked into it.
    """
    return re.compile(r"(?:^|/)" + re.escape(token) + r"(?:/|$)")


@functools.lru_cache(maxsize=1)
def _shelf_tokens() -> tuple[str, ...]:
    """Every directory name between a corpus root and a book, plus the roots.

    Longest first, so the report names the most specific token that matched.
    These are the strings that identify one person's library — `Skönlitteratur`
    and `2. Mellan (35-75k ord)` say as much about a shelf as the root does, and
    the `errstr` bug leaked exactly them.
    """
    tokens: set[str] = set()
    for root in corpus.roots():
        tokens.add(str(root))
        for sub in root.rglob("*"):
            if sub.is_dir():
                tokens.add(sub.name)
    return tuple(sorted((t for t in tokens if len(t) > 3), key=len, reverse=True))


def leaks(result: Any, shelf: tuple[str, ...] | None = None) -> list[str]:
    """Every string VALUE in the artefact that carries this machine.

    Returns one line per offence, `path.to.field: why — the string`, capped so
    a systemic leak reports as a list rather than as a wall.
    """
    tokens = _shelf_tokens() if shelf is None else shelf
    out: list[str] = []

    def check(text: str, path: tuple) -> None:
        for token in tokens:
            # As a PATH COMPONENT, not as a substring. Measured on the D-629
            # pair: a bare `in` reported 41 offences in each run and all 41
            # were the same false positive — a category folder named
            # `Meditation` matching chapter titles like "The River
            # Meditation". A rule whose first real run is 100 % noise is a
            # rule that gets switched off, so the token must be delimited the
            # way a path delimits it.
            if _component(token).search(text):
                out.append(f"{'.'.join(path)}: the shelf ({token!r}) — {text[:90]}")
                return
        for why, rx in _LEAK_RES:
            if rx.search(text):
                out.append(f"{'.'.join(path)}: {why} — {text[:90]}")
                return
        # Nothing inside a book names a book file: every href in an EPUB is a
        # `.xhtml`, a stylesheet or an image. A `.epub` in a VALUE therefore
        # came from the shelf — unless it is one this probe wrote itself.
        for hit in _BOOK_FILE_RE.findall(text):
            if hit not in _OWN_FILES:
                out.append(f"{'.'.join(path)}: a book file name ({hit!r})"
                           f" — {text[:90]}")
                return

    def walk(node: Any, path: tuple) -> None:
        if path in _INDEX_FIELDS or len(out) > 40:
            return
        if isinstance(node, str):
            check(node, path)
        elif isinstance(node, dict):
            for key, value in node.items():
                walk(value, path + (str(key),))
        elif isinstance(node, (list, tuple)):
            for i, value in enumerate(node):
                walk(value, path + (str(i),))

    walk(result, ())
    return out


GLOSSARY = {"Alpha": "Alfa", "the Council": "Rådet", "Widget": "Manick"}
TARGET = "Swedish"


class _FixedDT(datetime):
    """`dcterms:modified` is the one field a write puts in the file that is a
    function of the clock rather than of the book."""

    @classmethod
    def now(cls, tz=None):  # noqa: D102
        return datetime(2026, 1, 2, 3, 4, 5, tzinfo=tz)


#: An EPUB-internal item path: a file name, optionally with directories, whose
#: extension is one an EPUB container actually holds. `.epub` is deliberately
#: absent — a book file name is `leaks()`'s job and is redacted as a corpus
#: path, not as an item.
_ITEM_EXT = ("xhtml|html|htm|xml|ncx|opf|css|jpe?g|png|gif|svg|webp|tiff?"
             "|otf|ttf|woff2?|js|mp3|mp4|smil")
_ITEM_PATH_RE = re.compile(
    r"(?<![\w/<])(?:[\w%~()\-. ]+/)*[\w%~()\-. ]+\.(?:" + _ITEM_EXT + r")\b",
    re.I)


def _redact_item(match: "re.Match[str]") -> str:
    """`OEBPS/images/Two_Names_And_A_City.jpg` → `<item:4c94>.jpg`."""
    raw = match.group(0)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:4]
    return f"<item:{digest}>.{raw.rsplit('.', 1)[-1]}"


def errstr(exc: BaseException, limit: int = 120) -> str:
    """An exception as a STABLE string.

    A recorded error is a fingerprint field like any other, and several of them
    quote a path — `EpubParseError` names the file it could not open, and that
    file lives under a fresh `mkdtemp` every run. Recording it raw made the
    harness non-deterministic for exactly the books whose write fails, which is
    the class the fingerprint most needs to pin (§5.4 item 7: a book that
    cannot be written is fingerprinted by the exception it raises).

    It survived two determinism checks because no failing book was in the
    sample either time — the same blind spot `--include` exists to close.

    The corpus path goes the same way, for a different reason: it is stable on
    one machine, so it is not a determinism problem, but it puts a developer's
    library path — and, in the filename, a book title — into the artefact
    (D-610), and it makes two people's baselines incomparable for the same
    book. The probe is told where the shelf is by `LIBYX_CORPUS` precisely so
    it can run on someone else's; the fingerprint should not undo that.

    Both halves of that, and the second one was missing: substituting the root
    left the shelf categories, the author and the title standing behind
    `<corpus>/`. What identifies the book to a reader of the artefact is the
    part after the root, not the root.

    **A third redaction, and it is a wholesale one (D-646).** A path *inside*
    the EPUB is neither an absolute path nor a `.epub` name, so neither this
    function's corpus substitution nor `leaks()` ever saw it — and one recorded
    error in the artefact named an image file carrying two people's given
    names, a city and a date range, straight out of a real book.

    No rule was calibrated, because there was nothing to calibrate on: the
    whole candidate population is **six** recorded error strings that name an
    internal path, of which **one** identifies anybody `[measured]`. A rule
    fitted to one positive is not a rule. So the class goes wholesale — every
    internal item path in a recorded error becomes `<item:HHHH>.<ext>`.

    The extension survives because it is what usually carries the diagnosis (a
    missing `.js` and a missing `.ncx` are different failures), and the four
    hex digits are a stable digest of the path, so two errors about the same
    item still read as the same item and the field stays deterministic.

    **What it deliberately does not cover:** internal file names everywhere
    ELSE in the artefact. `written.zip` and `preview_write.zip` record every
    entry name, and the TOC projections record every href — measured on the
    corpus artefact, 63 446 distinct internal paths in 432 719 occurrences,
    of which some 12-17 % carry a title-shaped word run
    (`Monstrous_Regiment_split_029.html`, `Sherlock_Holmes_Omnibus_split_028`)
    `[measured 2026-09-08]`. Those are not an oversight and not covered here:
    the fingerprint IS a projection of hrefs and entry names, and hashing them
    would make a diff unreadable. The artefact also names every book as a
    top-level key by design, because a diff has to say which book. A recorded
    error is the one place where the path is incidental rather than the
    subject, which is why it is the one place this fires.
    """
    text = f"{type(exc).__name__}: {exc}"
    text = _TMPDIR_RE.sub("<tmp>", text)
    text = _ITEM_PATH_RE.sub(_redact_item, text)
    for root in _corpus_roots():
        text = text.replace(root, "<corpus>")
    # …and then everything the root was standing in front of. Replacing the
    # root alone left `<corpus>/Icke-skönlitteratur/2. Mellan (35-75k
    # ord)/<author>-<title>.epub` in the artefact, which is a shelf's
    # categories and a book's title and author — the exact thing the paragraph
    # above says this function removes. It has been that way since the
    # function was written; three books of the corpus record such an error, so
    # it never showed up in a green run.
    text = _CORPUS_PATH_RE.sub("<corpus>/<book>", text)
    return text[:limit]


def sha(value: Any) -> str:
    raw = value if isinstance(value, bytes) else json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


# ── the projection ──────────────────────────────────────────────────────────


def project(toc: Any) -> dict:
    """`book.toc` as data: container type, order, nesting, hrefs, titles.

    Everything a reader of the table of contents can observe, and nothing that
    only the writer decides. `uid` is excluded (see the module docstring); so
    is object identity, which is why the walkers that write titles back in
    place are fingerprinted by their result rather than by their mechanism.
    """
    def node(n: Any) -> Any:
        if n is None:
            return ["None"]
        # The owned entries render as the backend shapes they stand for, so a
        # projection taken before the flip and one taken after are comparable.
        # A `TocLeaf` IS what `Link` encoded and a `TocHeading` IS what
        # `(Section, [children])` encoded; rendering them as new tags would
        # make every book in the corpus "differ" at the flip and say nothing
        # about behaviour. The distinctions this drops — `L-as-head`,
        # `S-bare`, a non-list `kids`, a `#list` — are exactly the shapes the
        # owned type cannot express, and each is separately recorded as
        # absent from the library (D-618, D-620, D-622, D-623).
        if isinstance(n, TocLeaf):
            return ["L", n.href, n.title]
        if isinstance(n, TocHeading):
            return [["S", n.href, n.title], "list", [node(c) for c in n.children]]
        if is_toc_link(n):
            return ["L", n.href, n.title]
        if isinstance(n, tuple):
            head = n[0] if len(n) else None
            kids = n[1] if len(n) > 1 else "<absent>"
            if is_toc_section(head):
                shape = ["S", getattr(head, "href", None), getattr(head, "title", None)]
            elif is_toc_link(head):
                shape = ["L-as-head", head.href, head.title]
            else:
                shape = ["?", type(head).__name__]
            if kids == "<absent>":
                return [shape, "<absent>"]
            if isinstance(kids, (list, tuple)):
                return [shape, type(kids).__name__, [node(c) for c in kids]]
            return [shape, "bare", node(kids)]
        if is_toc_section(n):
            return ["S-bare", getattr(n, "href", None), getattr(n, "title", None)]
        if isinstance(n, list):
            return ["#list", [node(c) for c in n]]
        if isinstance(n, str):
            return ["str", n]
        return ["?", type(n).__name__]

    def depth(x: Any, d: int = 1) -> int:
        if isinstance(x, list) and len(x) == 3 and x[2] and isinstance(x[2], list):
            return max([d] + [depth(c, d + 1) for c in x[2]])
        if isinstance(x, list) and len(x) == 3 and x[1] == "bare":
            return depth(x[2], d + 1)
        return d

    if isinstance(toc, (list, tuple)):
        entries = [node(e) for e in toc]
        return {
            "container": type(toc).__name__,
            "n": len(entries),
            "depth": max([0] + [depth(e) for e in entries]),
            "entries": entries,
        }
    return {"container": type(toc).__name__, "n": None, "depth": None,
            "entries": node(toc)}


def normalise(name: str, data: bytes) -> bytes:
    """Strip the ONE value a write puts in the file that the BOOK does not decide.

    `dcterms:modified` in the OPF is the clock, and is pinned at the source as
    well as here.

    **`dtb:uid` used to be stripped too, and is not any more (D-639).** The
    reason it was: for a book whose OPF carries no identifier ebooklib can bind,
    `EpubBook.__init__` mints a fresh `uuid4` (`ebooklib/epub.py:589`) on every
    read, so two reads of one file produced two identities and the NCX bytes
    differed between two runs of an untouched tree — 2 of 1 003 books. That was
    normalised out rather than pinned, and the note here said so.

    Normalising it was the wrong trade, and the size of the wrong is measurable:
    the field reaches the delivered file, so the fingerprint was agreeing not to
    see a difference a user could. `_backfill_missing_uid` now gives those books
    an identifier derived from the book itself, and with the clause gone a
    determinism control over the whole corpus is **0 of 1 003** where the same
    control against the unfixed tree is **exactly 2** — which is the
    measurement, and it is only visible because the clause is gone.
    """
    if name.endswith(".opf"):
        data = re.sub(rb'<meta property="dcterms:modified">[^<]*</meta>',
                      b'<meta property="dcterms:modified">X</meta>', data)
    return data


def zip_fingerprint(path: Path) -> list:
    """Every entry of the written EPUB, with `normalise` applied.

    **`date_time` is the fourth element, and used not to be (D-645).** This
    projection recorded `(filename, sha, compress_type)` and nothing anywhere
    said that was a choice — the audit graded it (c′), the only one of 26
    rules that stopped: the instrument declined to see a difference a user
    could. Measured, 8 of 12 books' archive timestamps differed between two
    writes 1.2 s apart, because the backend filled them from the wall clock.

    Recording it was never available on its own. A recorded wall clock makes
    every before/after pair differ for every book, which is an instrument that
    reports noise; the pin in `write_book` is what makes the field worth
    reading, and the two are one change.

    CRC is still not recorded, and now for a stated reason: it is a checksum of
    the same bytes `sha` already hashes, so it can differ only when `sha`
    does."""
    out = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            data = normalise(info.filename, zf.read(info.filename))
            out.append([info.filename, sha(data), info.compress_type,
                        list(info.date_time)])
    return out


def _named_bytes(path: Path) -> dict:
    """nav.xhtml and toc.ncx hashed under their own names.

    They are already inside `zip_fingerprint`; naming them means a diff says
    *the table of contents moved* instead of *some entry moved*. `ncx` is also
    where the synthesised uids live, so it is the only thing that fails when
    `ensure_toc_uids`' counter changes — which makes `has_ncx` load-bearing
    rather than trivia. `uid` is deliberately outside the projection (module
    docstring), so the NCX bytes are the ONLY place a uid change can surface.

    An output without one is therefore worth naming, and measured, it is not a
    hole: ebooklib writes `toc.ncx` only for a book carrying an NCX item
    (`ebooklib/epub.py:1353`) and its nav writer reads href and title alone
    (`:1145-1170`), so for those 4 books of 1 000 the synthesised uids reach no
    file at all. Nothing to see rather than something missed — but the run
    prints which books, because the difference is only knowable by looking."""
    out: dict[str, Any] = {"nav": None, "ncx": None, "has_ncx": False}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            low = name.lower()
            if low.endswith(".ncx"):
                out["ncx"] = sha(normalise(name, zf.read(name)))
                out["has_ncx"] = True
            elif low.endswith(("nav.xhtml", "nav.html", "toc.xhtml")):
                out["nav"] = sha(normalise(name, zf.read(name)))
    return out


# ── the LLM, replaced by a pure function ────────────────────────────────────


async def _fake_llm(blocks_payload, system_text, model, caller):
    """What `_post_blocks_to_llm` would return, deterministically.

    Records the payload it was handed — ids, order and the exact titles — so a
    change in what `_collect_toc_items` gathers or how it numbers the batch
    fails here rather than silently costing a different amount of money."""
    _SENT.append([[b["id"], b["html"]] for b in blocks_payload])
    return [{"id": b["id"], "html": f"SV: {b['html']}"} for b in blocks_payload]


_SENT: list = []


# ── per-book fingerprint ────────────────────────────────────────────────────


class _Fired(logging.Handler):
    """Did `epub_safe_write`'s empty-TOC guard fire, and what did it say."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if "empty table of contents" in text:
            self.messages.append(text.split(" — ")[-1])


def _preview_chapter(book, doc_items, landmarks) -> tuple[str, str] | None:
    """The chapter a preview run would pick, by the production selector rather
    than by position — `select_preview_chapter` is what `jobs.py` calls, and the
    corpus-wide count this fingerprint is checked against was measured on it."""
    if not doc_items:
        return None
    (cid, name, _content), _why, _words = select_preview_chapter(
        doc_items, landmarks)
    return cid, name


def _reread(path: Path) -> Any:
    """The projection of a written EPUB, or the exception that stopped it.

    Its own failure, deliberately, because it used to take the surrounding
    block down with it. Both write blocks computed the zip hashes FIRST and
    re-read the file last, inside one `try` — so a book whose output cannot be
    re-opened lost the bytes that had already been measured, and the whole
    block collapsed to one error string.

    That is not a hypothetical. Three books of the reference library write an
    output ebooklib cannot re-read, and D-629 changed the NCX bytes of one of
    them — `navPoint id="6"` became `toc_Introduction_1` — with the fingerprint
    showing nothing at all. The prediction said 70 books and the instrument
    measured 69; the missing one was this, confirmed by hashing the two files
    directly.

    A failed re-read is worth recording on its own: it is how a book that
    cannot survive a round trip is fingerprinted. It is not worth spending the
    bytes for.
    """
    try:
        return project(safe_read_epub(path).toc)
    except Exception as exc:  # noqa: BLE001 — the failure IS the record
        return {"error": errstr(exc, 160)}


def book_fingerprint(path: Path, tmp: Path) -> dict:
    r: dict[str, Any] = {}

    # 1. Both readings. Production is ignore_ncx=True; the other is recorded
    #    because 40 books of the corpus disagree between nav and NCX (§4) and a
    #    normalisation must not quietly pick a side.
    base = safe_read_epub(path)
    r["read_true"] = project(base.toc)
    r["read_false"] = project(
        safe_read_epub(path, options={"ignore_ncx": False}).toc)
    r["toc_map"] = dict(sorted(_build_toc_title_map(base).items()))

    # 2. The Part overlay — the confidence-gated Section→spine mapping. Two
    #    functions, because the walker can succeed and the gate still reject.
    doc_items, _landmarks, _map, _fixed = spine_documents_from_book(base)
    try:
        r["parts"] = {
            "walk": _walk_toc_parts(base.toc),
            "map": {str(k): v for k, v in sorted(
                _derive_part_map(base.toc, doc_items,
                                 [False] * len(doc_items)).items())},
        }
    except Exception as exc:  # noqa: BLE001 — a walker crash IS the finding
        r["parts"] = {"error": errstr(exc, 120)}

    # 3. The one-chapter preview, all the way to a file. Projecting the pruned
    #    tree is not enough: `prune_toc_to_href` empties the TOC for a sixth of
    #    the library, and what that empties into is decided at WRITE time by the
    #    D-619 guard. A fingerprint that stops at the projection cannot see the
    #    bytes those previews actually ship.
    picked = _preview_chapter(base, doc_items, _landmarks)
    if picked is None:
        r["prune"] = {"error": "no spine documents"}
    else:
        cid, href = picked
        try:
            r["prune"] = {"href": href,
                          "after": project(prune_toc_to_href(base.toc, href))}
        except Exception as exc:  # noqa: BLE001
            r["prune"] = {"href": href,
                          "error": errstr(exc, 120)}
        pbook = safe_read_epub(path)
        pout = tmp / "preview.epub"
        fired = _Fired()
        logging.getLogger("app.epub").addHandler(fired)
        # This module silences logging wholesale so a corpus run is readable;
        # the guard's warning is evidence, so it is let through for this write.
        logging.disable(logging.NOTSET)
        try:
            pbook.spine = [e for e in pbook.spine
                           if (e[0] if isinstance(e, tuple) else e) == cid]
            before_n = len(pbook.toc)
            pbook.toc = prune_toc_to_href(pbook.toc, href)
            emptied = not pbook.toc
            epub_safe_write(pbook, pout, target_language=TARGET)
            r["preview_write"] = {
                "toc_before": before_n,
                "emptied_by_prune": emptied and before_n > 0,
                "already_empty": before_n == 0,
                "guard_fired": bool(fired.messages),
                "guard_said": fired.messages[0] if fired.messages else None,
                "zip": zip_fingerprint(pout), **_named_bytes(pout),
                "reread": _reread(pout),
            }
        except Exception as exc:  # noqa: BLE001
            r["preview_write"] = {"error": errstr(exc, 160)}
        finally:
            logging.disable(logging.CRITICAL)
            logging.getLogger("app.epub").removeHandler(fired)
            pout.unlink(missing_ok=True)

    # 4. The paid TOC pass, on its own read: it writes titles back in place.
    _SENT.clear()
    tbook = safe_read_epub(path)
    try:
        with patch("app.translator._post_blocks_to_llm", _fake_llm):
            asyncio.run(translate_book_toc(
                tbook, TARGET, "claude-sonnet-5", GLOSSARY, cache_path=None))
        r["translate"] = {"payload": sha(_SENT), "sent": sum(len(b) for b in _SENT),
                          "after": project(tbook.toc)}
    except Exception as exc:  # noqa: BLE001
        r["translate"] = {"error": errstr(exc, 120)}

    # 5. The offline replay of that pass from cache — the rebuild path, which
    #    never calls a model and must land on the same titles.
    cache = tmp / "toc_titles.json"
    titles = {}
    for sent in _SENT:
        titles.update({t: f"SV: {t}" for _i, t in sent})
    cache.write_text(json.dumps({"target_language": TARGET, "titles": titles},
                                ensure_ascii=False), encoding="utf-8")
    cbook = safe_read_epub(path)
    try:
        applied, total = _apply_cached_toc(
            cbook, type("P", (), {"toc_titles": cache})(), TARGET)
        r["cached_toc"] = {"applied": applied, "total": total,
                           "after": project(cbook.toc)}
    except Exception as exc:  # noqa: BLE001
        r["cached_toc"] = {"error": errstr(exc, 120)}

    # 6. Both injections on one read, in production order: colophon prepends a
    #    TOC entry, the afterword appends one.
    ibook = safe_read_epub(path)
    try:
        ok_c = inject_colophon(ibook, xhtml=COLOPHON_XHTML, target_language=TARGET)
        ok_a = inject_afterword(ibook, AFTERWORD_XHTML, target_language=TARGET)
        r["injections"] = {"colophon": ok_c, "afterword": ok_a,
                           "after": project(ibook.toc)}
    except Exception as exc:  # noqa: BLE001
        r["injections"] = {"error": errstr(exc, 120)}

    # 6b. `harvest_toc_titles` — the rebuild path's OTHER consumer of
    #     `_collect_toc_items`, and the only one whose output is arithmetic
    #     rather than a tree: it pairs the source and delivered trees BY
    #     POSITION and refuses outright when the two counts differ. Reached
    #     here with the book as its own delivery, so the shapes match by
    #     construction and the count is the whole assertion.
    hbook_out = tmp / "harvest-delivered.epub"
    try:
        hbook = safe_read_epub(path)
        epub_safe_write(hbook, hbook_out, target_language=TARGET)
        hcache = tmp / "harvest_toc_titles.json"
        hcache.unlink(missing_ok=True)
        learned = harvest_toc_titles(
            type("P", (), {"source": path, "toc_titles": hcache})(),
            hbook_out, TARGET)
        r["harvest"] = {
            "learned": learned,
            "titles": sha(json.loads(hcache.read_text(encoding="utf-8"))["titles"])
            if hcache.exists() else None,
        }
        hcache.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        r["harvest"] = {"error": errstr(exc, 120)}
    finally:
        hbook_out.unlink(missing_ok=True)

    # 7. The production write, and the re-read of what it produced. A book that
    #    cannot be written is fingerprinted by the exception it raises — those
    #    53 books have no bytes to compare and their failure must be a
    #    deliberate change, not a silent one.
    wbook = safe_read_epub(path)
    out = tmp / "out.epub"
    try:
        epub_safe_write(wbook, out, target_language=TARGET)
        r["written"] = {"zip": zip_fingerprint(out), **_named_bytes(out)}
        r["reread"] = _reread(out)
    except Exception as exc:  # noqa: BLE001
        r["written"] = {"error": errstr(exc, 160)}
    finally:
        out.unlink(missing_ok=True)
    return r


# ── the PDF builders ────────────────────────────────────────────────────────


def pdf_fingerprint(tmp: Path) -> dict:
    """`pdf_epub` assigns `book.toc` a *tuple* of Links in three places, and is
    the only producer that is not a parser. Built from the test fixture so it
    needs no corpus and no network."""
    sys.path.insert(0, str(REPO / "tests"))
    try:
        from fixtures.build_pdf import book_pages, build_pdf
    except Exception as exc:  # noqa: BLE001
        return {"error": f"fixture import failed: {type(exc).__name__}: {exc}"}
    from app.pdf_epub import convert

    out: dict[str, Any] = {}
    src = tmp / "fixture.pdf"
    src.write_bytes(build_pdf(book_pages(8)))
    # Both builders stamp `libyx-pdf-{uuid4()}` as the identifier
    # (`app/pdf_epub.py:1470`, `:1809`), and that string reaches the OPF and the
    # NCX's `dtb:uid`. Left alone it is the one thing in this fingerprint that
    # differs between two runs of an unchanged tree, so it is pinned here rather
    # than normalised out of the bytes — a fixed uid still proves the uid
    # REACHED the file.
    import uuid as _uuid
    # `book` reaches the single-document builder (one Link, tuple container),
    # `article` reaches `_write_sections` (a Link per section).
    fixed_uuid = patch("app.pdf_epub.uuid.uuid4",
                       lambda: _uuid.UUID("00000000-0000-4000-8000-000000000000"))
    for mode in ("book", "article"):
        dest = tmp / f"pdf-{mode}.epub"
        try:
            with fixed_uuid:
                convert(src, dest, mode=mode, repair_hyphens=False)
            out[mode] = {"zip": zip_fingerprint(dest), **_named_bytes(dest),
                         "reread": project(safe_read_epub(dest).toc)}
        except Exception as exc:  # noqa: BLE001
            out[mode] = {"error": errstr(exc, 160)}
        finally:
            dest.unlink(missing_ok=True)

    # The third producer is not reachable through `convert` on this fixture:
    # magazine segmentation finds articles by type size, and `build_pdf` sets
    # every line at one size. Driven from blocks instead, the way
    # `tests/test_pdf_magazine.py` does — the builder and its TOC line are the
    # same either way.
    dest = tmp / "pdf-magazine.epub"
    try:
        from app.pdf_extract import Block, ExtractedBook, Typography
        from app.pdf_magazine import segment
        from app.pdf_epub import build_magazine_epub
        body, headline = 9.0, 18.0
        # Public domain: Thoreau, *Walden* (1854). It replaced a real
        # magazine's prose (D-643); the fixture needs a body-sized block
        # long enough to segment, and nothing about the words.
        prose = ("I went to the woods because I wished to live deliberately, "
                 "to front only the essential facts of life, and see if I "
                 "could not learn what it had to teach. " * 4)
        blocks = []
        for n, title in enumerate(("First piece", "Second piece", "Third piece")):
            blocks.append(Block("heading", title, n * 2, headline))
            blocks.append(Block("paragraph", prose, n * 2, body))
        issue = segment(ExtractedBook(
            blocks=blocks, typography=Typography(
                0.0, 0.0, False, None, 0.0, None, body, ("measure",)),
            furniture=[], pages=6, stats={}))
        with fixed_uuid:
            build_magazine_epub(src, issue, dest)
        out["magazine"] = {"articles": len(issue.articles),
                           "zip": zip_fingerprint(dest), **_named_bytes(dest),
                           "reread": project(safe_read_epub(dest).toc)}
    except Exception as exc:  # noqa: BLE001
        out["magazine"] = {"error": errstr(exc, 160)}
    finally:
        dest.unlink(missing_ok=True)
    src.unlink(missing_ok=True)
    return out


# ── sample selection ────────────────────────────────────────────────────────


def sweep(books: list[Path]) -> tuple[dict, dict]:
    """The read side of every book in the corpus, and the classification the
    deep sample is stratified on — one pass, because they need the same reads.

    §5.4 item 8 of the investigation: the deep sample proves the write path on
    120 books, but the *read* is cheap enough to prove on all of them (~26 s for
    two reads and a title map each), and the read is where a normalisation
    lands first. Stored as hashes rather than whole projections — 1 003 full
    trees would be some 20 MB of JSON to say what four hashes say — plus `n`
    and `depth` unhashed, so a diff names the book and the direction before you
    go looking.

    Both `ignore_ncx` settings, because 40 books of the library disagree
    between their nav and their NCX (§4) and a normalisation must not quietly
    pick a side. And the RAW backend read as well as the repaired one, for two
    reasons: it is the only thing that fingerprints what `safe_read_epub`'s
    repairs actually did, and the stratification has to be computed on it. The
    12 books whose `<spine>` does not name their NCX read empty from the
    backend and non-empty after `_restore_toc_from_ncx` (D-584) — classify on
    the repaired read and those 12 silently stop being sampled, which is a
    coverage loss disguised as a tidier pass.
    """
    from app.epub_backend import read_book

    out: dict[str, Any] = {}
    classes: dict[str, list[Path]] = {"bare": [], "empty": [], "no_ncx": [],
                                      "unreadable": []}
    for i, p in enumerate(books, 1):
        try:
            raw = read_book(p, ignore_ncx=True).toc
            base = safe_read_epub(p)
            t_true = project(base.toc)
            t_false = project(safe_read_epub(p, options={"ignore_ncx": False}).toc)
            t_raw = project(raw)
            out[p.name] = {
                "read_raw": sha(t_raw),
                "read_true": sha(t_true), "read_false": sha(t_false),
                "toc_map": sha(dict(sorted(_build_toc_title_map(base).items()))),
                "n": t_true["n"], "depth": t_true["depth"],
                "container": t_true["container"],
                "repaired": sha(t_raw) != sha(t_true),
                "source_has_ncx": any(is_ncx(i) for i in base.get_items()),
            }
            if not out[p.name]["source_has_ncx"]:
                classes["no_ncx"].append(p)
            if is_toc_link(raw) or is_toc_section(raw):
                classes["bare"].append(p)
            elif isinstance(raw, (list, tuple)) and not raw:
                classes["empty"].append(p)
        except Exception as exc:  # noqa: BLE001
            out[p.name] = {"error": errstr(exc, 120)}
            classes["unreadable"].append(p)
        if i % 250 == 0:
            print(f"  sweep {i}/{len(books)}", file=sys.stderr)
    return out, classes


def head_sha(where: Path) -> str:
    """The short HEAD of `where`, or `nogit`."""
    out = subprocess.run(["git", "-C", str(where), "rev-parse", "--short=12", "HEAD"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "nogit"


def retained_dir() -> Path:
    """Where a run's artefact is kept so a later session can re-examine it.

    Session 366's artefacts went to `/tmp` and were gone by the next morning,
    which turned a question the data already answered — *is the missing 70th
    book one of the three that cannot be re-read?* — into a 405-second
    full-corpus re-run. A proof that cannot be re-opened is not an auditable
    proof; it is a claim with a receipt that has been thrown away.

    `LIBYX_FINGERPRINTS` overrides; the default is `.fingerprints/` in the repo,
    which is gitignored. **Nothing is deleted automatically.** A full-corpus
    deep run is ~32 MB, and a batch the size of session 367's is five or six of
    them — call it 200 MB per batch, which is worth a great deal more than the
    hour a re-run costs. Prune by hand when it stops being worth it; the commit
    boundary is in every file name, so what is safe to delete is legible.
    """
    override = os.environ.get("LIBYX_FINGERPRINTS", "").strip()
    out = Path(override).expanduser() if override else REPO / ".fingerprints"
    out.mkdir(parents=True, exist_ok=True)
    return out


#: How many artefacts to keep PER LABEL when `--prune` is asked for.
#:
#: Per label rather than in total, because what a later session needs is a
#: comparable pair: keeping the newest N overall would happily keep six
#: `before`s and no `after`. Three is one batch's worth plus one — a pair and
#: a determinism control, and the batch before it still on disk when a question
#: turns out to reach back one step.
KEEP_PER_LABEL = 3

#: …and a ceiling on the directory as a whole, because the per-label rule alone
#: is worth nothing under real usage.
#:
#: Measured the day it was written: session 368 left **11 artefacts under 11
#: distinct labels** — `before`, `after`, `control`, `s2-after`, `d629-before`,
#: `control-a` and so on — so a cap of three per label removed exactly zero
#: files and the directory sat at 335 MB. A rule that a person defeats by
#: naming runs descriptively, which is the naming the `--label` flag exists to
#: encourage, is not a retention policy.
#:
#: 12 files at ~32 MB each. Enough for a pair, a determinism control and the
#: batch before them, whatever they happen to be called.
KEEP_TOTAL = 12


def prune(where: Path, keep: int = KEEP_PER_LABEL,
          keep_total: int = KEEP_TOTAL) -> list[Path]:
    """Delete spent artefacts. Two clauses, and NEVER automatic.

    First the newest `keep` of each label survive — what a later session needs
    back is a comparable *pair*, and a newest-N-overall rule would happily keep
    six `before`s and no `after`.

    Then, whatever survives that, the directory is cut to `keep_total` files
    oldest-first. The second clause is the load-bearing one in practice: see
    `KEEP_TOTAL` for the measurement that put it there.

    Pruning is a separate act on purpose. The failure this whole directory
    exists to prevent is an artefact disappearing between the run that made it
    and the question that needed it, and a cleanup that fires on write is
    exactly how that happens again: a `--label after` run would delete the
    `after` from the pair still being compared. So it is `--prune`, run when a
    person decides the old ones are spent, and it prints what it removed.
    """
    by_label: dict[str, list[Path]] = {}
    for path in where.glob("*.json"):
        label = path.stem.split("_", 1)[1] if "_" in path.stem else path.stem
        by_label.setdefault(label, []).append(path)
    removed: list[Path] = []
    for label, paths in by_label.items():
        paths.sort(key=lambda q: q.stat().st_mtime, reverse=True)
        for path in paths[keep:]:
            path.unlink()
            removed.append(path)
    survivors = sorted(where.glob("*.json"),
                       key=lambda q: q.stat().st_mtime, reverse=True)
    for path in survivors[keep_total:]:
        path.unlink()
        removed.append(path)
    return removed


def read_include(path: Path) -> list[str]:
    """The book names a commit brief says its change is predicted to affect.

    A JSON list of names, or one name per line (`#` comments and blanks
    ignored). Names, not paths, so the file is portable between machines the
    way `LIBYX_CORPUS` is — D-610.
    """
    raw = path.read_text(encoding="utf-8")
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        return [ln.strip() for ln in raw.splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
    if isinstance(loaded, list):
        return [str(x) for x in loaded]
    if isinstance(loaded, dict):                     # a probe's own JSON output
        for key in ("books", "names", "affected"):
            if isinstance(loaded.get(key), list):
                return [str(x) for x in loaded[key]]
    raise SystemExit(f"{path}: expected a JSON list of book names, or one per line")


def retention_pressure(where: Path, keep_total: int = KEEP_TOTAL) -> str:
    """One line, at the END of a run, when the directory is over the cap.

    `--prune` is deliberately never automatic: losing an artefact between the
    run that made it and the question that needed it once cost a full-corpus
    re-run, and a prune that fires on its own is exactly that failure with a
    schedule. But a cap nothing invokes is not a policy either — measured, the
    directory went 14 → 12 when `--prune` was passed and back to 14 three runs
    later, because the only moment the cap binds is the moment someone types
    the flag.

    So the run says so, at the end, where the operator is already reading. That
    is the smallest thing that closes the gap without giving a script
    permission to delete a proof: the decision stays with the person, and the
    person is told. It is printed after the artefact is written, so a run that
    is over the cap still produces its output.
    """
    files = sorted(where.glob("*.json"))
    if len(files) <= keep_total:
        return ""
    mb = sum(f.stat().st_size for f in files) / 1e6
    return (f"  retention: {len(files)} artefacts / {mb:.0f} MB in "
            f"{where.name}/ — over the cap of {keep_total}. Nothing is deleted "
            f"automatically (see `prune`); run with `--prune` when the older "
            f"pairs have stopped being worth their disk.")


def choose(books: list[Path], n: int, classes: dict[str, list[Path]],
           include: list[str]) -> tuple[list[Path], dict]:
    """A deterministic, stratified sample, plus whatever the caller named.

    Every Nth book of the sorted corpus, plus every book in the two classes
    that make the TOC interesting — the ones whose `<navMap/>` is empty and the
    ones whose `<spine>` does not name their NCX (D-584 repairs those on read).

    **Plus `include`.** Stratifying on standing classes has now twice failed to
    contain the set actually under change: the 155 prune-emptied books were
    outside the sample when it was built, and D-623's two affected books were
    outside it again — 11 of 246 affected books were in it, none on the chapter
    the previewer picks. A sample chosen for yesterday's interesting class
    cannot be relied on to hold today's, so the set under change is named
    explicitly and added whole.

    A third class is added whole: the books that declare **no NCX item at all**
    (4 of 1 000 readable). ebooklib writes `toc.ncx` only for a book that
    carries one (`ebooklib/epub.py:1353`) and its nav writer reads href and
    title only (`:1145-1170`), so for those books `ensure_toc_uids`' output
    reaches no file. That is the honest form of the §8.1 argument: the uid is
    proved through NCX bytes where an NCX exists, and where none does there is
    nothing to prove — but only a sample that CONTAINS such a book can say so.

    Note that `bare` is now empty by construction and stays here as an
    assertion, not as a filter: D-618 normalises the bare `Link` away at both
    producers, so a non-zero count means that normalisation stopped happening.
    """
    step = max(1, len(books) // n)
    general = books[::step][:n]
    by_name = {p.name: p for p in books}
    named, missing = [], []
    for name in include:
        (named.append(by_name[name]) if name in by_name else missing.append(name))
    picked = sorted(set(general) | set(classes["bare"]) | set(classes["empty"])
                    | set(classes["no_ncx"]) | set(named), key=lambda q: q.name)
    return picked, {"general": len(general), "bare_link": len(classes["bare"]),
                    "read_empty": len(classes["empty"]),
                    "no_ncx_item": len(classes["no_ncx"]),
                    "included": len(named), "included_missing": sorted(missing),
                    "total": len(picked)}


def main() -> None:
    # Every global side effect this probe needs lives here rather than at
    # import. It used to quiet logging, silence warnings and REPLACE
    # `app.epub.datetime` with `_FixedDT` at module scope — and the moment a
    # test imported the module for `errstr`, three unrelated tests failed: two
    # that assert on log records and one that asserts a real
    # `dcterms:modified` round-trips. A probe should not change the process
    # just by being imported.
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    appepub.datetime = _FixedDT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    help="where to write the artefact; defaults to a retained "
                         "path named for the tree's HEAD (see `retained_dir`), "
                         "because an artefact in /tmp is a proof with a "
                         "thrown-away receipt")
    ap.add_argument("--prune", action="store_true",
                    help=f"before running, delete spent artefacts: the newest "
                         f"{KEEP_PER_LABEL} of each label survive, and the "
                         f"directory is then cut to {KEEP_TOTAL} files "
                         f"oldest-first. Never automatic — see `prune`")
    ap.add_argument("--prune-only", action="store_true",
                    help="prune and exit. Without it, running the retention "
                         "policy means running a fingerprint too, which leaves "
                         "a fresh artefact behind — the directory ends one "
                         "file further from the cap than it started")
    ap.add_argument("--label", default="fp",
                    help="what this run IS — `before`, `after`, `control` — "
                         "so a pair is legible from the file names alone")
    ap.add_argument("--books", type=int, default=60,
                    help="general sample size; the two special classes are "
                         "always included whole (default 60)")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--include", type=Path,
                    help="file naming the books a change is predicted to "
                         "affect (JSON list, or one book filename per line); "
                         "they join the deep sample whole")
    ap.add_argument("--no-sweep", action="store_true",
                    help="skip the read-only projection over the whole corpus "
                         "(~26 s); the deep sample is unaffected")
    args = ap.parse_args()

    if args.prune or args.prune_only:
        for path in prune(retained_dir()):
            print(f"  pruned {path.name}", file=sys.stderr)
    if args.prune_only:
        # Measured the hard way: `--prune` on its own still runs a fingerprint,
        # so the session that ran the retention policy added a 70-book artefact
        # nobody wanted and finished at 13 files against a cap of 12.
        print(retention_pressure(retained_dir()) or
              f"  retention: {len(list(retained_dir().glob('*.json')))} "
              f"artefacts, at or under the cap of {KEEP_TOTAL}", file=sys.stderr)
        return
    if args.out is None:
        args.out = retained_dir() / f"{head_sha(REPO)}_{args.label}.json"
    books = corpus.epubs()
    include = read_include(args.include) if args.include else []
    if args.no_sweep:
        # Same strata as `sweep`, minus the projection. Every key `choose`
        # reads must exist here too — the classes are the sample, and a
        # missing one is a silently narrower sample, not an error.
        all_reads, classes = {}, {"bare": [], "empty": [], "no_ncx": [],
                                  "unreadable": []}
        from app.epub_backend import read_book
        for p in books:
            try:
                toc = read_book(p, ignore_ncx=True).toc
                if not any(is_ncx(i) for i in safe_read_epub(p).get_items()):
                    classes["no_ncx"].append(p)
            except Exception:  # noqa: BLE001
                classes["unreadable"].append(p)
                continue
            if is_toc_link(toc) or is_toc_section(toc):
                classes["bare"].append(p)
            elif isinstance(toc, (list, tuple)) and not toc:
                classes["empty"].append(p)
    else:
        all_reads, classes = sweep(books)
    picked, counts = choose(books, args.books, classes, include)

    result: dict[str, Any] = {"_meta": {
        "corpus": len(books), "sample": counts,
        "unreadable": sorted(p.name for p in classes["unreadable"]),
        "files": [p.name for p in picked],
        "git": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
    }}
    # The prompt-cache prefix: not TOC, but the thing a TOC edit must never
    # move. Carried over from the session-362 harness unchanged.
    result["_prompts"] = {
        "translate": sha(str(_build_system(TARGET, GLOSSARY, "", False, "", ""))),
        "translate_msg": sha(_build_system_message(
            _build_system(TARGET, GLOSSARY, "prev", False, "", ""), "claude-sonnet-5")),
        "polish": sha(str(build_polish_system_prompt(
            TARGET, "light", GLOSSARY, "", "src ctx", None))),
        "toc": sha(_build_toc_system_prompt(TARGET, GLOSSARY)),
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if not args.no_pdf:
            result["_pdf"] = pdf_fingerprint(tmp)
        for i, p in enumerate(picked, 1):
            try:
                result[p.name] = book_fingerprint(p, tmp)
            except Exception as exc:  # noqa: BLE001
                result[p.name] = {"error": errstr(exc, 200)}
            if i % 25 == 0:
                print(f"  {i}/{len(picked)}", file=sys.stderr)

    result["_all"] = all_reads
    # The artefact must not carry this machine (D-610). Checked before it is
    # written, so a leak cannot reach a file someone then pastes into a report.
    found = leaks(result)
    result["_meta"]["leaks"] = len(found)
    args.out.write_text(json.dumps(result, indent=0, ensure_ascii=False,
                                   sort_keys=True, default=str), encoding="utf-8")
    errs = sum(1 for k, v in result.items()
               if not k.startswith("_") and isinstance(v, dict) and "error" in v)
    # An output with no toc.ncx is an output whose synthesised uids this
    # fingerprint cannot see at all (`_named_bytes`). The claim that hashing
    # the NCX covers the §8.1 counter is only true while this is zero.
    no_ncx = sorted(
        k for k, v in result.items()
        if not k.startswith("_") and isinstance(v, dict)
        and isinstance(v.get("written"), dict) and "error" not in v["written"]
        and not v["written"].get("has_ncx"))
    result["_meta"]["outputs_without_ncx"] = no_ncx
    print(f"books {len(picked)} (of {len(books)} in corpus) · "
          f"whole-book errors {errs} · swept {len(all_reads)} · "
          f"outputs without toc.ncx {len(no_ncx)} · out {args.out}")
    if found:
        print(f"!! {len(found)} string(s) in the artefact carry this machine — "
              f"D-610. The artefact was written anyway so the leak can be read, "
              f"but it must not be shared until they are gone:", file=sys.stderr)
        for line in found[:20]:
            print("   " + line, file=sys.stderr)
    if no_ncx:
        # Not a fault: these are the books that declare no NCX item, so the
        # writer emits none and the synthesised uids reach no file. Printed
        # because "the NCX bytes cover the uid" is only true where there ARE
        # NCX bytes, and the run should say where there are not.
        print("  no toc.ncx in the output (the book declares no NCX item, so "
              "uids reach no file): " + ", ".join(no_ncx[:5]), file=sys.stderr)
    over = retention_pressure(retained_dir())
    if over:
        print(over, file=sys.stderr)
    if found:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
