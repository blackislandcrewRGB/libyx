"""Disk layout for uploaded EPUBs and per-book artifacts.

Every uploaded book gets its own directory under work/, keyed by a UUID4
"epub_id". The Tauri desktop UI and Python sidecar both read/write through
this single layout so the output can be found by epub_id regardless of
which translation pass produced it.

work/
  {epub_id}/
    source.epub          original upload, kept for re-runs and final rebuild
    meta.json            {"filename": "...", "uploaded_at": "...", "epub_id": "..."}
    glossary.json        per-book glossary (created by Pass 1, editable in UI)
    chapters/
      {safe_id}.xhtml    translated chapter
      {safe_id}.summary  short summary used as continuity hint
    output.epub          final translated EPUB (written by Pass 2)
    batch_metadata.json  batch-mode bookkeeping (provider id, custom-id map,
                         poll schedule). SQLite job_state is the live source
                         of truth; this file persists across sidecar restarts.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from lxml import etree

from app.paths import work_dir as _work_dir
from app.epub_backend import read_book, new_book, documents, cover_images, images

logger = logging.getLogger(__name__)

_XHTML_NS = "http://www.w3.org/1999/xhtml"

WORK_DIR = _work_dir()
WORK_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class BookPaths:
    epub_id: str
    root: Path

    @property
    def source(self) -> Path:
        return self.root / "source.epub"

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"

    @property
    def glossary(self) -> Path:
        return self.root / "glossary.json"

    @property
    def chapters(self) -> Path:
        return self.root / "chapters"

    @property
    def chapters_source(self) -> Path:
        """Source-language copies of the chapters being translated, for the live
        side-by-side view (docs/LIVE_TRANSLATION_VIEW_INVESTIGATION.md §2.4).

        A SUBDIRECTORY of `chapters/`, not a sibling suffix, and that is the
        whole design. `chapters.glob("*.xhtml")` is how at least three places
        ask "has this book been translated at all?" — cli/sidecar.py's compare,
        app/chapter_status.py, app/jobs.py's rebuild loop — and every one of
        them is non-recursive, so a nested directory is invisible to all three.
        A `{sid}.source.xhtml` sibling would have been counted as a chapter by
        each of them, doubling the count and inventing chapters with no
        spine entry.

        Written by the translate loop so the frontend can read one chapter pair
        without re-deriving `safe_id` or the spine order in Rust — the same
        reason the preview writes `preview/source_chapter.xhtml` rather than
        teaching Rust to unpack an EPUB (src-tauri/src/lib.rs:2400).
        """
        return self.root / "chapters" / "source"

    @property
    def output(self) -> Path:
        return self.root / "output.epub"

    @property
    def polish_chapters(self) -> Path:
        """Per-chapter polished XHTML — sibling of `chapters/` so the polish
        flow can co-exist with a translation in the same epub_id.
        """
        return self.root / "polish_chapters"

    @property
    def batch_metadata(self) -> Path:
        return self.root / "batch_metadata.json"

    @property
    def production_summary(self) -> Path:
        """Persistent summary of the latest translate run.

        Written by translate_book_job and finalize_batch_job after rebuild
        succeeds. Read by polish jobs so polish-flavoured colophon pages
        can reference the underlying translate run's stats (model, mode,
        runtime, glossary strategy, chapter counts).

        Survives Redis flushes (Redis state has 7-day TTL; this file is
        durable). Best-effort consumption — polish proceeds without it
        if absent or malformed.
        """
        return self.root / "production_summary.json"

    @property
    def run_failure(self) -> Path:
        """Receipt for the LATEST run that ended in a fatal error.

        Deliberately NOT production_summary.json, and the reason is load-
        bearing rather than tidiness: the Rust side treats that file's mere
        EXISTENCE as proof that a translate pass completed
        (`src-tauri/src/db.rs` — "production_summary.json present ⇔ a translate
        pass completed", and Stats counts `books_translated` from it). A failed
        run writing one would enter the cost totals and the translated-book
        count as a success. Its own file has no such meaning attached.

        Overwritten by the next failure and NOT cleared by a later success: the
        `status` recorded in the book's own row is what says whether the book is
        currently broken, so a stale receipt beside a finished book is a record
        of what once went wrong, not a claim about now. Readers must therefore
        check the book's status before showing it.

        Best-effort in every direction — a missing or malformed file only means
        the failure screen shows what it always showed.
        """
        return self.root / "run_failure.json"

    @property
    def toc_titles(self) -> Path:
        """Cache of translated table-of-contents titles for this book.

        `{"target_language": …, "titles": {source_title: translated_title}}`.

        The TOC pass is a paid LLM call with no persistence of its own, and
        it runs at every rebuild: once per translate run (including a resume
        that translated zero new chapters), again at the polish rebuild
        because source-aware polish rebuilds from the SOURCE-language EPUB,
        and again on every polish re-run. A chained translate→polish paid for
        the same titles twice, and each subsequent run paid again (F12).

        Keyed by the source title, which is stable across runs because every
        run re-reads the same source EPUB. `target_language` guards the whole
        file: translating the same book into a second language must not be
        served the first language's titles. Best-effort — a missing or
        malformed file just means the pass pays once more.
        """
        return self.root / "toc_titles.json"

    def edits(self, pass_kind: str) -> Path:
        """Directory holding the human edits made to one pass's chapters.

        `edits/translate/{sid}.json` or `edits/polish/{sid}.json`, one file per
        chapter, each mapping a block index to the HTML a person typed.

        An OVERLAY, deliberately — the machine's own `chapters/{sid}.xhtml` is
        never overwritten by an edit, and three properties fall out of that:

          * **Revert is free.** The pristine translation is still on disk, so
            undoing an edit is deleting a key, not recovering a lost file.
          * **A later polish cannot destroy the edits.** Polish reads
            `chapters/`, which stays exactly as the model left it. (It can make
            them STALE — see the `was` fingerprint in app/rebuild.py — and a
            stale edit is reported, never silently applied to a paragraph that
            has since been rewritten.)
          * **Provenance is countable.** The overlay is the record of how many
            blocks a human touched, which is what lets the colophon say so
            instead of claiming a purely machine-made book.

        Keyed by pass because 46% of the books in the reference library have
        both a translation and a polish, and it is the polished text that ships:
        an edit made to one is not an edit to the other.
        """
        return self.root / "edits" / pass_kind

    @property
    def polish_summary(self) -> Path:
        """Persistent summary of the latest polish run.

        Mirrors production_summary.json but for polish — separate job,
        separate file, so polish writes don't touch translate's record.
        Includes critic_stats (counters + 24-bucket issue breakdown)
        when critic-pass ran. Best-effort write at polish job-end;
        absence means polish hasn't run successfully yet.
        """
        return self.root / "polish_summary.json"

    @property
    def series_merge(self) -> Path:
        """What the series merge carried over, added, and resolved.

        Written when a run seeds its glossary from an earlier volume
        (docs/SERIES_GLOSSARY_INVESTIGATION.md §4 B). The glossary editor reads
        it to show the counts and — the part that matters — the entries the two
        volumes rendered differently, which the merge silently resolved in the
        seed's favour. Without this file "the earlier book wins" is an
        invisible rule.

        Absent for every ordinary run. Best-effort: its absence degrades the
        editor's display, never the translation.
        """
        return self.root / "series_merge.json"

    @property
    def glossary_scope(self) -> Path:
        """Which chapters the glossary was built from, when it was not the
        whole book.

        Written only when the reader asked for a glossary scoped to the
        chapters they chose. Absent means whole-book, which is every glossary
        built before this existed and every one built without the choice. A
        later run that translates a chapter outside this list reads that
        chapter and folds its names in (the top-up), so a narrow first
        glossary never leaves a later chapter without its own names.

        A separate file rather than a glossary field on purpose: a dozen code
        paths rebuild the glossary through the pydantic model, and a field lost
        in any of them would silently turn a scoped glossary into a
        "whole-book" one, the direction that drops names. A stale file errs
        the other way, into a top-up that finds nothing new.
        """
        return self.root / "glossary_scope.json"

    @property
    def fidelity(self) -> Path:
        """What the source's markup did on its way into the delivered book.

        One record per pass kind (`translate` / `polish`), each comparing
        `source.epub` against the EPUB that pass wrote. Written at finalize
        because that is the only moment both halves are certainly in hand: the
        delivered file is saved wherever the user chose and is gone from this
        directory for most books, so the same comparison cannot be redone later
        (measured: 33 of 73 translated books still have one on disk).

        Its own file rather than a field in the run summary — the summaries are
        written at different points on the five finalize paths, and a receipt
        that landed before or after its summary's write depending on the path
        would be present on some runs and lost on others.

        Best-effort. Absent for every book finalized before this existed, and
        for any run where the comparison failed; both mean "not measured", which
        is a different thing from "nothing was lost".
        """
        return self.root / "fidelity.json"

    @property
    def critic_snapshot(self) -> Path:
        """Critic-pass aggregator snapshot written by polish_book_batch_job.

        Bridges the submit→finalize job boundary: critic runs in the submit
        job's aggregator; finalize reads this file to include real critic
        counters in polish_summary.json. Written atomically; absent when
        polish ran in sync (fast) mode — finalize falls back gracefully.
        """
        return self.root / "critic_snapshot.json"

    @property
    def polish_submit_usage(self) -> Path:
        """Submit-side aggregator usage_by_model snapshot.

        Companion to `critic_snapshot`: the latter carries decision counters,
        this one carries the per-model token tally so finalize can include
        critic-LLM-spend in polish_summary.json. Written via merge-with-
        existing on each Phase A end so an arq retry that re-loads
        `*.critic.json` from disk (and therefore makes zero new LLM calls)
        does not overwrite a real snapshot from the previous attempt.
        Absent when polish ran in sync (fast) mode.
        """
        return self.root / "polish_submit_usage.json"

    @property
    def submit_usage(self) -> Path:
        """Translate-side submit→finalize usage bridge (D-171).

        The Auto-glossary phase (Pass 1a + voice/style Pass 1b) runs in the
        submit process, under a different aggregator than the one
        finalize_batch_job installs — so for a batch translate its spend is
        invisible at finalize and dropped from the job total. This file carries
        that per-model token tally across the boundary so finalize can fold the
        glossary/voice spend into the cost, exactly as `polish_submit_usage`
        does for the critic pass. Absent for realtime jobs and runs with
        Auto-glossary off.
        """
        return self.root / "submit_usage.json"

    @property
    def translate_prompt(self) -> Path:
        """Exact translate system prompt the model was steered by, recorded
        at batch submit for the in-app "Show the prompt" panel.

        Read-only debug/transparency artifact — written best-effort after a
        successful batch submission, never read back by the pipeline. Absent
        until a batch has been submitted for this book.
        """
        return self.root / "translate_prompt.json"

    @property
    def polish_prompt(self) -> Path:
        """Exact polish system prompt the model was steered by, recorded for
        the in-app "Show the prompt" panel during a polish run.

        Companion to `translate_prompt` — same read-only, best-effort,
        never-read-back contract. Written at loop start (realtime) or after
        a successful batch submit (batch). Holds the stable steering prefix;
        the per-chapter source text and reviewer feedback are appended at run
        time and intentionally not recorded.
        """
        return self.root / "polish_prompt.json"

    # ── Preview paths (preview-chapter feature, D-056) ──────────────────

    @property
    def preview_root(self) -> Path:
        """Root dir for all preview-chapter artifacts.

        Isolated under {epub_id}/preview/ so discard is a single
        rmtree and never touches real-job artifacts.
        """
        return self.root / "preview"

    @property
    def preview_chapters(self) -> Path:
        """Translated chapter XHTML files for the preview run."""
        return self.preview_root / "chapters"

    @property
    def preview_polish_chapters(self) -> Path:
        """Polished chapter XHTML files (only when polish is enabled)."""
        return self.preview_root / "polish_chapters"

    @property
    def preview_glossary(self) -> Path:
        """Glossary for the preview run.

        Either a copy of {epub_id}/glossary.json (hybrid policy) or a
        freshly generated one. Deleted by discard; never overwrites the
        parent glossary.
        """
        return self.preview_root / "glossary.json"

    @property
    def preview_epub(self) -> Path:
        """Mini-EPUB output — single translated chapter + colophon."""
        return self.preview_root / "preview.epub"

    @property
    def preview_summary(self) -> Path:
        """Cost / metadata summary for the preview run."""
        return self.preview_root / "production_summary.json"

    # ── Polish-preview paths (before/after one-chapter polish sample) ────

    @property
    def polish_preview_root(self) -> Path:
        """Root dir for polish-preview artifacts.

        Isolated under {epub_id}/polish_preview/ so it never collides with a
        real polish run's polish_chapters/ output, and discard is one rmtree.
        A polish-preview runs on an already-translated book: it polishes one
        chapter and keeps both the pre-polish (translated) and post-polish
        text side by side for the two-column before/after view.
        """
        return self.root / "polish_preview"

    @property
    def polish_preview_translated(self) -> Path:
        """Pre-polish translated chapter (the "before" column)."""
        return self.polish_preview_root / "translated_chapter.xhtml"

    @property
    def polish_preview_summary(self) -> Path:
        """Cost / metadata summary for the polish-preview run."""
        return self.polish_preview_root / "production_summary.json"


#: The five entities XML defines. Everything else a chapter names — `&nbsp;`,
#: `&mdash;`, `&eacute;` — is an HTML entity with no DTD behind it here, and a
#: strict XML parser refuses the document.
_XML_ENTITIES = frozenset(("amp", "lt", "gt", "quot", "apos"))
#: `{0,31}` and not `{1,31}`: a one-letter name is still a name, and
#: `&D;` in a measured chapter is exactly that case.
_NAMED_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9]{0,31});")


def _numericise_html_entities(xhtml: str) -> str:
    """Replace HTML named entities with their numeric equivalents.

    The narrowest repair that fixes the two failure classes actually observed:
    `Entity 'nbsp' not defined` (an HTML entity with no DTD behind it) and
    `Entity 'D' not defined` (a bare `&` in text that reads as an entity and
    is not one — `TF&D;`). A numeric character reference means exactly
    the same character to every parser and needs no DTD, so the substitution
    changes what the document *is* not at all — only how it spells one
    character. XML's own five are left alone.

    Deliberately **not** a general reserialise. Rewriting a chapter through a
    parser to make it well-formed is the ebooklib mistake in a new place: it
    would touch documents that were already fine, and it is how markup gets
    silently normalised out from under the person who wrote it.
    """
    from html.entities import html5

    def one(match: "re.Match[str]") -> str:
        name = match.group(1)
        if name in _XML_ENTITIES:
            return match.group(0)
        char = html5.get(name + ";")
        if char is None or len(char) != 1:
            # Not an entity anybody defines, so the `&` is text that was never
            # escaped — `TF&D;` in one measured chapter. Escaping it is the
            # same repair in the other direction and means exactly what the
            # bytes already said.
            return "&amp;" + name + ";"
        return f"&#{ord(char)};"

    return _NAMED_ENTITY.sub(one, xhtml)


def save_chapter_xhtml(
    path: "Path", xhtml: str, *, book: str = "", chapter: str = "",
) -> bool:
    """Write a translated chapter, and never write malformed markup in silence.

    **The pipeline downstream assumes a saved chapter parses as XML**, and it
    is not defensive about being wrong: `app.asterisk_normalize._parse_xhtml`
    returns `None` and its caller skips the chapter, which is how one book
    shipped its markdown emphasis as literal asterisks with nothing in the log
    (D-658). The loud-skip work made that failure audible where it is consumed;
    this makes it audible where it is *created*, which is one floor up and a
    great deal closer to the cause.

    Three steps, in order:

      1. if it parses, write it unchanged — **a chapter that is already
         well-formed is never rewritten**;
      2. if it does not, try `_numericise_html_entities`, and write the repair
         if that parses;
      3. otherwise write the chapter **anyway** and log loudly with the book,
         the chapter and the parser's complaint. Losing a paid translation to
         a validator would be worse than the markup it is complaining about.

    Returns whether what was written parses, so a caller can count.

    **What this does not catch, measured:** a model that emits `<` before a
    word produces `<är/>` — a legal XML element name, so the document is
    well-formed and this function passes it through. That corruption is a
    separate question about sanitising model output, and it is not this
    function's (D-662).
    """
    from lxml import etree

    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    try:
        etree.fromstring(xhtml.encode("utf-8"), parser)
        write_text_atomic(path, xhtml)
        return True
    except etree.XMLSyntaxError as first:
        problem = str(first)

    repaired = _numericise_html_entities(xhtml)
    if repaired != xhtml:
        try:
            etree.fromstring(repaired.encode("utf-8"), parser)
            write_text_atomic(path, repaired)
            logger.info(
                "%s/%s was not well-formed XML (%s) — repaired by spelling "
                "%d HTML entities numerically, which changes no character",
                book or path.parent.name, chapter or path.name, problem,
                sum(1 for _ in _NAMED_ENTITY.finditer(xhtml)),
            )
            return True
        except etree.XMLSyntaxError:
            pass

    write_text_atomic(path, xhtml)
    logger.warning(
        "%s/%s is NOT well-formed XML and the narrow repair did not fix it "
        "(%s) — saved unchanged, and every later step that parses strictly "
        "will skip this chapter",
        book or path.parent.name, chapter or path.name, problem,
    )
    return False


def write_text_atomic(
    path: Path,
    content: str,
    *,
    encoding: str = "utf-8",
) -> None:
    """Atomically write `content` to `path`.

    Writes to a sibling tmp file in the same directory, then `os.replace`s
    it into place. POSIX guarantees `os.replace` is atomic — observers
    (including a retried arq job that just sees the path on disk) see
    either the old contents or the new contents, never a half-written
    file. Mirrors the pattern already in `save_meta`.

    The tmp path lives next to the destination (same suffix + `.tmp`) so
    the rename stays intra-filesystem; cross-device renames are forbidden
    by `os.replace`. The parent directory is created if missing — same
    contract as `Path.write_text` after a `mkdir(parents=True)` call site.

    The .tmp sibling is unlinked on any failure so stale debris does not
    accumulate across retries (R-04).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(content, encoding=encoding)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_bytes_atomic(path: Path, content: bytes) -> None:
    """Bytes variant of `write_text_atomic`. See its docstring for rationale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_bytes(content)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def sweep_stale_tmp_files(root: Path) -> int:
    """Remove all *.tmp files under `root` left by interrupted atomic writes.

    Called once at sidecar startup (R-04).  Returns the count of files removed.
    Files that cannot be unlinked (e.g. permissions) are skipped with a warning
    so a single bad file does not abort the sweep.
    """
    removed = 0
    for tmp in root.rglob("*.tmp"):
        try:
            tmp.unlink()
            logger.info("startup sweep: removed stale tmp file %s", tmp)
            removed += 1
        except OSError as exc:
            logger.warning("startup sweep: could not remove %s: %s", tmp, exc)
    return removed


def _chapter_is_complete(path: Path) -> bool:
    """True if `path` points to a structurally-finalized chapter XHTML.

    Used by finalize_batch_job (and any future caller that wants to skip
    redundant work on retry) to decide whether re-running reinsert + rescue
    for a chapter would change anything. The check is structural, not
    semantic:

      * file exists                                          (else False)
      * lxml parses it without an XMLSyntaxError             (else False)
      * a <body> element is present                          (else False)
      * the body holds ≥1 translatable block                 (else False)

    A chapter that contains EPYX-UNTRANSLATED-N markers still returns True
    here. Those markers indicate a previous run already exhausted the
    rescue cascade for those blocks; re-running rescue on retry would just
    spend the same LLM calls and likely produce the same output. The
    marker is the chapter's "we tried" stamp — see Fix C investigation
    §6 question 2 for the policy rationale.

    "Translatable block" is `translator._find_paragraphs` itself, imported
    lazily (storage sits below translator in the import graph — translator
    reaches storage through critic, so a module-level import would cycle).
    It used to be a local `.//x:p` xpath that the docstring merely *claimed*
    mirrored `_find_paragraphs`; when the selector grew past <p> to cover
    div/heading/li/td bodies, the copy went stale and every div-body chapter
    (The Killer Next Door and its kind — 101 blocks, zero <p>) read
    INCOMPLETE however finished it was. That defeated finalize_batch_job's
    retry-skip and re-billed the rescue cascade on every retry. `<title>` is
    dropped by the head filter: the selector matches it deliberately for
    translation, but a head title is not body content (E2).
    """
    if not path.exists():
        return False
    try:
        root = etree.fromstring(path.read_bytes(), etree.XMLParser(resolve_entities=False, no_network=True))
    except etree.XMLSyntaxError as exc:
        logger.debug(
            "_chapter_is_complete(%s): XML parse failed: %s", path.name, exc,
        )
        return False
    ns = {"x": _XHTML_NS}
    body = root.find(".//x:body", namespaces=ns)
    if body is None:
        body = root.find(".//body")
    if body is None:
        logger.debug(
            "_chapter_is_complete(%s): no <body> element", path.name,
        )
        return False
    from app.translator import _find_paragraphs  # lazy: see docstring

    blocks = [
        b for b in _find_paragraphs(root)
        if not b.xpath("ancestor::*[local-name()='head']")
    ]
    if not blocks:
        logger.debug(
            "_chapter_is_complete(%s): <body> holds no translatable block",
            path.name,
        )
        return False
    return True


def _chapter_has_untranslated(path: Path) -> bool:
    """True if `path` carries an EPYX-UNTRANSLATED marker — a block a previous
    pass left as source language (translation exhausted that run).

    Used by the salvage/recover path to RE-ATTEMPT such chapters instead of
    treating the stamp as permanently "complete" (the freeze-trap): a user can
    keep clicking Recover until the gaps are gone, each pass re-rescuing the
    stamped blocks. Auto-resume keeps treating stamped chapters as complete (no
    silent re-spend on restart) — the distinction is the caller's salvage flag.

    Substring scan (not a parse): the marker is a distinctive comment
    `<!-- EPYX-UNTRANSLATED-N -->` + a `data-epyx-untranslated` attribute, and
    this runs once per chapter on the recover path. Fail-closed on read error.
    """
    try:
        return b"EPYX-UNTRANSLATED" in path.read_bytes()
    except OSError:
        return False


_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def count_untranslated_blocks(chapters_dir: Path) -> int:
    """Count EPYX-UNTRANSLATED blocks holding REAL text (>=1 letter) across a
    book's chapter files.

    Excludes punctuation-only scene-breaks (e.g. ``*``) that carry the marker
    but need no translation — counting those would make a finished book show
    "gaps" forever. Drives the Library's "finalized-but-incomplete stays
    recoverable" surface (the freeze-trap fix). Fail-open per chapter.
    """
    total = 0
    for ch in chapters_dir.glob("*.xhtml"):
        try:
            root = etree.fromstring(
                ch.read_bytes(),
                etree.XMLParser(resolve_entities=False, no_network=True),
            )
        except (etree.XMLSyntaxError, OSError):
            continue
        for el in root.iter():
            if (
                isinstance(el.tag, str)
                and el.get("data-epyx-untranslated") == "true"
                and _LETTER_RE.search("".join(el.itertext()))
            ):
                total += 1
    return total


def safe_id(name: str) -> str:
    """Reduce arbitrary EPUB ids/paths to a collision-free filesystem-safe stem.

    Two IDs that differ only in punctuation (e.g. "chapter.1" vs "chapter_1")
    previously sanitized to the same string, causing silent file overwrites and
    duplicate chapter content in the output EPUB. A 6-hex-char MD5 suffix of
    the *original* (pre-sanitization) name eliminates this collision class while
    keeping the path human-readable.

    The suffix is computed from the original name so that "chapter.1" and
    "chapter_1" produce different suffixes even though their sanitized prefix is
    identical ("chapter_1").
    """
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", name) or "chapter"
    suffix = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
    return f"{sanitized}_{suffix}"


def safe_filename(s: str) -> str:
    """Make a string safe for use as a filename across platforms.

    Strips characters illegal on Windows/macOS/Linux, collapses whitespace
    runs, trims leading/trailing dots and spaces, and caps length at 150
    characters so the full path stays under common path-length limits.

    "Illegal" includes lone UTF-16 surrogates, which are not merely ugly but
    unencodable: Windows accepts them in a filename, `os.fsdecode` hands them
    back as a `str` without complaint, and the strict UTF-8 codec then refuses
    the result. A book whose filename carried one killed batch submit at the
    point the derived output path was bound as a SQLite parameter. Dropped
    rather than substituted — this is a filename, and a replacement glyph would
    be noise in it (the DB-bind path substitutes instead; see
    `app.job_runner._utf8_safe`, which protects strings that never pass here).
    """
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", s)
    s = re.sub(r"[\ud800-\udfff]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(".")
    return s[:150] if s else "output"


def has_lone_surrogate(s: str) -> bool:
    """True if `s` carries a lone UTF-16 surrogate, i.e. cannot name a file.

    The companion predicate to `safe_filename`'s strip: that one cleans a name
    we are about to build, this one judges a path we were *handed* — typically
    read back from meta.json, where a pre-fix Windows build could persist one
    (see `cli.sidecar._read_line`). Such a path fails every open() on every
    platform, so a caller that retries it will retry forever.
    """
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def build_output_filename(meta: dict, target_language: str) -> str:
    """Compose '{Author} - {Title} ({Language}).epub' from meta.json fields."""
    title = meta.get("title") or "Untitled"
    author = meta.get("author")
    lang = target_language.strip().title() if target_language else ""
    parts: list[str] = []
    if author:
        parts.append(safe_filename(author))
    parts.append(safe_filename(title))
    base = " - ".join(parts)
    if lang:
        base = f"{base} ({lang})"
    return f"{base}.epub"


def save_meta(paths: BookPaths, meta: dict) -> None:
    """Atomically write meta.json. Used after enrichment / output-name updates."""
    paths.root.mkdir(parents=True, exist_ok=True)
    tmp = paths.meta.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, paths.meta)


def _title_from_filename(filename: str) -> str:
    """Derive a human-readable title from a bare filename (no extraction fallback)."""
    stem = filename.rsplit(".", 1)[0]
    return re.sub(r"[_-]+", " ", stem).strip() or filename


def _extract_language_from_book(book: Any) -> str | None:
    """Best-effort source language detection.

    Tries DC:language first (the canonical place per EPUB spec). Falls back
    to the first non-empty <html lang="..."> attribute on any ITEM_DOCUMENT —
    some publishers omit DC:language but still tag the XHTML root.
    Returns the BCP-47 code unchanged (e.g. "en", "sv", "nb-NO") so the
    presentation layer (colophon's bcp47_to_swedish_name) can map it to a
    human-readable label.
    """
    # 1. DC:language (canonical)
    try:
        lang_meta = book.get_metadata("DC", "language")
        if lang_meta:
            code = (lang_meta[0][0] or "").strip()
            if code:
                return code
    except Exception:
        pass

    # 2. <html lang="..."> on the first ITEM_DOCUMENT that has it
    try:
        from lxml import etree
        for item in documents(book):
            try:
                root = etree.fromstring(item.get_content(), etree.XMLParser(resolve_entities=False, no_network=True))
            except Exception:
                continue
            # lang and xml:lang both surface here; prefer lang.
            for attr in ("lang", "{http://www.w3.org/XML/1998/namespace}lang"):
                val = (root.get(attr) or "").strip()
                if val:
                    return val
    except Exception:
        pass
    return None


def extract_epub_metadata(epub_path: Path, *, book: Any = None) -> dict[str, Any]:
    """Read DC title, DC creator, and language from an EPUB file via ebooklib.

    Returns {"title": str|None, "author": str|None, "language": str|None}.
    `language` is a BCP-47 code (e.g. "en", "sv", "nb-NO") — the colophon
    layer maps it to a human-readable label. Never raises.

    `book`, when given, is an already-parsed EpubBook to read instead of
    re-opening the file. Callers that already hold one should pass it: ebooklib
    keeps every manifest item's bytes in memory, so a redundant open costs a
    full copy of the book — half a gigabyte on a 500 MB illustrated book, for
    two metadata strings (D-273). Must have been opened with the same
    `ignore_ncx` option (i.e. via `app.epub.safe_read_epub`).
    """
    try:

        if book is None:
            book = read_book(epub_path, ignore_ncx=True)
        title_meta = book.get_metadata("DC", "title")
        creator_meta = book.get_metadata("DC", "creator")
        return {
            "title": title_meta[0][0] if title_meta else None,
            "author": creator_meta[0][0] if creator_meta else None,
            "language": _extract_language_from_book(book),
        }
    except Exception:
        return {"title": None, "author": None, "language": None}


def _save_cover_item(item: Any, output_dir: Path) -> str | None:
    """Write one ebooklib item to output_dir/cover.{ext} and return the filename."""
    try:
        content = item.get_content()
        if not content:
            return None
        suffix = Path(item.get_name()).suffix.lower()
        if suffix not in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif"):
            suffix = ".jpg"
        cover_path = output_dir / f"cover{suffix}"
        write_bytes_atomic(cover_path, content)
        return cover_path.name
    except Exception:
        return None


def extract_epub_cover(epub_path: Path, output_dir: Path) -> str | None:
    """Extract the cover image from an EPUB and save it to output_dir.

    Tries three strategies in order:
      1. Explicit ITEM_COVER type item
      2. OPF cover meta pointing to an item by id
      3. First image whose name contains 'cover' or 'front'
    Returns the saved filename (e.g. "cover.jpg") or None. Never raises.
    """
    try:

        book = read_book(epub_path, ignore_ncx=True)

        for item in cover_images(book):
            result = _save_cover_item(item, output_dir)
            if result:
                return result

        cover_meta = book.get_metadata("OPF", "cover")
        if cover_meta:
            attrs = cover_meta[0][1] if cover_meta[0][1] else {}
            cover_id = attrs.get("content")
            if cover_id:
                item = book.get_item_with_id(cover_id)
                if item:
                    result = _save_cover_item(item, output_dir)
                    if result:
                        return result

        for item in images(book):
            name = item.get_name().lower()
            if "cover" in name or "front" in name:
                result = _save_cover_item(item, output_dir)
                if result:
                    return result
    except Exception:
        pass
    return None


def read_epub_cover_data_url(epub_path: Path, *, book: Any = None) -> str | None:
    """Extract an EPUB cover and return it as a base64 data URL, without writing
    to disk. Mirrors extract_epub_cover's three strategies. For the drop-time
    translate UI, which assesses a raw file path before the book is registered —
    so there is no work dir / cover file yet (cf. get_book_cover, which needs a
    stored epub_id). Never raises.

    `book`: see `extract_epub_metadata` — pass an already-parsed EpubBook to
    avoid a second full copy of the book in RAM (D-273)."""
    try:

        if book is None:
            book = read_book(epub_path, ignore_ncx=True)

        def _data_url(item: Any) -> str | None:
            try:
                content = item.get_content()
            except Exception:
                return None
            if not content:
                return None
            suffix = Path(item.get_name()).suffix.lower()
            mime = {
                ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp",
                ".avif": "image/avif", ".jpeg": "image/jpeg", ".jpg": "image/jpeg",
            }.get(suffix, "image/jpeg")
            return f"data:{mime};base64," + base64.b64encode(content).decode("ascii")

        for item in cover_images(book):
            url = _data_url(item)
            if url:
                return url

        cover_meta = book.get_metadata("OPF", "cover")
        if cover_meta:
            attrs = cover_meta[0][1] if cover_meta[0][1] else {}
            cover_id = attrs.get("content")
            if cover_id:
                item = book.get_item_with_id(cover_id)
                if item:
                    url = _data_url(item)
                    if url:
                        return url

        for item in images(book):
            name = item.get_name().lower()
            if "cover" in name or "front" in name:
                url = _data_url(item)
                if url:
                    return url
    except Exception:
        pass
    return None


def book_paths(epub_id: str) -> BookPaths:
    return BookPaths(epub_id=epub_id, root=WORK_DIR / epub_id)


#: What a conversion folder knows that the book it becomes would otherwise
#: forget. Both are written beside the converted EPUB (see
#: `cli/sidecar.py::_run_convert_pdf`) and carried across at registration.
CARRIED_FROM_CONVERSION = ("import_receipt", "proof_dismissed")


def _carried_from(source_path: Path | None) -> dict:
    """What the folder this EPUB was converted in has to say about it.

    A conversion is registered as a book only when a RUN starts, which can be
    days later or never — so what the import measured (page numbers dropped,
    broken words rejoined) and what the reader has already judged in Proof &
    Fix live in a `meta.json` beside the converted file until then. Without this
    hand-over the same book opened from the Library shows no receipt at all,
    and every hint the reader dismissed comes back.

    Best-effort by design: a missing or unreadable sibling is the ordinary case
    (an EPUB the user picked themselves has no conversion folder), never a
    failed import.
    """
    if source_path is None:
        return {}
    try:
        sibling = Path(source_path).parent / "meta.json"
        if not sibling.exists():
            return {}
        data = json.loads(sibling.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("new_book: no conversion metadata beside %s — %s", source_path, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: data[k] for k in CARRIED_FROM_CONVERSION if data.get(k)}


def new_book(filename: str, source_bytes: bytes,
             source_path: "Path | str | None" = None) -> BookPaths:
    """Allocate a fresh epub_id, write source + meta, return the BookPaths.

    `source_path` is where the file came from, when the caller knows — it is
    read for `_carried_from` and for nothing else; the book's own copy is always
    written from `source_bytes`.
    """
    epub_id = uuid.uuid4().hex[:12]
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.chapters.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(paths.source, source_bytes)

    extracted = extract_epub_metadata(paths.source)
    title = extracted.get("title") or _title_from_filename(filename)
    author = extracted.get("author")
    language = extracted.get("language")
    cover = extract_epub_cover(paths.source, paths.root)

    write_text_atomic(
        paths.meta,
        json.dumps(
            {
                "epub_id": epub_id,
                "filename": filename,
                "title": title,
                "author": author,
                "language": language,
                "cover": cover,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
                **_carried_from(Path(source_path) if source_path else None),
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    return paths


def load_meta(paths: BookPaths) -> dict:
    if not paths.meta.exists():
        return {"epub_id": paths.epub_id, "filename": "(unknown)"}
    return json.loads(paths.meta.read_text(encoding="utf-8"))


def persist_book_target_language(paths: BookPaths, target_language: str) -> None:
    """Record the book's translation target language in meta.json.

    The target language is a durable property of the *translated* book: polish
    re-writes the existing translation in the same language, so it must never be
    re-chosen in the UI or hard-coded. We persist it here at translate time —
    independent of the output path, which the user can rename — so the polish
    pass can recover it authoritatively via ``resolve_polish_target_language``.

    Idempotent read-modify-write; best-effort (never raises into the job).
    """
    lang = (target_language or "").strip()
    if not lang:
        return
    try:
        meta = load_meta(paths)
        if meta.get("target_language") == lang:
            return
        meta["target_language"] = lang
        save_meta(paths, meta)
    except Exception:
        logger.debug("Could not persist target_language for %s", paths.epub_id)


# A single parenthetical group, e.g. "(Swedish)" → "Swedish".
_LANG_SUFFIX_RE = re.compile(r"\(([^()]+)\)")


def _parse_target_language_from_filename(filename: "str | None") -> "str | None":
    """Best-effort recovery of the target language from an output filename.

    Translate names files ``{Author} - {Title} ({Lang}).epub``; polish appends
    `` (Polished)``. Return the last parenthetical that isn't a known
    non-language marker. Legacy fallback only — used when meta.json predates
    the ``target_language`` key.
    """
    if not filename:
        return None
    groups = [g.strip() for g in _LANG_SUFFIX_RE.findall(filename)]
    groups = [g for g in groups if g and g.lower() not in {"polished", "bilingual"}]
    return groups[-1] if groups else None


def resolve_polish_target_language(paths: BookPaths, fallback: str = "") -> str:
    """Authoritatively determine the language a book was translated into.

    Resolution order (most reliable first):
      1. meta.json ``target_language`` — written at translate time for every
         book translated since the persistence fix.
      2. The ``(Lang)`` suffix parsed from a recorded output filename — recovers
         the language for books translated before (1) existed.
      3. The caller-supplied ``fallback`` (e.g. the value the UI passed).
      4. ``""`` — nothing left to read. The caller decides what to do; this
         function does not invent an answer.

    Used by the polish jobs so the polish prompt, colophon, and output naming
    all reflect the real translation language instead of a hard-coded one.

    Step 4 used to return ``"Swedish"``, "preserving historical default
    behaviour". Measured against the real library: 33 of 112 books reach it, but
    31 of those were never translated, so polish is not reachable for them at
    all — it fires for **2 books**, both aborted mid-run. For those two the guess
    was not merely wrong, it was *recorded*: the polish job persists whatever
    this returns (``persist_book_target_language``), so a guess became the
    book's own answer to the question, and every later pass agreed with it.
    """
    meta = load_meta(paths)
    lang = (meta.get("target_language") or "").strip()
    if lang:
        return lang
    for key in ("output_filename", "polish_output_filename"):
        parsed = _parse_target_language_from_filename(meta.get(key))
        if parsed:
            return parsed
    fb = (fallback or "").strip()
    if fb:
        return fb
    logger.warning(
        "%s: no target language in meta.json, in a recorded output filename, or "
        "from the caller — returning empty rather than guessing", paths.epub_id)
    return ""


def persist_book_quote_typography(paths: BookPaths, enabled: bool) -> None:
    """Record whether target-language quote typography (feature N1a) is on for
    this book, in meta.json. Written once at translate-start from the global
    ``quote_typography`` UI flag; every finalize/polish read comes from here, so
    a later polish inherits exactly what the translation used (mirrors the
    ``target_language`` durability contract). Idempotent, best-effort."""
    try:
        meta = load_meta(paths)
        if bool(meta.get("quote_typography", False)) == bool(enabled):
            return
        meta["quote_typography"] = bool(enabled)
        save_meta(paths, meta)
    except Exception:
        logger.debug("Could not persist quote_typography for %s", paths.epub_id)


def persist_book_chapter_overrides(
    paths: BookPaths, overrides: "dict[str, bool] | None"
) -> None:
    """Record the user's per-chapter selection deviations for this book in
    meta.json, so a later resume/reuse run can restore the chapter picker to
    what the user chose instead of resetting to the heuristic defaults (G2).

    ``overrides`` is the deviations-only map the UI sends (only chapters the user
    toggled away from their heuristic default). ``None`` or ``{}`` means "no
    deviations" — the user kept every default — so any previously-stored
    selection is CLEARED: a run that resets to defaults must not leave a stale
    selection behind for the next resume to restore. Idempotent
    read-modify-write; best-effort (never raises into the job)."""
    try:
        clean = {str(k): bool(v) for k, v in (overrides or {}).items()}
        meta = load_meta(paths)
        if clean == (meta.get("chapter_overrides") or {}):
            return
        if clean:
            meta["chapter_overrides"] = clean
        else:
            meta.pop("chapter_overrides", None)
        save_meta(paths, meta)
    except Exception:
        logger.debug("Could not persist chapter_overrides for %s", paths.epub_id)


def read_book_chapter_overrides(paths: BookPaths) -> "dict[str, bool]":
    """The user's persisted per-chapter selection deviations for this book, or an
    empty dict when none were stored / meta.json is unreadable. See
    ``persist_book_chapter_overrides`` — this is the read side the assess-by-id
    path uses to restore the picker on a reuse/resume run."""
    try:
        raw = load_meta(paths).get("chapter_overrides") or {}
        return {str(k): bool(v) for k, v in raw.items()}
    except Exception:
        return {}


def invalidate_polish_for_chapter(paths: BookPaths, chapter_id: str) -> int:
    """Delete every polish artifact derived from one chapter's translation.

    Call this wherever ``chapters/<sid>.xhtml`` is deleted or rewritten after
    a polish pass may already have run. Polish output is a function of the
    translation it was produced from: leave it behind and the book carries a
    polished version of text that no longer exists, and the Compare view pairs
    the NEW translation against the OLD polish — reporting a huge, meaningless
    difference that is really just old-draft vs new-draft (D-226 (a)).

    Deleting is the conservative half of the trade: re-polishing a chapter
    costs the user real money, so only call this where the pairing is
    genuinely stale, never as blanket hygiene.

    Globs ``<sid>.*`` rather than listing suffixes, so the four artifacts that
    exist today (``.xhtml``, ``.critic.json``, ``.critic.after.json``,
    ``.polish_diff.json``) and any added later are all covered without this
    function drifting out of sync with them. The literal ``.`` after the sid
    means a chapter id that is a prefix of another (``ch1`` vs ``ch10``)
    cannot match its neighbour.

    Deletion makes the polish loop regenerate the chapter on its next run —
    its resume-skip is ``if xhtml_path.exists()``. Best-effort; returns the
    number of files removed and never raises into the job.
    """
    removed = 0
    try:
        if not paths.polish_chapters.exists():
            return 0
        for f in paths.polish_chapters.glob(f"{safe_id(chapter_id)}.*"):
            try:
                f.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.debug("Could not invalidate polish artifact %s: %s", f, exc)
    except Exception:
        logger.debug(
            "Could not invalidate polish for %s/%s", paths.epub_id, chapter_id
        )
    return removed


def invalidate_changed_chapter_overrides(
    paths: BookPaths, new_overrides: "dict[str, bool] | None"
) -> None:
    """Delete already-written chapter files whose selection changed since the
    last run, so a resume/reuse re-processes them under the NEW picker choice.

    A chapter's ``chapters/<id>.xhtml`` is written for three different reasons —
    a real translation, an auto-skipped passthrough, and a user-skipped
    passthrough — and the resume path can't tell them apart (it reuses any file
    that already exists). So when the user re-selects a chapter they had skipped
    (or skips one they had translated) between runs, the stale file would ship
    the wrong content: the re-selected chapter stays in the source language, or
    (in batch) the paid translation is overwritten with source.

    Fix: diff the newly-supplied deviations against the ones persisted at the
    previous run; for every chapter whose deviation flipped, appeared, or
    disappeared, delete its ``.xhtml`` + ``.summary`` so the loop re-runs it.
    Deviation keys are spine chapter_ids — the same ids the picker toggles and
    the loop writes files under — so each maps 1:1 to a file. A skip→translate
    flip re-runs one (user-intended) translation; translate→skip is a free
    source rewrite. Best-effort; only meaningful on a reuse run (a fresh book
    has no prior chapter files). Never raises into the job."""
    try:
        old = read_book_chapter_overrides(paths)
        new = {str(k): bool(v) for k, v in (new_overrides or {}).items()}
        changed = {k for k in (set(old) | set(new)) if old.get(k) != new.get(k)}
        for cid in changed:
            sid = safe_id(cid)
            for suffix in (".xhtml", ".summary"):
                f = paths.chapters / f"{sid}{suffix}"
                try:
                    f.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.debug("Could not invalidate %s: %s", f, exc)
            # The polish output for this chapter was produced from the
            # translation we just deleted, so it is stale by construction.
            # Without this the next Compare pairs the re-translated chapter
            # against the old polish and reports the two drafts' difference
            # as if the polish had done it (D-226 (a)).
            invalidate_polish_for_chapter(paths, cid)
    except Exception:
        logger.debug(
            "Could not invalidate changed chapter_overrides for %s", paths.epub_id
        )


def invalidate_chapters_for_retranslate(
    paths: BookPaths, chapter_ids: "list[str] | None"
) -> int:
    """Delete the chapter files the user explicitly asked to have re-translated,
    so the resume path re-runs them. Returns how many chapters were cleared.

    Why this exists alongside `invalidate_changed_chapter_overrides`: that one
    fires on a **changed** selection. The chapter review view's common case is
    re-ticking a chapter that was *already* selected and came back in the source
    language anyway — its override does not change, so nothing would be
    invalidated, the file would survive, the resume-skip
    (``xhtml_path.exists()``) would fire, and the run would be a **silent no-op
    that reports success**. That is the exact failure the review view exists to
    fix, so this is not an optimisation; without it the feature does nothing.

    Deliberately kept separate from `chapter_overrides` rather than folded into
    it: that map means "the user's deviation from the heuristic", and
    overloading it with "do this one again" would make the persisted selection
    misreport what the user actually chose.

    Same cascade as the override path — the polish output for a re-translated
    chapter is stale by construction (D-226 (a)). Best-effort; never raises into
    the job."""
    cleared = 0
    try:
        for cid in {str(c) for c in (chapter_ids or []) if str(c).strip()}:
            sid = safe_id(cid)
            removed = False
            for suffix in (".xhtml", ".summary"):
                f = paths.chapters / f"{sid}{suffix}"
                try:
                    f.unlink()
                    removed = True
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.debug("Could not invalidate %s: %s", f, exc)
            invalidate_polish_for_chapter(paths, cid)
            if removed:
                cleared += 1
    except Exception:
        logger.debug(
            "Could not invalidate retranslate ids for %s", paths.epub_id
        )
    return cleared


def resolve_book_quote_typography(paths: BookPaths) -> bool:
    """Whether this book should get target-language quote typography.

    meta.json is the sole source of truth: it was stamped at translate-start, so
    polish/finalize inherit the translation's choice. Field-less (pre-feature)
    books resolve to ``False`` — a book translated in canonical ASCII is NOT
    retroactively retypeset just because the global flag is now on. The global
    flag is consulted ONLY at translate-start (see ``read_ui_flag``)."""
    try:
        return bool(load_meta(paths).get("quote_typography", False))
    except Exception:
        return False


def read_ui_flag(name: str, default: bool = False) -> bool:
    """Read a boolean from the Rust-owned ``ui_flags.json`` (best-effort).

    Same file ``src-tauri/src/ui_flags.rs`` writes and the Settings toggles use;
    lives beside the book dirs in the Libyx data dir. Missing file / key / parse
    error → ``default``. Read-only; never raises into a job."""
    try:
        raw = json.loads((WORK_DIR / "ui_flags.json").read_text(encoding="utf-8"))
        val = raw.get(name, default)
        return bool(val) if isinstance(val, bool) else default
    except (OSError, json.JSONDecodeError, AttributeError):
        return default


def resolve_output_path(paths: BookPaths, target_language: str) -> Path:
    """Compute the friendly output path and persist its filename to meta.json.

    Called from translate_book_job / finalize_batch_job at EPUB-write time.
    Idempotent: re-running with the same inputs produces the same path and
    overwrites meta.json with identical content.
    """
    meta = enrich_meta_if_needed(paths)
    filename = build_output_filename(meta, target_language)
    if meta.get("output_filename") != filename:
        meta["output_filename"] = filename
        save_meta(paths, meta)
    return paths.root / filename


def enrich_meta_if_needed(paths: BookPaths) -> dict:
    """Load meta.json and back-fill any missing fields from source.epub.

    Handles three independent gaps:
    - title/author absent     → extract DC metadata from the EPUB
    - 'cover' key absent      → extract cover image (sets None if not found)
    - 'language' key absent   → detect from DC:language or <html lang>
                                (sets None if neither is present)

    Writes back to meta.json so the extraction only runs once per gap.
    Safe to call for old jobs that predate any of these fields.
    """
    meta = load_meta(paths)
    need_text = meta.get("title") is None
    need_cover = "cover" not in meta
    need_language = "language" not in meta

    if not need_text and not need_cover and not need_language:
        return meta

    changed = False
    source_exists = paths.source.exists()

    # Single extraction call covers both text-fields and language; reuse it.
    extracted: dict[str, Any] = (
        extract_epub_metadata(paths.source) if source_exists else {}
    )

    if need_text:
        if extracted.get("title"):
            meta["title"] = extracted["title"]
            changed = True
        if extracted.get("author"):
            meta["author"] = extracted["author"]
            changed = True
        if not meta.get("title"):
            meta["title"] = _title_from_filename(meta.get("filename", paths.epub_id))
            changed = True

    if need_cover:
        cover = extract_epub_cover(paths.source, paths.root) if source_exists else None
        meta["cover"] = cover
        changed = True

    if need_language:
        meta["language"] = extracted.get("language") if source_exists else None
        changed = True

    if changed and paths.meta.exists():
        write_text_atomic(paths.meta, json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def load_glossary(paths: BookPaths) -> dict | None:
    if not paths.glossary.exists():
        return None
    return json.loads(paths.glossary.read_text(encoding="utf-8"))


def read_glossary_scope(paths: BookPaths) -> "frozenset[str] | None":
    """The chapter ids the glossary was built from, or None for whole-book.

    An unreadable file reads as the empty scope, not as whole-book: the safe
    error is one extra top-up, never a chapter translated without its names.
    """
    p = paths.glossary_scope
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return frozenset(str(i) for i in raw.get("chapter_ids") or [])
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("Unreadable %s (%s) — treating the glossary scope as empty", p, exc)
        return frozenset()


def write_glossary_scope(paths: BookPaths, chapter_ids: "Iterable[str] | None") -> None:
    """Record the glossary's chapter scope. None removes the record, which
    marks the glossary as whole-book."""
    if chapter_ids is None:
        paths.glossary_scope.unlink(missing_ok=True)
        return
    write_text_atomic(
        paths.glossary_scope,
        json.dumps({"chapter_ids": sorted(chapter_ids)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def existing_valid_glossary(paths: BookPaths) -> dict | None:
    """Return the on-disk glossary dict iff it parses as JSON and validates
    against the canonical Glossary schema; else None.

    Used by the pipeline orchestrator and the sidecar to check whether a
    previous run already produced a valid glossary before paying for a new
    glossary pass.

    A malformed JSON or schema-invalid file is treated as incomplete and
    triggers a re-run; a new glossary overwrites the corrupt file.
    Validation against the 2.0 Glossary schema accepts 1.x glossaries too
    because every 2.0-only field is optional.
    """
    if not paths.glossary.exists():
        return None
    try:
        raw = json.loads(paths.glossary.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning(
            "Glossary at %s is malformed JSON (%s) — will regenerate",
            paths.glossary, exc,
        )
        return None
    from app.glossary import Glossary  # local import to keep storage lightweight
    from pydantic import ValidationError
    try:
        Glossary.model_validate(raw)
    except ValidationError as exc:
        logger.warning(
            "Glossary at %s failed schema validation — will regenerate. "
            "errors=%s",
            paths.glossary, exc.error_count(),
        )
        return None
    if not isinstance(raw, dict):
        # Defensive: model_validate would normally reject this, but if
        # someone writes a list at the top level the round-trip via
        # model_dump still wouldn't match what callers expect.
        return None
    return raw


def save_batch_metadata(paths: BookPaths, data: dict) -> None:
    """Filesystem backup of batch-mode metadata (mirror of the Redis hash).

    Used so a 24h pending batch can survive a Redis flush or worker restart.
    Written atomically via a temp file in the same directory to avoid
    partial reads if the worker crashes mid-write.
    """
    write_text_atomic(
        paths.batch_metadata,
        json.dumps(data, ensure_ascii=False, indent=2),
    )


def load_batch_metadata(paths: BookPaths) -> dict | None:
    """Read the on-disk batch metadata if present, else None."""
    if not paths.batch_metadata.exists():
        return None
    try:
        return json.loads(paths.batch_metadata.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
