"""The pile: article EPUBs waiting to be bound into one book.

The user drops a converted article in, it waits — for a day or a month — and
when the pile is worth binding it becomes one EPUB that the ordinary chain
translates. This module owns the waiting; `app.epub_merge` owns the binding.

**A folder per clipping, not a table.** The same shape `app.storage.new_book`
uses for a registered book, and for the same reason: the durable thing is a
file, and a row that disagrees with the filesystem is a bug that only shows up
later. Ordering is the one piece of state that is not derivable from the files,
so it lives in each clipping's own `meta.json` as `position` — a single index
file would be a second place for the truth to live.

**Validation happens at the door of the pile, not at bind time.** `add` runs
`epub_merge.inspect_epub`, which is the same selection `merge_epubs` performs,
so a file that could not be bound is refused while the user is still looking at
it rather than weeks later when the pile is finally bound.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.epub_merge import MergeError, MergeReport, inspect_epub, merge_epubs
from app.paths import work_dir
from app.storage import write_bytes_atomic, write_text_atomic

logger = logging.getLogger(__name__)

CLIPPINGS_DIRNAME = "clippings"
#: The book's own cover, chosen before the pile is bound. A FILE beside the
#: pile rather than inside it: `list_clippings` reads every subfolder of the
#: pile as a clipping, so anything that needs a folder would come back as an
#: article. It is a sibling of `clippings/` and `bound/` for the same reason
#: those two are siblings of each other.
#:
#: Always JPEG, because the frontend hands it over already re-encoded — it has
#: to decode the picture to show it on the cover anyway, and doing the work
#: there keeps this module free of an image library.
#:
#: That used to be load-bearing for a second reason which is now gone, and the
#: reason is recorded because the sentence it replaces was wrong for two days:
#: Pillow rode into the FROZEN app with the PDF chain while being in neither
#: `pyproject.toml` nor the venv, so a module importing it would fail every
#: test here and work in production — D-482's trap facing the other way.
#: **D-669 stopped shipping Pillow** (`"PIL"` in `libyx-sidecar.spec`'s
#: excludes), so it is now absent everywhere and the asymmetry is gone. An
#: import would fail in both places instead of neither, which is a better
#: failure but still a failure: this module wants no image library either way.
COVER_NAME = "pile-cover.jpg"
# Bound books live BESIDE the pile, not inside it: `list_clippings` reads every
# subfolder of the pile as a clipping, and a bound book's folder carries the
# same two files — so nested, every book you bound would come back as an
# article waiting to be bound.
BOUND_DIRNAME = "bound"
SOURCE_NAME = "source.epub"
META_NAME = "meta.json"


@dataclass
class Clipping:
    """One article waiting in the pile."""

    id: str
    filename: str
    title: str
    author: str = ""
    language: str = ""
    words: int = 0
    #: Raw document bytes — what the pre-run cost estimate is priced from. See
    #: `epub_merge.SourceReport.chars`; a word count is not interchangeable.
    chars: int = 0
    chapters: int = 1
    #: Where the article was fetched from, when it was fetched rather than
    #: dropped or pasted. Kept on the RECORD as well as in the article's own
    #: `dc:source`, because the pile row shows the domain and reading it back
    #: out of the EPUB for every redraw would open every file in the pile.
    #: Empty for a dropped EPUB and for a paste with no address.
    source_url: str = ""
    #: Which door it came in by — "epub", "paste" or "fetch". The row says so,
    #: because "3 649 words" reads the same whether the article was converted
    #: by a tool the user trusts or scraped off a page five seconds ago. Empty
    #: on records written before the field existed: unknown is shown as nothing
    #: rather than guessed, since the guess would be wrong for exactly the
    #: clippings that predate it.
    origin: str = ""
    dropped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    position: int = 0
    added_at: str = ""
    #: When this article was last bound INTO a book, or "" for one that never
    #: has been. Binding does not consume the pile — see `bind_clippings` — so
    #: without this the pile gives no way at all to tell an article you have
    #: already used from one you added five minutes ago, and the two look
    #: identical in a list of twenty.
    #:
    #: A timestamp rather than a flag, at the same cost, and the same shape as
    #: `added_at` beside it: "already used" and "used in June" are different
    #: answers, and the second is the one you want when deciding whether to bind
    #: the article again. Not the BOOK's title — a title goes stale the moment
    #: the book is renamed or deleted, and a mark that lies is worse than a mark
    #: that says less.
    #:
    #: Empty on records written before the field existed, which reads as "never
    #: bound" for an article that may well have been. Unknown is shown as
    #: nothing rather than guessed, exactly as `origin` above is — and here the
    #: error corrects itself the next time the article is bound.
    bound_at: str = ""
    #: The user's word that this article is already in the language the book is
    #: for, so a bind copies it through untranslated. Its own field and never
    #: derived from `language`: that one is re-read from the file on every
    #: refresh and is a detector's guess, while this is a decision (D-683).
    #: False on records written before the field existed, which is what they
    #: always meant.
    keep_original: bool = False

    @property
    def paths(self) -> "ClippingPaths":
        return clipping_paths(self.id)


@dataclass(frozen=True)
class ClippingPaths:
    id: str
    root: Path

    @property
    def source(self) -> Path:
        return self.root / SOURCE_NAME

    @property
    def meta(self) -> Path:
        return self.root / META_NAME


def clippings_dir() -> Path:
    return work_dir() / CLIPPINGS_DIRNAME


def clipping_paths(clipping_id: str) -> ClippingPaths:
    return ClippingPaths(id=clipping_id, root=clippings_dir() / clipping_id)


def bound_dir() -> Path:
    return work_dir() / BOUND_DIRNAME


def cover_path() -> Path:
    return work_dir() / COVER_NAME


def stored_cover() -> Path | None:
    """The chosen cover, or None. Never raises — a missing cover is a state."""
    path = cover_path()
    return path if path.is_file() else None


def set_cover(data: bytes) -> Path:
    """Keep `data` as the book's cover, replacing whatever was there.

    One file, overwritten: there is one book being assembled at a time, and a
    second copy would be a second answer to "what is on the cover?".
    """
    if not data:
        raise MergeError("There was no picture to use.")
    path = cover_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, data)
    logger.info("clippings: cover set — %d bytes", len(data))
    return path


def clear_cover() -> bool:
    path = cover_path()
    if not path.is_file():
        return False
    path.unlink(missing_ok=True)
    logger.info("clippings: cover removed")
    return True


def _slug(name: str) -> str:
    """A book title as a folder name, on every filesystem Libyx runs on.

    Deliberately dull rather than clever: the title itself still travels in the
    EPUB's metadata, so nothing is lost by flattening it here.
    """
    cleaned = re.sub(r"[^\w \-]", "-", name, flags=re.UNICODE).strip(" .-")
    return (cleaned or "Collected articles")[:80]


def bound_book_path(title: str) -> Path:
    """Where a book bound from the pile goes, and it is somewhere findable.

    A temp folder was the first answer, copied from the PDF conversion — and it
    is wrong here for a reason the conversion does not have. A converted PDF is
    a step on the way to a translation; a bound book is a thing the user just
    MADE, and asking where it went is the first thing anyone does. Binding twice
    with the same name gets a numbered neighbour rather than an overwrite.
    """
    slug = _slug(title)
    root = bound_dir() / slug
    n = 2
    while root.exists():
        root = bound_dir() / f"{slug}-{n}"
        n += 1
    return root / f"{slug}.epub"


def _load(paths: ClippingPaths) -> Clipping | None:
    """One clipping off disk, or None if the folder is not one.

    Never raises. A half-written folder — the app was killed between the two
    writes in `add` — is not an error the user can act on; it is something to
    skip and clean up.
    """
    if not paths.meta.is_file() or not paths.source.is_file():
        return None
    try:
        data = json.loads(paths.meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("clippings: unreadable meta.json in %s", paths.root)
        return None
    known = {f for f in Clipping.__dataclass_fields__}
    return Clipping(**{k: v for k, v in data.items() if k in known})


def _save(clipping: Clipping) -> Clipping:
    write_text_atomic(clipping.paths.meta,
                      json.dumps(asdict(clipping), ensure_ascii=False, indent=2))
    return clipping


def as_payload(clipping: Clipping) -> dict:
    """One clipping as the UI receives it — the record plus its folder.

    `root` is derived rather than stored: it is where the reading view opens to
    correct one article before the pile is bound, and a path written into
    meta.json would be wrong the moment the work dir moved.

    A single function because the shape has to be the same whichever call
    produced it. It was not, briefly: `add` returned the bare record and only
    the listing carried `root`, so the newly added clipping was the one row the
    editor could not have opened.
    """
    return {**asdict(clipping), "root": str(clipping.paths.root)}


def _backfill_chars(clipping: Clipping) -> Clipping:
    """Give a clipping written before `chars` existed its character count.

    The pile predates the book panel's cost estimate, which is priced from
    characters and not from words. A record with `chars = 0` and words in it is
    one of those older ones, and left alone it would quote the whole pile at
    nothing — a $0.00 that reads like an answer rather than like a missing
    field. Reading the EPUB back is the only way to get the number, so it is
    done once and written down.

    Never raises: a clipping whose file has gone bad is still a clipping the
    user can see and remove, and refusing to list the pile over a stale count
    would be the worse failure.
    """
    if clipping.chars or not clipping.words:
        return clipping
    try:
        clipping.chars = inspect_epub(clipping.paths.source).chars
    except Exception:
        logger.warning("clippings: could not measure %s", clipping.id)
        return clipping
    return _save(clipping)


def list_clippings() -> list[Clipping]:
    """The pile, in the order it will be bound."""
    root = clippings_dir()
    if not root.is_dir():
        return []
    found = [_backfill_chars(c) for c in (_load(clipping_paths(d.name))
                                          for d in root.iterdir() if d.is_dir()) if c]
    # `added_at` breaks the tie so a pile that has never been reordered still
    # comes out oldest-first rather than in whatever order the filesystem lists.
    return sorted(found, key=lambda c: (c.position, c.added_at, c.id))


def get_clipping(clipping_id: str) -> Clipping | None:
    return _load(clipping_paths(clipping_id))


def add_clipping(filename: str, source_bytes: bytes,
                 *, extra_warnings: list[str] | None = None,
                 source_url: str = "", origin: str = "epub") -> Clipping:
    """Put one article EPUB in the pile. Raises `MergeError` if it cannot be.

    The bytes are copied in rather than referenced: the pile has to survive the
    user moving or deleting the download it came from, and an article EPUB is
    tens of kilobytes.

    `extra_warnings` is for what the CALLER knows and the file cannot say — a
    pasted article whose pictures would not come, for instance. `inspect_epub`
    can only report on the bytes it is handed, and by then a picture that never
    arrived is simply a picture that was never there.
    """
    clipping_id = uuid.uuid4().hex[:12]
    paths = clipping_paths(clipping_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    try:
        write_bytes_atomic(paths.source, source_bytes)
        info = inspect_epub(paths.source)
    except Exception:
        # Nothing half-added stays in the pile. `inspect_epub` refuses files
        # that cannot be bound, and the folder must go with the refusal.
        shutil.rmtree(paths.root, ignore_errors=True)
        raise

    existing = list_clippings()
    clipping = Clipping(
        id=clipping_id,
        filename=filename,
        # `inspect_epub` already falls back to the file's stem when the EPUB
        # names no title, so there is nothing left to guess here.
        title=info.title,
        author=info.author,
        language=info.language,
        words=info.words,
        chars=info.chars,
        chapters=len(info.chapters),
        source_url=source_url,
        origin=origin,
        dropped=list(info.dropped),
        warnings=list(info.warnings) + list(extra_warnings or []),
        position=(max((c.position for c in existing), default=-1) + 1),
        added_at=datetime.now(timezone.utc).isoformat(),
    )
    _save(clipping)
    logger.info("clippings: added %s — %r, %d words", clipping_id,
                clipping.title, clipping.words)
    return clipping


def compose_clipping(source_html: str, *, title: str = "", language: str = "",
                     author: str = "", source_url: str = "",
                     fetch_pictures: bool = True, origin: str = "") -> Clipping:
    """Put a PASTED article in the pile.

    The paste becomes an EPUB first and enters through `add_clipping` after —
    deliberately, rather than growing a second way in. A composed clipping is
    then validated by the same `inspect_epub` at the same door, stored in the
    same folder shape, editable through the same reading view, and bound by the
    same merge. Nothing below the door can tell the two apart, which is the
    whole reason the pile was built the way it was (D-478).
    """
    from app.paste_compose import compose_bytes

    data, report = compose_bytes(
        source_html, title=title, language=language, author=author,
        source_url=source_url, fetch_pictures=fetch_pictures)
    filename = f"{_slug(report.title) or 'pasted-article'}.epub"
    clipping = add_clipping(filename, data, extra_warnings=report.warnings,
                            source_url=source_url,
                            # An address is what separates the two: a paste has
                            # none, and a fetch cannot have been made without one.
                            # A caller that knows better (a dropped text file)
                            # says so.
                            origin=origin or ("fetch" if source_url.strip() else "paste"))
    logger.info("clippings: composed %s from a paste — %d words, %d picture(s)",
                clipping.id, report.words, report.pictures)
    return clipping


def add_text_clipping(path: Path, *, fetch_pictures: bool = True) -> Clipping:
    """Put a dropped Markdown or plain-text FILE in the pile.

    Rendered to HTML and handed to `compose_clipping` — the paste's door, not a
    new one — so the article is validated, stored, edited and bound exactly like
    a paste (D-478). `origin` is "text" so the row can say where it came from.
    """
    from app.text_intake import file_to_html

    source_html, title = file_to_html(Path(path))
    return compose_clipping(source_html, title=title,
                            fetch_pictures=fetch_pictures, origin="text")


def set_keep_original(ids: list[str], keep: bool) -> int:
    """Mark articles as already in the right language — or not — in one call.

    Returns how many records changed. An id no longer in the pile is skipped
    rather than refused: the caller is a list that may have been drawn before
    another action removed something, the same tolerance `reorder_clippings`
    extends.
    """
    changed = 0
    for cid in ids:
        clipping = get_clipping(cid)
        if clipping is None or clipping.keep_original == keep:
            continue
        clipping.keep_original = keep
        _save(clipping)
        changed += 1
    return changed


def remove_clipping(clipping_id: str) -> bool:
    paths = clipping_paths(clipping_id)
    if not paths.root.is_dir():
        return False
    shutil.rmtree(paths.root, ignore_errors=True)
    logger.info("clippings: removed %s", clipping_id)
    return True


def rename_clipping(clipping_id: str, title: str) -> Clipping:
    clipping = get_clipping(clipping_id)
    if clipping is None:
        raise MergeError("That clipping is no longer in the pile.")
    name = title.strip()
    if not name:
        raise MergeError("A chapter needs a name.")
    clipping.title = name
    return _save(clipping)


def refresh_clipping(clipping_id: str) -> Clipping:
    """Re-read a clipping whose EPUB has changed under it.

    The reading view edits `source.epub` in place, so the word count recorded
    when the clipping was added stops being true the moment somebody deletes a
    paragraph. The user's own `title` is kept — that is theirs, not the file's.
    """
    clipping = get_clipping(clipping_id)
    if clipping is None:
        raise MergeError("That clipping is no longer in the pile.")
    info = inspect_epub(clipping.paths.source)
    clipping.author = info.author
    clipping.language = info.language
    clipping.words = info.words
    clipping.chars = info.chars
    clipping.chapters = len(info.chapters)
    clipping.dropped = list(info.dropped)
    clipping.warnings = list(info.warnings)
    return _save(clipping)


def reorder_clippings(order: list[str]) -> list[Clipping]:
    """Set the pile's order from `order`; anything not named keeps its place after.

    Tolerant on purpose — the caller is a UI list that may have been drawn
    before another window removed something, and a stale id must not lose the
    whole reorder.
    """
    current = {c.id: c for c in list_clippings()}
    ranked = [cid for cid in order if cid in current]
    ranked += [cid for cid in current if cid not in set(ranked)]
    for position, cid in enumerate(ranked):
        clipping = current[cid]
        if clipping.position != position:
            clipping.position = position
            _save(clipping)
    return list_clippings()


def bind_clippings(output_path: str | Path, *, title: str,
                   ids: list[str] | None = None,
                   language: str | None = None) -> MergeReport:
    """Bind the pile — or the named part of it — into one book.

    Nothing is removed from the pile. Binding is not consuming: the user may
    want the same article in a second collection, and a bind that emptied the
    pile would be unrecoverable from a mis-click.

    What IS written back is `bound_at` on each article that went in, which is
    the only trace binding leaves on the pile — see the field. Stamped AFTER the
    merge returns, never before: a bind that raises has produced no book, and an
    article marked as bound into a book that does not exist is a mark that lies.
    A stamp that cannot be written is logged and swallowed, because a mark is
    worth less than the book the user just made.
    """
    pile = list_clippings()
    if ids is not None:
        chosen = {cid: n for n, cid in enumerate(ids)}
        pile = sorted((c for c in pile if c.id in chosen),
                      key=lambda c: chosen[c.id])
    if not pile:
        raise MergeError("There is nothing in the pile to bind.")
    name = title.strip() or "Collected articles"
    report = merge_epubs([c.paths.source for c in pile], output_path,
                         title=name, language=language,
                         titles=[c.title for c in pile],
                         cover=stored_cover())
    stamp = datetime.now(timezone.utc).isoformat()
    for clipping in pile:
        try:
            clipping.bound_at = stamp
            _save(clipping)
        except OSError:  # noqa: PERF203 — one unwritable record, not a lost book
            logger.warning("clippings: could not mark %s as bound", clipping.id)
    return report
