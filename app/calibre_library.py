"""Read the user's Calibre library — read-only, and never anything else.

A Calibre library is a folder of book files plus one SQLite index
(`metadata.db`). This module finds it, reads it, and hands back rows that point
at real files on disk. It is the whole backend of the "choose from Calibre"
picker; the file it names is then dropped into the door every other import
already uses, so nothing below `app.storage.new_book` knows Calibre exists.

**Read-only, and the mode is enforced by SQLite rather than by discipline.**
Every connection is opened `file:…?mode=ro`, so a write raises
`attempt to write a readonly database` — see `test_calibre_library.py`, which
pins that rather than trusting a code review.

**Why not `calibredb`.** Calibre ships a command-line tool that reads the same
data, and it REFUSES TO RUN while the Calibre GUI is open — measured, and not a
locking error but a flat refusal before it reads anything:

    Another calibre program such as calibre-server or the main calibre program
    is running. Having multiple programs that can make changes to a calibre
    library running at the same time is a bad idea.

That is the normal condition: someone thinking about their Calibre books usually
has Calibre open. Reading `metadata.db` directly has no such problem — SQLite
readers do not block, and the database is not in WAL mode. Measured with the GUI
running and three calibre processes alive: the whole library in 7 ms, no contention.

**Never write, and this is mechanical rather than cautious.** `metadata.db`
carries 45 triggers, and the ones on `books` call `title_sort()` — a SQL
function Calibre registers from Python at runtime. It does not exist in the
file. An outside writer does not get a risky write, it gets
`no such function: title_sort` and a half-applied statement. Calibre also holds
the library in memory while open, so a write that did land would be discarded.
The translated book therefore goes where Libyx's output already goes and the
user adds it to Calibre themselves.

See `docs/CALIBRE_LIBRARY_INVESTIGATION.md` for the measurements behind each of
those paragraphs.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.paths import work_dir

logger = logging.getLogger(__name__)

#: Calibre's own schema marker. It has read 26 for many years; a library written
#: by a much newer Calibre could mean columns moved under us. Refusing loudly
#: beats reading a schema we have never seen and reporting nonsense — and the
#: ceiling is generous, because a bump is far more likely to ADD tables than to
#: move `books.path`.
KNOWN_SCHEMA_VERSION = 26
MAX_SCHEMA_VERSION = 40

#: Formats Libyx can open, best first.
#:
#: KEPUB is on the list because it was measured, not assumed: a Kobo `.kepub` is
#: an ordinary EPUB with per-sentence `<span>`s, and all ten on the reference
#: disk passed `epub_merge.inspect_epub` with correct chapter counts and
#: language. ORIGINAL_EPUB is Calibre's backup of the file as it was before a
#: conversion — real, readable, and ranked below the current one because the
#: current one is what the user sees in Calibre.
SUPPORTED_FORMATS = ("EPUB", "KEPUB", "ORIGINAL_EPUB", "PDF")

#: Named so the picker can say WHY a row is greyed rather than just greying it.
#: These are readable files that Libyx has no importer for.
KNOWN_UNSUPPORTED = ("MOBI", "AZW3", "AZW", "LIT", "LRF", "FB2", "DJVU",
                     "RTF", "DOCX", "ODT", "TXT", "HTMLZ", "CBZ", "CBR")

COVER_NAME = "cover.jpg"
DB_NAME = "metadata.db"

#: A title shorter than this is not allowed to match by prefix. "Ash" would
#: otherwise mark every book whose title starts with those letters.
MIN_PREFIX_CHARS = 8

_ARTICLE_RE = re.compile(r"\b(the|a|an)\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class CalibreError(Exception):
    """Something the user can act on, written for a reader.

    `reason` is the stable code the UI branches on; `str(exc)` is the sentence
    it shows when it has nothing better.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class CalibreBook:
    """One row of the picker."""

    id: int
    title: str
    authors: str
    #: Everything the one query returns, because the card shows all of it and a
    #: second query per row would be one round trip per book for a list that renders once.
    series: str = ""
    series_index: float | None = None
    language: str = ""
    #: An ARRAY, not a comma-joined string: the picker facets on tags, and
    #: re-splitting a string it had just joined would be the kind of round trip
    #: that quietly loses a tag containing a comma.
    tags: tuple[str, ...] = ()
    publisher: str = ""
    pubdate: str = ""
    added: str = ""
    formats: tuple[str, ...] = ()
    #: The format that will actually be imported, or "" when none is supported.
    chosen_format: str = ""
    #: Absolute path to that file. None when the row names no file we can open —
    #: either an unsupported format, or a file the database lists and the disk
    #: does not have (2 of 460 on the reference library).
    file_path: str | None = None
    size: int = 0
    cover_path: str | None = None
    #: The publisher's blurb, as Calibre stores it: raw HTML or None. NOT
    #: sanitised here — the frontend has to sanitise before injecting anyway,
    #: and doing it twice in two languages is two places for the allowlist to
    #: drift apart.
    comments: str | None = None
    #: Whatever the user's own Calibre columns hold for this book, keyed by the
    #: column's `label`. Bool columns are real booleans on EVERY book (see
    #: `_read_custom_columns`); int columns are the value or None.
    custom: dict = field(default_factory=dict)
    #: HOW MANY Libyx books look like this one, not which. A count, because the
    #: same source book is often translated more than once — on the reference
    #: library 55 Libyx books land on 38 Calibre rows — so a single id would
    #: have to pick one arbitrarily and would read as "already done" rather than
    #: "you have three of these". A HINT drawn on the card, never a state the
    #: app acts on.
    translations_count: int = 0

    def as_payload(self) -> dict:
        d = asdict(self)
        d["formats"] = list(self.formats)
        d["tags"] = list(self.tags)
        return d


@dataclass(frozen=True)
class CustomColumn:
    """One of the user's own Calibre columns, as the picker can use it."""

    id: int
    #: The machine name the user typed (`pages`, `läst`). Keys `CalibreBook.custom`.
    label: str
    #: The display name the user typed (`Pages`, `Läst`). THE USER'S OWN WORD,
    #: in the user's own language — it is rendered as-is and never translated.
    name: str
    #: "int" or "bool". Nothing else is offered: a text column would be a fourth
    #: facet with no measured shape, and a range filter is out of scope.
    datatype: str


@dataclass(frozen=True)
class LibraryRef:
    """A library the user has opened, for the picker's library switcher."""

    path: str
    exists: bool
    is_current: bool = False
    #: Calibre's own use count from `gui.json`, so the list can be ordered by
    #: what the user actually uses rather than alphabetically.
    uses: int = 0


# ── finding calibre ──────────────────────────────────────────────────────────

def config_dir() -> Path | None:
    """Calibre's configuration folder, or None if Calibre was never installed.

    `CALIBRE_CONFIG_DIRECTORY` is Calibre's own documented override and wins, so
    a user who moved it is not told they have no Calibre.
    """
    override = os.environ.get("CALIBRE_CONFIG_DIRECTORY", "").strip()
    if override:
        found = Path(override).expanduser()
        return found if found.is_dir() else None

    if sys.platform == "darwin":
        candidate = Path.home() / "Library" / "Preferences" / "calibre"
    elif sys.platform.startswith("win"):
        appdata = os.environ.get("APPDATA", "")
        if not appdata:
            return None
        candidate = Path(appdata) / "calibre"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
        candidate = base / "calibre"
    return candidate if candidate.is_dir() else None


def _read_json(path: Path) -> dict:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def known_libraries() -> list[LibraryRef]:
    """Every library Calibre knows about, current one first.

    Two files, and both are plain JSON:

      * `global.py.json` → `library_path`, the library open right now.
      * `gui.json` → `library_usage_stats`, a dict of EVERY library the user has
        ever opened with a use count. That is the answer to "what if they have
        more than one", and it costs nothing to read.

    A trap recorded so nobody chases it: `global.py.json` also carries a
    `database_path` key. On the reference machine it points at a file that does
    not exist. It is a legacy setting; `library_path` + `metadata.db` is the truth.
    """
    conf = config_dir()
    if conf is None:
        return []

    current = str(_read_json(conf / "global.py.json").get("library_path") or "").strip()
    stats = _read_json(conf / "gui.json").get("library_usage_stats")
    uses: dict[str, int] = stats if isinstance(stats, dict) else {}

    seen: dict[str, LibraryRef] = {}
    if current:
        seen[current] = LibraryRef(path=current, exists=_looks_like_library(Path(current)),
                                   is_current=True, uses=int(uses.get(current, 0) or 0))
    for path, count in uses.items():
        if not isinstance(path, str) or path in seen:
            continue
        seen[path] = LibraryRef(path=path, exists=_looks_like_library(Path(path)),
                                is_current=False, uses=int(count or 0))

    out = list(seen.values())
    out.sort(key=lambda r: (not r.is_current, not r.exists, -r.uses, r.path))
    return out


def _looks_like_library(path: Path) -> bool:
    try:
        return (path / DB_NAME).is_file()
    except OSError:
        return False


# ── reading one library ──────────────────────────────────────────────────────

_BOOKS_QUERY = """
SELECT b.id, b.title, b.path, b.has_cover, b.pubdate, b.timestamp,
       b.series_index, b.author_sort, b.sort AS title_sort,
  (SELECT GROUP_CONCAT(a.name, ' & ') FROM books_authors_link l
     JOIN authors a ON a.id = l.author WHERE l.book = b.id)          AS authors,
  (SELECT s.name FROM books_series_link sl JOIN series s ON s.id = sl.series
     WHERE sl.book = b.id)                                          AS series,
  (SELECT GROUP_CONCAT(t.name, ', ') FROM books_tags_link tl
     JOIN tags t ON t.id = tl.tag WHERE tl.book = b.id)              AS tags,
  (SELECT GROUP_CONCAT(lg.lang_code, ', ') FROM books_languages_link bl
     JOIN languages lg ON lg.id = bl.lang_code WHERE bl.book = b.id) AS lang,
  (SELECT p.name FROM books_publishers_link pl
     JOIN publishers p ON p.id = pl.publisher WHERE pl.book = b.id)  AS publisher,
  (SELECT c.text FROM comments c WHERE c.book = b.id)                AS comments
FROM books b
ORDER BY b.author_sort COLLATE NOCASE, b.series_index, b.sort COLLATE NOCASE
"""


def _connect(db: Path) -> sqlite3.Connection:
    """A read-only connection, or a CalibreError written for a reader.

    The two failure modes are different sentences because they are different
    mistakes: a folder that is not a Calibre library, and a file that is not a
    database at all. Both were measured; both come back as clean exceptions
    rather than as crashes.
    """
    if not db.is_file():
        raise CalibreError("no_library",
                           f"No Calibre library at {db.parent} — {DB_NAME} is not there.")
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error as exc:
        raise CalibreError("unreadable", f"That library could not be opened: {exc}") from exc
    con.row_factory = sqlite3.Row
    try:
        version = int(con.execute("PRAGMA user_version").fetchone()[0])
    except (sqlite3.DatabaseError, TypeError, ValueError) as exc:
        con.close()
        raise CalibreError("not_a_database",
                           "That file is not a Calibre database.") from exc
    if version > MAX_SCHEMA_VERSION:
        con.close()
        raise CalibreError(
            "schema_too_new",
            f"This Calibre library was written by a newer Calibre "
            f"(database version {version}). Libyx knows up to {MAX_SCHEMA_VERSION}.")
    try:
        con.execute("SELECT 1 FROM books LIMIT 1").fetchone()
    except sqlite3.DatabaseError as exc:
        con.close()
        raise CalibreError("not_a_database",
                           "That file is not a Calibre database.") from exc
    return con


def _split_tags(raw) -> tuple[str, ...]:
    """`GROUP_CONCAT` output back into the list it came from.

    Calibre allows a comma inside a tag name, and this join cannot represent
    one — so the split is best-effort by construction and the empties are
    dropped rather than surfaced as blank chips.
    """
    return tuple(t.strip() for t in str(raw or "").split(",") if t.strip())


def _safe_join(root: Path, relative: str) -> Path | None:
    """`root / relative`, or None if the result escapes `root`.

    `books.path` is Calibre-generated and clean — across every row of the reference
    library there is not one absolute path, `..` segment or backslash. It is
    still a string read off disk, and this is the guard the PDF and paste paths
    already apply to every path they are handed.
    """
    rel = (relative or "").strip()
    if not rel:
        return None
    try:
        candidate = (root / rel).resolve()
        return candidate if candidate.is_relative_to(root.resolve()) else None
    except (OSError, ValueError):
        return None


def _choose_format(formats: dict[str, tuple[str, int]],
                   root: Path, book_dir: Path) -> tuple[str, str | None, int]:
    """The best format we can open, its absolute path, and its size.

    Returns `("", None, 0)` when the book has nothing Libyx reads — six books
    on the reference library, all MOBI- or AZW3-only. Deliberately does NOT
    shell out to Calibre's `ebook-convert` to rescue them: that would make the
    feature depend on another application's binary sitting at a fixed path, for
    six books out of four hundred.
    """
    for fmt in SUPPORTED_FORMATS:
        entry = formats.get(fmt)
        if not entry:
            continue
        name, size = entry
        candidate = _safe_join(root, f"{book_dir}/{name}.{fmt.lower()}")
        if candidate is not None and candidate.is_file():
            return fmt, str(candidate), size
    return "", None, 0


def _read_custom_columns(con) -> tuple[list[CustomColumn], dict[int, dict]]:
    """The user's own columns, and their values per book.

    **Discovered, never assumed.** The reference library happens to hold three
    (`pages`, `läst`, `omdöme`); another holds none, or five with different
    names in a different language. Nothing may expect a particular one.

    Only `int` and `bool` are taken. A text or enum column would be a facet with
    no measured shape behind it, and `is_multiple` columns store their values
    through a link table rather than in `custom_column_N` — a second read path
    for a kind of column nothing in this design uses.

    **A bool column is normalised across EVERY book, and that is the whole
    reason this returns a dict rather than raw rows.** Calibre writes a row only
    when the box is ticked: `custom_column_2` on the reference library holds 114
    rows and all 114 are true. Reading the table alone therefore knows nothing
    about the other 334 books — "not read" and "no such column" would look
    identical.
    """
    try:
        rows = con.execute(
            "SELECT id, label, name, datatype, is_multiple FROM custom_columns"
        ).fetchall()
    except sqlite3.DatabaseError:
        return [], {}

    columns: list[CustomColumn] = []
    values: dict[int, dict] = {}
    for row in rows:
        datatype = str(row["datatype"] or "")
        if datatype not in ("int", "bool") or row["is_multiple"]:
            continue
        column = CustomColumn(id=int(row["id"]), label=str(row["label"] or ""),
                              name=str(row["name"] or ""), datatype=datatype)
        if not column.label:
            continue
        try:
            found = con.execute(
                f"SELECT book, value FROM custom_column_{column.id}").fetchall()
        except sqlite3.DatabaseError:
            # A column the metadata declares and the schema does not carry. Skip
            # it rather than fail the whole library for one broken row.
            logger.warning("calibre: custom column %s has no table", column.id)
            continue
        columns.append(column)
        for entry in found:
            book = int(entry["book"])
            raw = entry["value"]
            if datatype == "bool":
                values.setdefault(book, {})[column.label] = bool(raw)
            else:
                values.setdefault(book, {})[column.label] = (
                    int(raw) if raw is not None else None)
    return columns, values


def read_library(library_path: str | Path) -> tuple[list[CalibreBook], list[CustomColumn]]:
    """Every book in the library at `library_path`, in Calibre's own order.

    One query for the metadata and one for the formats, then the rows are joined
    in Python — the whole library came back in 7 ms on the reference machine, which
    extrapolates to about a third of a second for twenty thousand. So the whole
    library is handed over at once and the picker's search runs in memory; there
    is no paging to build and no index to keep.
    """
    root = Path(library_path).expanduser()
    con = _connect(root / DB_NAME)
    try:
        columns, custom_values = _read_custom_columns(con)
        bool_labels = [c.label for c in columns if c.datatype == "bool"]
        by_book: dict[int, dict[str, tuple[str, int]]] = {}
        for row in con.execute("SELECT book, format, name, uncompressed_size FROM data"):
            by_book.setdefault(int(row["book"]), {})[str(row["format"]).upper()] = (
                str(row["name"] or ""), int(row["uncompressed_size"] or 0))

        books: list[CalibreBook] = []
        for row in con.execute(_BOOKS_QUERY):
            book_id = int(row["id"])
            book_dir = str(row["path"] or "")
            formats = by_book.get(book_id, {})
            chosen, file_path, size = _choose_format(formats, root, book_dir)

            cover = None
            if row["has_cover"]:
                found = _safe_join(root, f"{book_dir}/{COVER_NAME}")
                if found is not None and found.is_file():
                    cover = str(found)

            # Every bool column answers for every book: absent means false, and
            # the picker must be able to tell "not read" from "no such column".
            values = dict(custom_values.get(book_id, {}))
            for label in bool_labels:
                values.setdefault(label, False)

            books.append(CalibreBook(
                id=book_id,
                title=str(row["title"] or "").strip(),
                authors=str(row["authors"] or "").replace("|", ","),
                series=str(row["series"] or ""),
                series_index=(float(row["series_index"])
                              if row["series_index"] is not None and row["series"] else None),
                language=str(row["lang"] or ""),
                tags=_split_tags(row["tags"]),
                publisher=str(row["publisher"] or ""),
                # Sent AS CALIBRE STORES IT, sentinel included. Two books on the
                # reference library carry Calibre's unknown-date marker (year
                # 0101); hiding it is the frontend's job, because "no year" is a
                # rendering decision and a backend that silently blanked the
                # field would leave nothing to explain the gap with.
                pubdate=str(row["pubdate"] or "")[:10],
                added=str(row["timestamp"] or "")[:10],
                formats=tuple(sorted(formats)),
                chosen_format=chosen,
                file_path=file_path,
                size=size,
                cover_path=cover,
                comments=(str(row["comments"]) if row["comments"] else None),
                custom=values,
            ))
    finally:
        con.close()
    logger.info("calibre: read %d books from %s (%d custom column(s))",
                len(books), root, len(columns))
    return books, columns


# ── "you already translated this" ────────────────────────────────────────────

def _norm_title(value: str) -> str:
    return _NON_ALNUM_RE.sub("", _ARTICLE_RE.sub(" ", (value or "").lower()))


def _surname(value: str) -> str:
    """The first author's last word, normalised. `"King| Stephen"` included —
    Calibre stores a multi-author field with `|` separators and a sort form with
    a comma, and both reach this."""
    first = re.split(r"[,&|]", (value or "").replace("|", ","))[0].split()
    return _norm_title(first[-1]) if first else ""


def translated_books() -> list[dict]:
    """What Libyx has of its own: `epub_id`, title and author from each meta.json.

    Read on demand rather than cached. A mirror of the user's library that can
    go stale is a liability with no upside, and 113 small JSON reads cost less
    than the query that produced the rows they are being matched against.
    """
    out: list[dict] = []
    try:
        entries = sorted(Path(work_dir()).iterdir())
    except OSError:
        return out
    for entry in entries:
        meta = entry / "meta.json"
        if not meta.is_file():
            continue
        try:
            loaded = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(loaded, dict) and loaded.get("epub_id"):
            out.append({"epub_id": str(loaded["epub_id"]),
                        "title": str(loaded.get("title") or ""),
                        "author": str(loaded.get("author") or "")})
    return out


def mark_translated(books: list[CalibreBook],
                    mine: list[dict] | None = None) -> list[CalibreBook]:
    """Set `translations_count` on the rows that look like books Libyx has.

    **Prefix, not equality, and not substring — the rule is measured.** Against
    the Libyx books and the Calibre rows, counting a match whose author surname
    disagrees as wrong:

        titles equal after normalising          41 matched,  0 wrong
        the Libyx title is a PREFIX of theirs   46 matched,  0 wrong
        substring in either direction           60 matched,  7 wrong

    Subtitles are why equality under-reports: Libyx records "The River of Salt"
    and Calibre has "The River of Salt: A Tale of Obsession in the
    Amazon". Substring over-reports because normalising strips a title until it
    sits inside an unrelated one — "Grey Pill: How I Witnessed…" matched a book
    called "Poison".

    **A COUNT, not an id, and the difference is measured too.** Exact-first-then-
    prefix matches 55 Libyx books, and they land on only 38 distinct Calibre
    rows: seven rows are hit more than once, because the same source book has
    been translated several times (one of them six). An id would have to pick
    one of the six arbitrarily. The count is the honest answer, and it is what
    lets the pane say "you have 6 translations of this" instead of "done".

    Still a HINT. Nothing refuses a book because it carries one.
    """
    rows = translated_books() if mine is None else mine
    if not rows:
        return books

    prepared = [(_norm_title(r.get("title", "")), _surname(r.get("author", "")),
                 r.get("epub_id", "")) for r in rows]
    prepared = [p for p in prepared if p[0]]

    out: list[CalibreBook] = []
    for book in books:
        their_title = _norm_title(book.title)
        their_surname = _surname(book.authors)
        count = 0
        for mine_title, mine_surname, _epub_id in prepared:
            if mine_title == their_title:
                count += 1
                continue
            if (len(mine_title) >= MIN_PREFIX_CHARS
                    and their_title.startswith(mine_title)
                    and (not mine_surname or not their_surname
                         or mine_surname == their_surname)):
                count += 1
        out.append(book if not count
                   else CalibreBook(**{**asdict(book),
                                       "formats": book.formats,
                                       "tags": book.tags,
                                       "translations_count": count}))
    return out


# ── the one call the UI makes ────────────────────────────────────────────────

def library_payload(library_path: str | Path | None = None) -> dict:
    """Everything the picker needs, in one reply.

    `library_path` None means "the one Calibre has open". A payload rather than
    a bare list because the picker also has to draw the library switcher and say
    something sensible when there is no Calibre at all — and three calls for one
    sheet would be three chances for them to disagree.
    """
    libraries = known_libraries()
    if library_path is None:
        usable = [lib for lib in libraries if lib.exists]
        if not usable:
            reason = "no_calibre" if config_dir() is None else "no_library"
            return {"ok": False, "refused": True, "reason": reason,
                    "libraries": [asdict(lib) for lib in libraries], "books": []}
        library_path = usable[0].path

    chosen = str(library_path)
    try:
        books, columns = read_library(chosen)
        books = mark_translated(books)
    except CalibreError as exc:
        return {"ok": False, "refused": True, "reason": exc.reason, "error": str(exc),
                "library": chosen, "libraries": [asdict(lib) for lib in libraries],
                "books": []}

    openable = sum(1 for b in books if b.file_path)
    return {
        "ok": True,
        "library": chosen,
        "libraries": [asdict(lib) for lib in libraries],
        "books": [b.as_payload() for b in books],
        #: What the picker may build facets and sorts out of. Empty is a normal
        #: answer — most libraries have no custom columns at all, and the UI has
        #: to degrade to no read toggle and no length sort rather than assume.
        "custom_columns": [asdict(c) for c in columns],
        "count": len(books),
        "openable": openable,
        "unsupported": len(books) - openable,
    }
