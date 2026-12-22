"""Reading a Calibre library — read-only, and refusing legibly when it cannot.

Everything here runs against a library this file BUILDS in a temp dir. No test
touches a real Calibre installation: the reference measurements in
`docs/CALIBRE_LIBRARY_INVESTIGATION.md` were made by hand against one, and a
suite that needed Calibre installed would be a suite that only runs on one
machine.

What these pin:

  1. **Read-only is enforced by SQLite, not by discipline.** A future refactor
     that opens the user's library read-write fails here rather than in the
     field.
  2. **The format preference**, including the two measured facts behind it —
     KEPUB is readable, MOBI/AZW3 are not, and a book with only the latter is
     reported as unopenable rather than dropped from the list.
  3. **A row whose file is gone is a row, not a crash.** Two of 460 on the
     reference library are exactly this.
  4. **Path traversal is refused**, on a `books.path` no real Calibre would
     write but any file on disk could contain.
  5. **The four refusals are refusals** — no Calibre, a moved library, a file
     that is not a database, a schema from the future — each with its own stable
     `reason` code.
  6. **The "already translated" rule is prefix, not substring** (D-513): the
     three arms measured in the report, as three assertions.
  7. **Custom columns are DISCOVERED**, only int/bool are taken, and a bool
     answers for every book — Calibre writes a row only when the box is ticked,
     so "not read" and "no such column" would otherwise look identical.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.calibre_library import (  # noqa: E402
    CalibreBook,
    CalibreError,
    MAX_SCHEMA_VERSION,
    config_dir,
    known_libraries,
    library_payload,
    mark_translated,
    read_library,
)

#: The subset of Calibre's schema this module reads. Deliberately hand-written
#: rather than copied wholesale: if a query starts needing a column that is not
#: here, the test fails and the dependency becomes visible.
SCHEMA = """
CREATE TABLE books (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'Unknown',
    sort TEXT,
    timestamp TIMESTAMP,
    pubdate TIMESTAMP,
    series_index REAL NOT NULL DEFAULT 1.0,
    author_sort TEXT,
    path TEXT NOT NULL DEFAULT '',
    has_cover BOOL DEFAULT 0
);
CREATE TABLE authors (id INTEGER PRIMARY KEY, name TEXT NOT NULL, sort TEXT);
CREATE TABLE books_authors_link (id INTEGER PRIMARY KEY, book INTEGER, author INTEGER);
CREATE TABLE series (id INTEGER PRIMARY KEY, name TEXT NOT NULL, sort TEXT);
CREATE TABLE books_series_link (id INTEGER PRIMARY KEY, book INTEGER, series INTEGER);
CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE books_tags_link (id INTEGER PRIMARY KEY, book INTEGER, tag INTEGER);
CREATE TABLE languages (id INTEGER PRIMARY KEY, lang_code TEXT NOT NULL);
CREATE TABLE books_languages_link (id INTEGER PRIMARY KEY, book INTEGER, lang_code INTEGER);
CREATE TABLE publishers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE books_publishers_link (id INTEGER PRIMARY KEY, book INTEGER, publisher INTEGER);
CREATE TABLE data (
    id INTEGER PRIMARY KEY, book INTEGER NOT NULL, format TEXT NOT NULL,
    uncompressed_size INTEGER NOT NULL, name TEXT NOT NULL
);
CREATE TABLE comments (id INTEGER PRIMARY KEY, book INTEGER NOT NULL, text TEXT NOT NULL);
CREATE TABLE custom_columns (
    id INTEGER PRIMARY KEY, label TEXT NOT NULL, name TEXT NOT NULL,
    datatype TEXT NOT NULL, is_multiple BOOL DEFAULT 0, normalized BOOL DEFAULT 0
);
"""


def build_library(root: Path, books, *, schema_version: int = 26,
                  custom=()) -> Path:
    """A Calibre library on disk: the index, the folders, and the files.

    `books` is a list of dicts:
        {"id", "title", "author", "path", "formats": {"EPUB": "file stem"},
         "series", "series_index", "lang", "tags", "cover": bool,
         "write_files": bool}
    """
    root.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(root / "metadata.db")
    con.executescript(SCHEMA)
    con.execute(f"PRAGMA user_version = {schema_version}")

    # `custom` is a list of dicts:
    #   {"id", "label", "name", "datatype", "is_multiple", "values": {book: val},
    #    "no_table": bool}
    for col in custom:
        con.execute("INSERT INTO custom_columns (id, label, name, datatype,"
                    " is_multiple) VALUES (?,?,?,?,?)",
                    (col["id"], col["label"], col["name"], col["datatype"],
                     int(col.get("is_multiple", 0))))
        if col.get("no_table"):
            continue
        con.execute(f"CREATE TABLE custom_column_{col['id']}"
                    " (id INTEGER PRIMARY KEY, book INTEGER, value)")
        for n2, (book_id, value) in enumerate(col.get("values", {}).items(), start=1):
            con.execute(f"INSERT INTO custom_column_{col['id']} (id, book, value)"
                        " VALUES (?,?,?)", (n2, book_id, value))

    for n, book in enumerate(books, start=1):
        con.execute(
            "INSERT INTO books (id, title, sort, timestamp, pubdate, series_index,"
            " author_sort, path, has_cover) VALUES (?,?,?,?,?,?,?,?,?)",
            (book["id"], book["title"], book["title"], "2025-01-01 00:00:00+00:00",
             "2001-03-23 08:00:00+00:00", book.get("series_index", 1.0),
             book.get("author", ""), book["path"], int(book.get("cover", False))))
        con.execute("INSERT INTO authors (id, name, sort) VALUES (?,?,?)",
                    (n, book.get("author", "Nobody"), book.get("author", "Nobody")))
        con.execute("INSERT INTO books_authors_link (book, author) VALUES (?,?)",
                    (book["id"], n))
        con.execute("INSERT INTO languages (id, lang_code) VALUES (?,?)",
                    (n, book.get("lang", "eng")))
        con.execute("INSERT INTO books_languages_link (book, lang_code) VALUES (?,?)",
                    (book["id"], n))
        if book.get("series"):
            con.execute("INSERT INTO series (id, name, sort) VALUES (?,?,?)",
                        (n, book["series"], book["series"]))
            con.execute("INSERT INTO books_series_link (book, series) VALUES (?,?)",
                        (book["id"], n))
        for fmt, stem in book.get("formats", {}).items():
            con.execute("INSERT INTO data (book, format, uncompressed_size, name)"
                        " VALUES (?,?,?,?)", (book["id"], fmt, 1234, stem))
        for tag_n, tag in enumerate(book.get("tags", []), start=1):
            tag_id = book["id"] * 100 + tag_n
            con.execute("INSERT INTO tags (id, name) VALUES (?,?)", (tag_id, tag))
            con.execute("INSERT INTO books_tags_link (book, tag) VALUES (?,?)",
                        (book["id"], tag_id))
        if book.get("blurb"):
            con.execute("INSERT INTO comments (book, text) VALUES (?,?)",
                        (book["id"], book["blurb"]))

        folder = root / book["path"]
        folder.mkdir(parents=True, exist_ok=True)
        if book.get("write_files", True):
            for fmt, stem in book.get("formats", {}).items():
                (folder / f"{stem}.{fmt.lower()}").write_bytes(b"PK\x03\x04not-really")
        if book.get("cover"):
            (folder / "cover.jpg").write_bytes(b"\xff\xd8\xff\xe0not-really")

    con.commit()
    con.close()
    return root


#: Mirrors the reference library's three columns, including the two shapes that
#: must be SKIPPED — a text column and an `is_multiple` one.
CUSTOM = (
    {"id": 1, "label": "pages", "name": "Pages", "datatype": "int",
     "values": {1: 462, 2: 24, 3: 3163, 5: 300}},
    {"id": 2, "label": "läst", "name": "Läst", "datatype": "bool",
     "values": {1: 1, 3: 1}},
    {"id": 4, "label": "mood", "name": "Mood", "datatype": "text",
     "values": {1: "bleak"}},
    {"id": 5, "label": "shelves", "name": "Shelves", "datatype": "text",
     "is_multiple": 1, "values": {1: "a"}},
)


@pytest.fixture()
def library(tmp_path) -> Path:
    return build_library(tmp_path / "Calibre Library", [
        {"id": 1, "title": "Gridbound", "author": "Nolan Ashby",
         "path": "Nolan Ashby/Gridbound (1)", "formats": {"EPUB": "Gridbound - Nolan Ashby"},
         "series": "An Agent Corvan Novel", "series_index": 1.0, "cover": True,
         "tags": ["Skönlitteratur", "Scifi"], "blurb": "<p>Agent Corvan.</p>"},
        {"id": 2, "title": "The River of Salt: A Tale of Obsession",
         "author": "G. Danvers", "path": "G. Danvers/The River of Salt (2)",
         "formats": {"EPUB": "z", "KEPUB": "z", "MOBI": "z"},
         "tags": ["Icke-Skönlitteratur", "Journalistberättande"]},
        {"id": 3, "title": "People Who Drink Moonlight", "author": "R. L. Harwood",
         "path": "R. L. Harwood/People Who Drink Moonlight (3)",
         "formats": {"MOBI": "pwdm"}, "tags": ["Icke-Skönlitteratur"]},
        {"id": 4, "title": "Gone Missing", "author": "A Writer",
         "path": "A Writer/Gone Missing (4)", "formats": {"EPUB": "gone"},
         "write_files": False},
        {"id": 5, "title": "Kobo Only", "author": "B Writer",
         "path": "B Writer/Kobo Only (5)", "formats": {"KEPUB": "kobo"}},
    ], custom=CUSTOM)


# ── reading ──────────────────────────────────────────────────────────────────

def test_it_reads_the_library(library):
    books, _cols = read_library(library)
    assert [b.title for b in books][:1] == ["Gone Missing"]   # author_sort order
    assert len(books) == 5
    grid = next(b for b in books if b.id == 1)
    assert grid.authors == "Nolan Ashby"
    assert grid.series == "An Agent Corvan Novel"
    assert grid.series_index == 1.0
    assert grid.language == "eng"
    assert grid.cover_path and Path(grid.cover_path).is_file()
    assert Path(grid.file_path).is_file()


def test_epub_wins_over_kepub_and_mobi(library):
    """The preference is EPUB, KEPUB, ORIGINAL_EPUB, PDF — and a book carrying
    all three takes the first, not the first the database happens to list."""
    book = next(b for b in read_library(library)[0] if b.id == 2)
    assert book.chosen_format == "EPUB"
    assert book.file_path.endswith("z.epub")
    assert set(book.formats) == {"EPUB", "KEPUB", "MOBI"}


def test_a_kobo_book_is_openable(library):
    """Measured on the reference disk: all ten `.kepub` files there passed the
    pile's own validation with correct chapter counts. It is an EPUB."""
    book = next(b for b in read_library(library)[0] if b.id == 5)
    assert book.chosen_format == "KEPUB"
    assert book.file_path.endswith("kobo.kepub")


def test_a_mobi_only_book_is_listed_but_not_openable(library):
    """Listed rather than hidden: 'this book is here and Libyx cannot open it'
    is an answer, and a book that vanishes from a library you know reads as a
    bug in the list."""
    book = next(b for b in read_library(library)[0] if b.id == 3)
    assert book.chosen_format == ""
    assert book.file_path is None
    assert book.formats == ("MOBI",)


def test_a_row_whose_file_is_gone_is_still_a_row(library):
    """Two of 460 on the reference library. The list must survive it."""
    book = next(b for b in read_library(library)[0] if b.id == 4)
    assert book.file_path is None
    assert book.formats == ("EPUB",)      # the database still says so


def test_the_payload_counts_what_can_be_opened(library):
    payload = library_payload(library)
    assert payload["ok"] is True
    assert payload["count"] == 5
    assert payload["openable"] == 3       # 1, 2, 5
    assert payload["unsupported"] == 2    # 3 (mobi only), 4 (file gone)


# ── refusing ─────────────────────────────────────────────────────────────────

def test_read_only_is_enforced_by_sqlite(library, monkeypatch):
    """The guard rail this whole module rests on. If a refactor opens the user's
    library read-write, this fails — in CI, not in someone's library."""
    import app.calibre_library as mod
    con = mod._connect(Path(library) / "metadata.db")
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("INSERT INTO tags (name) VALUES ('libyx')")
    finally:
        con.close()


def test_a_folder_without_a_database_is_refused(tmp_path):
    with pytest.raises(CalibreError) as exc:
        read_library(tmp_path / "not a library")
    assert exc.value.reason == "no_library"


def test_a_file_that_is_not_a_database_is_refused(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    (root / "metadata.db").write_bytes(b"this is not a database")
    with pytest.raises(CalibreError) as exc:
        read_library(root)
    assert exc.value.reason == "not_a_database"


def test_a_sqlite_file_that_is_not_calibre_is_refused(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    con = sqlite3.connect(root / "metadata.db")
    con.execute("CREATE TABLE something (x)")
    con.commit()
    con.close()
    with pytest.raises(CalibreError) as exc:
        read_library(root)
    assert exc.value.reason == "not_a_database"


def test_a_schema_from_the_future_is_refused_loudly(tmp_path):
    """Refusing beats reading a schema we have never seen and reporting
    nonsense. The ceiling is generous — a bump is far more likely to add tables
    than to move `books.path`."""
    root = build_library(tmp_path / "lib", [
        {"id": 1, "title": "T", "author": "A", "path": "A/T (1)",
         "formats": {"EPUB": "t"}}],
        schema_version=MAX_SCHEMA_VERSION + 1)
    with pytest.raises(CalibreError) as exc:
        read_library(root)
    assert exc.value.reason == "schema_too_new"


def test_the_payload_refuses_without_crashing(tmp_path):
    payload = library_payload(tmp_path / "nowhere")
    assert payload["ok"] is False
    assert payload["refused"] is True
    assert payload["reason"] == "no_library"
    assert payload["books"] == []


def test_no_calibre_at_all_is_not_an_error(tmp_path, monkeypatch):
    """Someone without Calibre should not meet a traceback, and the frontend
    should not draw a door into nothing."""
    monkeypatch.setenv("CALIBRE_CONFIG_DIRECTORY", str(tmp_path / "absent"))
    assert config_dir() is None
    assert known_libraries() == []
    payload = library_payload(None)
    assert payload["ok"] is False
    assert payload["reason"] == "no_calibre"


def test_preferences_name_the_library(tmp_path, monkeypatch):
    """Both files, and the trap: `global.py.json` also carries a `database_path`
    that on the reference machine points at a file which does not exist."""
    conf = tmp_path / "calibre"
    conf.mkdir()
    lib = build_library(tmp_path / "Books", [
        {"id": 1, "title": "T", "author": "A", "path": "A/T (1)",
         "formats": {"EPUB": "t"}}])
    other = build_library(tmp_path / "Other", [])
    # json.dumps, not %-formatting: a Windows path is full of backslashes,
    # and every one of them is an escape sequence inside a JSON string.
    (conf / "global.py.json").write_text(json.dumps(
        {"library_path": str(lib),
         "database_path": str(tmp_path / "does-not-exist.db")}), encoding="utf-8")
    (conf / "gui.json").write_text(json.dumps(
        {"library_usage_stats": {str(lib): 156, str(other): 3}}), encoding="utf-8")
    monkeypatch.setenv("CALIBRE_CONFIG_DIRECTORY", str(conf))

    refs = known_libraries()
    assert [r.path for r in refs] == [str(lib), str(other)]
    assert refs[0].is_current is True and refs[0].uses == 156
    assert all(r.exists for r in refs)

    payload = library_payload(None)
    assert payload["ok"] is True
    assert payload["library"] == str(lib)


# ── path safety ──────────────────────────────────────────────────────────────

def test_a_path_that_escapes_the_library_is_refused(tmp_path):
    """No real Calibre writes such a row — across every row of the reference library
    there is not one absolute path, `..` segment or backslash. It is still a
    string read off disk."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.epub").write_bytes(b"PK\x03\x04")
    root = build_library(tmp_path / "lib", [
        {"id": 1, "title": "Escape", "author": "A", "path": "../outside",
         "formats": {"EPUB": "secret"}, "write_files": False}])

    book = read_library(root)[0][0]
    assert book.file_path is None, "a path outside the library must not resolve"


# ── the already-translated hint ──────────────────────────────────────────────

def book(title: str, author: str = "A Writer") -> CalibreBook:
    return CalibreBook(id=1, title=title, authors=author)


def test_an_exact_title_matches():
    marked = mark_translated([book("Gridbound")],
                             [{"epub_id": "abc", "title": "Gridbound",
                               "author": "Nolan Ashby"}])
    assert marked[0].translations_count == 1


def test_a_subtitle_still_matches():
    """Why prefix and not equality. Measured: equality matched 41 of 113 Libyx
    books, prefix matched 46, and neither produced a match whose author
    disagreed."""
    marked = mark_translated(
        [book("The River of Salt: A Tale of Obsession", "G. Danvers")],
        [{"epub_id": "abc", "title": "The River of Salt", "author": "G. Danvers"}])
    assert marked[0].translations_count == 1


def test_a_substring_does_not_match():
    """Why not substring. It found 14 more and bought 7 wrong ones, because
    normalising strips a title until it sits inside an unrelated one — the
    measured specimen matched a book about the far right to one called
    'Poison'."""
    marked = mark_translated([book("Poison", "Someone Else")],
                             [{"epub_id": "abc",
                               "title": "Grey Pill: How I Watched the Furthest Fringes",
                               "author": "Elle Reese"}])
    assert marked[0].translations_count == 0


def test_a_short_title_never_matches_by_prefix():
    """'Ash' would otherwise mark every book whose title starts with it."""
    marked = mark_translated([book("Ashes of the Long Year")],
                             [{"epub_id": "abc", "title": "Ash", "author": "A Writer"}])
    assert marked[0].translations_count == 0


def test_nothing_translated_leaves_every_row_alone():
    marked = mark_translated([book("Gridbound")], [])
    assert marked[0].translations_count == 0
    assert marked[0].title == "Gridbound"


# ── tags, blurbs, custom columns ─────────────────────────────────────────────

def test_tags_come_back_as_a_list(library):
    """An array, not a comma-joined string: the picker facets on these, and a
    string it had just joined would have to be split again to be useful."""
    book = next(b for b in read_library(library)[0] if b.id == 1)
    assert book.tags == ("Skönlitteratur", "Scifi")
    assert book.as_payload()["tags"] == ["Skönlitteratur", "Scifi"]


def test_a_book_with_no_tags_has_an_empty_list(library):
    book = next(b for b in read_library(library)[0] if b.id == 4)
    assert book.tags == ()


def test_the_blurb_comes_through_unsanitised(library):
    """Raw HTML on purpose. The frontend has to sanitise before injecting it
    anyway, and doing it here as well would be two allowlists to keep in step."""
    book = next(b for b in read_library(library)[0] if b.id == 1)
    assert book.comments == "<p>Agent Corvan.</p>"
    assert next(b for b in read_library(library)[0] if b.id == 4).comments is None


def test_custom_columns_are_discovered_not_assumed(library):
    _books, columns = read_library(library)
    assert [(c.label, c.datatype) for c in columns] == [("pages", "int"),
                                                        ("läst", "bool")]
    # The user's own display name survives verbatim — it is rendered, never
    # translated.
    assert [c.name for c in columns] == ["Pages", "Läst"]


def test_text_and_is_multiple_columns_are_skipped(library):
    """Out of scope by decision, not by accident: a text facet has no measured
    shape behind it, and `is_multiple` stores values through a link table this
    reader deliberately does not open."""
    _books, columns = read_library(library)
    labels = {c.label for c in columns}
    assert "mood" not in labels        # text
    assert "shelves" not in labels     # is_multiple


def test_an_int_column_carries_its_value(library):
    books = {b.id: b for b in read_library(library)[0]}
    assert books[1].custom["pages"] == 462
    assert books[2].custom["pages"] == 24
    assert books[3].custom["pages"] == 3163


def test_an_int_column_is_absent_rather_than_zero(library):
    """Book 4 has no `pages` row. Zero would sort as "the shortest book in the
    library", which is a different and wrong claim."""
    book = next(b for b in read_library(library)[0] if b.id == 4)
    assert "pages" not in book.custom


def test_a_bool_column_answers_for_every_book(library):
    """The measured trap: Calibre writes a row only when the box is ticked —
    114 rows on the reference library, all of them true. Read raw, the other
    334 books would be indistinguishable from "this library has no such
    column"."""
    books = {b.id: b for b in read_library(library)[0]}
    assert books[1].custom["läst"] is True
    assert books[3].custom["läst"] is True
    for book_id in (2, 4, 5):
        assert books[book_id].custom["läst"] is False, book_id


def test_a_library_with_no_custom_columns_says_so(tmp_path):
    root = build_library(tmp_path / "plain", [
        {"id": 1, "title": "T", "author": "A", "path": "A/T (1)",
         "formats": {"EPUB": "t"}}])
    books, columns = read_library(root)
    assert columns == []
    assert books[0].custom == {}


def test_a_declared_column_with_no_table_is_skipped(tmp_path):
    """Skip the column, not the library: one broken row must not cost the user
    every book."""
    root = build_library(tmp_path / "broken", [
        {"id": 1, "title": "T", "author": "A", "path": "A/T (1)",
         "formats": {"EPUB": "t"}}],
        custom=({"id": 9, "label": "ghost", "name": "Ghost", "datatype": "int",
                 "no_table": True},))
    books, columns = read_library(root)
    assert columns == []
    assert books[0].custom == {}


def test_the_payload_carries_the_columns(library):
    payload = library_payload(library)
    assert [c["label"] for c in payload["custom_columns"]] == ["pages", "läst"]
    assert payload["custom_columns"][0]["datatype"] == "int"


# ── translations_count ───────────────────────────────────────────────────────

def test_several_translations_are_counted(library):
    """Measured on the real library: 55 Libyx books land on 38 Calibre rows,
    one row carrying six. An id would have had to pick one of the six."""
    marked = mark_translated(
        [CalibreBook(id=1, title="Undivided Hours", authors="Cal Newbury")],
        [{"epub_id": "a", "title": "Undivided Hours", "author": "Cal Newbury"},
         {"epub_id": "b", "title": "Undivided Hours", "author": "Cal Newbury"},
         {"epub_id": "c", "title": "Undivided Hours", "author": "Cal Newbury"}])
    assert marked[0].translations_count == 3


def test_counting_survives_the_round_trip(library):
    """`mark_translated` rebuilds the dataclass; the tuple fields must not
    degrade into lists on the way through `asdict`."""
    marked = mark_translated(
        [CalibreBook(id=1, title="Gridbound", authors="Nolan Ashby",
                     tags=("Skönlitteratur", "Scifi"), formats=("EPUB",))],
        [{"epub_id": "a", "title": "Gridbound", "author": "Nolan Ashby"}])
    assert marked[0].tags == ("Skönlitteratur", "Scifi")
    assert marked[0].formats == ("EPUB",)
    assert marked[0].as_payload()["tags"] == ["Skönlitteratur", "Scifi"]


# ── the publication-date sentinel ────────────────────────────────────────────

def test_the_unknown_date_sentinel_is_passed_through(tmp_path):
    """Not filtered here. Two books on the reference library carry Calibre's
    year-0101 marker, and whether to show a year is a rendering decision — a
    backend that blanked the field would leave the frontend nothing to explain
    the gap with."""
    root = tmp_path / "dated"
    build_library(root, [
        {"id": 1, "title": "Undated", "author": "A", "path": "A/Undated (1)",
         "formats": {"EPUB": "u"}}])
    con = sqlite3.connect(root / "metadata.db")
    con.execute("UPDATE books SET pubdate = '0101-01-01 00:00:00+00:00'")
    con.commit()
    con.close()
    book = read_library(root)[0][0]
    assert book.pubdate == "0101-01-01"
