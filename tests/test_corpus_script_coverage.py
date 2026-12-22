"""The required writing systems, and the two places that must not drift apart.

`scripts/corpus.py:REQUIRED_SYSTEMS` names what a backend measurement has to
have seen; `scripts/diag/rtl_e2e_all.py` runs the matrix that sees it. Those
are two lists of the same thing in two files, which is the shape that already
cost this project a release-visible defect once (D-583, the i18n fallback), so
they are pinned to each other here rather than kept in step by hand.

Nothing in this file reads the corpus. It cannot: the shelf is one developer's
and CI has none. What it can do is keep the *demand* honest — a required set
that quietly shrinks to what the corpus happens to hold would restore exactly
the blind spot `docs/NONLATIN_BACKEND_INVESTIGATION.md` was written about.

`script_of` is exercised on synthesised text, which is enough: it is a
codepoint classifier, and a Han character is a Han character whether it arrived
from a real book or from this file.
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import corpus  # noqa: E402


# ── the demand ──────────────────────────────────────────────────────────────

def test_required_systems_cover_every_script_the_rtl_matrix_runs():
    """Every language the real-book matrix tests has a required system.

    The mapping is spelled out rather than derived. `rtl_e2e_all.py` asks for
    books by `dc:language` and this module classifies by codepoint, so the two
    vocabularies genuinely differ — `ja` is `kana`, `zh` is `han` — and a
    derivation would only hide that.
    """
    source = (REPO / "scripts/diag/rtl_e2e_all.py").read_text(encoding="utf-8")
    hit = re.search(r"_BY_LANG\s*=\s*\{[^}]*?for tag in \(([^)]*)\)", source, re.S)
    assert hit, "rtl_e2e_all.py no longer builds _BY_LANG from a tag tuple"
    tags = set(re.findall(r"[\"']([a-z-]+)[\"']", hit.group(1)))

    expected = {"ar": "arabic", "he": "hebrew", "zh": "han",
                "ja": "kana", "ko": "hangul", "vi": "latin-vi"}
    assert tags == set(expected), (
        f"the RTL matrix now runs {sorted(tags)}; update `expected` here and "
        f"`corpus.REQUIRED_SYSTEMS` together, or the coverage gate stops "
        f"demanding what the matrix tests")

    for tag, system in expected.items():
        assert system in corpus.REQUIRED_SYSTEMS, (
            f"rtl_e2e_all.py tests {tag!r} but REQUIRED_SYSTEMS does not "
            f"demand {system!r}, so a corpus without it passes the gate")


def test_required_systems_is_not_empty_and_names_no_duplicates():
    assert corpus.REQUIRED_SYSTEMS, "an empty demand is not a gate"
    assert len(set(corpus.REQUIRED_SYSTEMS)) == len(corpus.REQUIRED_SYSTEMS)


def test_every_required_system_except_vietnamese_is_a_classifier_output():
    """A demand the classifier can never satisfy would fail forever."""
    known = {name for name, _ in corpus._RANGES} | {"latin", "unknown"}
    for system in corpus.REQUIRED_SYSTEMS:
        if system == "latin-vi":
            continue  # keyed off dc:language, by documented exception
        assert system in known, (
            f"REQUIRED_SYSTEMS demands {system!r}, which `script_of` never "
            f"returns; the gate could not be satisfied by any corpus")


# ── the classifier ──────────────────────────────────────────────────────────

def _book(tmp_path: Path, body: str, *, name: str = "b.epub") -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("OEBPS/c1.xhtml",
                   '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
                   + body + "</p></body></html>")
    return path


@pytest.mark.parametrize("system, body", [
    ("han",        "第一章 這是一本書 " * 40),
    ("kana",       "第一章 これは本です " * 40),
    ("hangul",     "제1장 이것은 책입니다 " * 40),
    ("arabic",     "الفصل الأول هذا كتاب " * 40),
    ("hebrew",     "פרק ראשון זה ספר " * 40),
    ("cyrillic",   "Глава первая это книга " * 40),
    ("greek",      "Κεφάλαιο πρώτο αυτό είναι ένα βιβλίο " * 40),
    ("latin",      "Chapter one this is a book " * 40),
])
def test_script_of_reads_the_text(tmp_path, system, body):
    assert corpus.script_of(_book(tmp_path, body)) == system


def test_kana_wins_over_han_at_a_realistic_prose_ratio(tmp_path):
    """The discrimination the whole classifier turns on.

    A Japanese book is roughly half kana and half Han; only the kana tell it
    apart from a Chinese one. Deciding by weight alone would file every
    Japanese book under `han` and report Japanese as uncovered while a shelf
    full of it sat there.
    """
    body = ("漢字" * 40 + "のですかがそしてまた" * 8) * 4
    assert corpus.script_of(_book(tmp_path, body)) == "kana"


def test_a_stray_glyph_is_not_coverage(tmp_path):
    """Regression: the first classifier called an English book Japanese.

    `The Worried Generation` (`dc:language=en-us`) quotes a few kana, and at
    "any occurrence at all" that made the sorted shelf report one Japanese
    book. The gate would then have passed on a corpus with no Japanese in it —
    a false claim of coverage, which is the failure that matters.
    """
    body = "Chapter one this is an English book about many things " * 60 + "のです"
    assert corpus.script_of(_book(tmp_path, body)) == "latin"


def test_the_sample_is_taken_from_the_middle_not_the_front(tmp_path):
    """Front matter is a cover and a title page, and often has no words.

    Sampling from the front returned `unknown` for 56 of 1 003 books that
    plainly have text. The classifier must reach the prose.
    """
    path = tmp_path / "front-matter.epub"
    with zipfile.ZipFile(path, "w") as z:
        for i in range(6):  # cover, title, copyright, dedication… no letters
            z.writestr(f"OEBPS/{i:03}front.xhtml",
                       '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                       '<img src="cover.jpg"/><p>— 1 —</p></body></html>')
        for i in range(6, 14):
            z.writestr(f"OEBPS/{i:03}chapter.xhtml",
                       '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
                       + "這是一本很好的書 " * 30 + "</p></body></html>")
    assert corpus.script_of(path) == "han"


def test_markup_is_stripped_before_counting(tmp_path):
    """XHTML is mostly ASCII tag names whatever language it holds.

    Without stripping, a short non-Latin chapter is Latin by weight — the
    failure would be silent and would understate coverage.
    """
    body = "".join(f'<span class="paragraph-style-override">{c}</span>'
                   for c in "這是一本很好的書" * 8)
    assert corpus.script_of(_book(tmp_path, body)) == "han"


def _opf_book(tmp_path: Path, docs: list[tuple[str, str]], *,
              ext: str = ".xhtml", name: str = "m.epub") -> Path:
    """A book whose chapters are found through the OPF manifest and spine."""
    path = tmp_path / name
    items = "".join(
        f'<item id="i{i}" href="{doc}{ext}" media-type="application/xhtml+xml"/>'
        for i, (doc, _) in enumerate(docs))
    refs = "".join(f'<itemref idref="i{i}"/>' for i in range(len(docs)))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("OPS/content.opf",
                   '<package xmlns="http://www.idpf.org/2007/opf">'
                   f"<manifest>{items}</manifest><spine>{refs}</spine></package>")
        for doc, body in docs:
            z.writestr(f"OPS/{doc}{ext}",
                       '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
                       + body + "</p></body></html>")
    return path


def test_chapters_are_found_through_the_manifest_not_the_extension(tmp_path):
    """Regression: 56 of 1 003 books name their chapters `.xml`.

    Feedbooks editions have a perfectly correct manifest and content documents
    called `main0.xml`, `main1.xml`… An extension guess sees none of them and
    the book comes back `unknown` — coverage understated rather than
    overstated, but still a wrong answer about a book that plainly has text.
    """
    book = _opf_book(tmp_path, [(f"main{i}", "這是一本很好的書 " * 30)
                                for i in range(10)], ext=".xml")
    assert corpus.script_of(book) == "han"


def test_the_middle_is_the_middle_of_the_SPINE_not_of_the_zip(tmp_path):
    """A zip's entry order is arbitrary, so a zip-order middle is nothing.

    Here the spine's middle is Arabic while the zip order's middle is Latin —
    the archive is written back-to-front on purpose. Only a reader that
    resolves the spine gets the right answer.
    """
    docs = [(f"{i:02}", ("النص العربي هنا " * 30) if 4 <= i <= 7
                        else ("latin filler text here " * 30))
            for i in range(12)]
    path = tmp_path / "reversed.epub"
    items = "".join(
        f'<item id="i{i}" href="{d}.xhtml" media-type="application/xhtml+xml"/>'
        for i, (d, _) in enumerate(docs))
    refs = "".join(f'<itemref idref="i{i}"/>' for i in range(len(docs)))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("OPS/content.opf",
                   '<package xmlns="http://www.idpf.org/2007/opf">'
                   f"<manifest>{items}</manifest><spine>{refs}</spine></package>")
        for d, body in reversed(docs):  # zip order is the reverse of the spine
            z.writestr(f"OPS/{d}.xhtml",
                       '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
                       + body + "</p></body></html>")
    assert corpus.script_of(path, sample_docs=4) == "arabic"


def test_a_book_with_no_opf_still_falls_back_to_the_extension(tmp_path):
    """The fallback is the only thing left when there is no readable manifest."""
    assert corpus.script_of(_book(tmp_path, "这是一本很好的书 " * 40)) == "han"


def test_an_unopenable_book_is_unknown_not_a_crash(tmp_path):
    bad = tmp_path / "torn.epub"
    bad.write_bytes(b"not a zip")
    assert corpus.script_of(bad) == "unknown"


def test_a_book_with_no_letters_is_unknown(tmp_path):
    assert corpus.script_of(_book(tmp_path, "12345 —— 67890 ...")) == "unknown"


def test_the_census_counts_only_books_under_the_current_roots(tmp_path, monkeypatch):
    """Regression: both indexes are caches that outlive one `LIBYX_CORPUS`.

    Unfiltered, the census read a Vietnamese book out of a previous shelf's
    cache entry and reported Vietnamese as covered while pointed at a shelf
    that held none — coverage claimed for a book the run could not open.
    """
    here, gone = tmp_path / "here.epub", tmp_path / "elsewhere.epub"
    for p in (here, gone):
        p.write_bytes(b"")
    monkeypatch.setattr(corpus, "epubs", lambda *a, **k: [here])
    monkeypatch.setattr(corpus, "_script_index",
                        lambda: {str(here): "latin", str(gone): "arabic"})
    monkeypatch.setattr(corpus, "_language_index",
                        lambda: {str(here): "en", str(gone): "vi"})

    census = corpus.script_census()
    assert census == {"latin": 1}, (
        "a book outside the current corpus was counted as coverage")
    assert "arabic" in corpus.missing_systems()
    assert "latin-vi" in corpus.missing_systems()


def test_mislabelled_ignores_books_outside_the_current_roots(tmp_path, monkeypatch):
    here, gone = tmp_path / "here.epub", tmp_path / "elsewhere.epub"
    for p in (here, gone):
        p.write_bytes(b"")
    monkeypatch.setattr(corpus, "epubs", lambda *a, **k: [here])
    monkeypatch.setattr(corpus, "_script_index",
                        lambda: {str(here): "latin", str(gone): "latin"})
    monkeypatch.setattr(corpus, "_language_index",
                        lambda: {str(here): "en", str(gone): "ru"})
    assert corpus.mislabelled() == []


def test_mislabelled_names_a_book_whose_tag_the_text_contradicts(tmp_path, monkeypatch):
    """The real one: a shelf's only `ru` book holds 0 Cyrillic characters."""
    book = tmp_path / "Calypso.epub"
    book.write_bytes(b"")
    monkeypatch.setattr(corpus, "epubs", lambda *a, **k: [book])
    monkeypatch.setattr(corpus, "_script_index", lambda: {str(book): "latin"})
    monkeypatch.setattr(corpus, "_language_index", lambda: {str(book): "ru"})
    assert corpus.mislabelled() == [("Calypso.epub", "ru", "latin")]


def test_missing_systems_reports_what_a_census_lacks(monkeypatch):
    """The gate's verdict is a function of the census, and says which."""
    monkeypatch.setattr(corpus, "script_census",
                        lambda: {"latin": 900, "han": 1})
    missing = corpus.missing_systems()
    assert "han" not in missing
    assert set(missing) == {"kana", "hangul", "arabic", "hebrew", "latin-vi"}


def test_a_complete_census_leaves_nothing_missing(monkeypatch):
    monkeypatch.setattr(corpus, "script_census",
                        lambda: {s: 1 for s in corpus.REQUIRED_SYSTEMS})
    assert corpus.missing_systems() == []
