"""Binding separate article EPUBs into one book.

What these pin, in the order the prototype learned them from two real converter
outputs (`docs/EPUB_MERGE_INVESTIGATION.md`):

  1. Every source's filenames collide — `stylesheet.css`, `chapter_001.xhtml`,
     `title.xhtml`, `images/` — because a converter names its output the same
     way every time. A merge that only works on distinct names works on nothing.
  2. Relative links inside a document must still resolve afterwards. They do,
     for free, as long as each source's subtree moves as one piece.
  3. Dropping a document from the reading order is NOT enough to remove it.
     `app.epub.spine_documents_from_book` walks every document and sorts by
     spine position, so a dropped title page comes back as a chapter — the
     fault D-458 measured in 161 real books.
  4. The chapter name comes from the table of contents, not from the document's
     own first heading — `app.translatability._resolve_label` prefers it — and a
     converter's first heading is routinely a byline or a site heading.
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.epub_merge import MergeError, merge_epubs  # noqa: E402
from app.epub_backend import documents, stylesheets, images

XHTML = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE html>'
         '<html xmlns="http://www.w3.org/1999/xhtml"><head>'
         '<meta charset="UTF-8"/><title>{t}</title>'
         '<link rel="stylesheet" type="text/css" href="stylesheet.css"/>'
         '</head><body>{b}</body></html>')


def article_epub(path: Path, title: str, *, author: str = "", language: str = "en",
                 paragraphs: int = 12, title_page: bool = True,
                 image_name: str | None = "images/photo.jpg",
                 chapter_name: str = "chapter_001.xhtml",
                 epub2: bool = False, first_heading: str | None = None) -> Path:
    """One article as its own EPUB, in the shape a converter actually emits.

    Every source deliberately uses the SAME internal filenames — that collision
    is the thing worth testing.
    """
    body = "" if first_heading == "" else f"<h1>{first_heading or title}</h1>"
    if image_name:
        body += f'<p><img src="{image_name}" alt=""/></p>'
    body += "".join(f"<p>Paragraph {n} of this article, with enough words in it "
                    f"to read as real prose rather than as furniture.</p>"
                    for n in range(paragraphs))

    manifest = ['<item media-type="text/css" id="css" href="stylesheet.css"/>',
                f'<item media-type="{"application/xhtml+xml"}" id="body" '
                f'href="{chapter_name.replace(" ", "%20")}"/>']
    spine = []
    if title_page:
        manifest.append('<item media-type="application/xhtml+xml" id="titlepage" '
                        'href="title.xhtml"/>')
        spine.append('<itemref idref="titlepage"/>')
    spine.append('<itemref idref="body"/>')
    if image_name:
        manifest.append(f'<item media-type="image/jpeg" id="img" '
                        f'href="{image_name.replace(" ", "%20")}"/>')
    manifest.append('<item id="ncx" href="toc.ncx" '
                    'media-type="application/x-dtbncx+xml"/>')
    if not epub2:
        manifest.append('<item id="nav" href="nav.xhtml" '
                        'media-type="application/xhtml+xml" properties="nav"/>')

    creator = f"<dc:creator>{author}</dc:creator>" if author else ""
    opf = ('<?xml version="1.0" encoding="UTF-8"?>'
           '<package version="3.0" xmlns="http://www.idpf.org/2007/opf" '
           'unique-identifier="id">'
           '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
           '<dc:identifier id="id">urn:uuid:x</dc:identifier>'
           f'<dc:title>{title}</dc:title>{creator}'
           f'<dc:language>{language}</dc:language></metadata>'
           f'<manifest>{"".join(manifest)}</manifest>'
           f'<spine toc="ncx">{"".join(spine)}</spine></package>')

    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container version="1.0" '
                   'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles>'
                   '</container>')
        z.writestr("OEBPS/content.opf", opf)
        z.writestr("OEBPS/stylesheet.css", f"/* {title} */\np {{ margin: 0; }}\n")
        if title_page:
            z.writestr("OEBPS/title.xhtml",
                       XHTML.format(t=title, b=f"<h1>{title}</h1>"
                                               "<p>Converted for personal use.</p>"))
        z.writestr(f"OEBPS/{chapter_name}", XHTML.format(t=title, b=body))
        if image_name:
            z.writestr(f"OEBPS/{image_name}", b"\xff\xd8\xff\xe0not-a-real-jpeg")
        z.writestr("OEBPS/toc.ncx",
                   '<?xml version="1.0"?><ncx xmlns="http://www.daisy.org/z3986/'
                   '2005/ncx/" version="2005-1"><head/><docTitle><text>'
                   f'{title}</text></docTitle><navMap/></ncx>')
        if not epub2:
            z.writestr("OEBPS/nav.xhtml",
                       '<?xml version="1.0"?><!DOCTYPE html><html '
                       'xmlns="http://www.w3.org/1999/xhtml" '
                       'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>'
                       'Contents</title></head><body><nav epub:type="toc"><ol>'
                       f'<li><a href="{chapter_name.replace(" ", "%20")}">'
                       f'{title}</a></li>'
                       '</ol></nav></body></html>')
    return path


@pytest.fixture()
def two_articles(tmp_path: Path) -> list[Path]:
    return [article_epub(tmp_path / "one.epub", "The First Piece", author="A Writer"),
            article_epub(tmp_path / "two.epub", "The Second Piece")]


def merged_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        return z.namelist()


def test_two_articles_become_two_chapters(two_articles, tmp_path):
    out = tmp_path / "book.epub"
    report = merge_epubs(two_articles, out, title="A Pile")
    assert report.chapter_count == 2
    assert [s.title for s in report.sources] == ["The First Piece", "The Second Piece"]
    assert report.language == "en"


def test_the_app_reads_it_as_a_book_with_the_right_chapter_names(two_articles, tmp_path):
    """The end-to-end check: Libyx's own reader, and its own labels."""
    from app.epub import safe_read_epub, spine_documents_from_book
    from app.translatability import _chapter_label

    out = tmp_path / "book.epub"
    merge_epubs(two_articles, out, title="A Pile")
    docs, _landmarks, toc_map, _fixed = spine_documents_from_book(safe_read_epub(out))
    assert len(docs) == 2, [name for _cid, name, _c in docs]
    labels = [_chapter_label(cid, name, content, toc_map.get(name))
              for cid, name, content in docs]
    assert labels == ["The First Piece", "The Second Piece"]


def test_colliding_filenames_both_survive(two_articles, tmp_path):
    """Every converter names its output the same way; both copies must live."""
    out = tmp_path / "book.epub"
    merge_epubs(two_articles, out, title="A Pile")
    names = merged_names(out)
    assert sum(n.endswith("stylesheet.css") for n in names) == 2
    assert sum(n.endswith("chapter_001.xhtml") for n in names) == 2
    assert sum(n.endswith("photo.jpg") for n in names) == 2
    with zipfile.ZipFile(out) as z:
        sheets = {z.read(n) for n in names if n.endswith("stylesheet.css")}
    assert len(sheets) == 2, "the two stylesheets were flattened into one"


def test_a_relative_link_still_resolves(two_articles, tmp_path):
    """The whole reason no href needs rewriting: the subtree moved as one piece."""
    import posixpath

    out = tmp_path / "book.epub"
    merge_epubs(two_articles, out, title="A Pile")
    names = set(merged_names(out))
    for chapter in [n for n in names if n.endswith("chapter_001.xhtml")]:
        here = posixpath.dirname(chapter)
        assert posixpath.join(here, "stylesheet.css") in names
        assert posixpath.join(here, "images/photo.jpg") in names


def test_the_title_page_is_dropped_and_does_not_come_back(two_articles, tmp_path):
    """Out of the reading order is not out of the book — see D-458."""

    from app.epub import safe_read_epub

    out = tmp_path / "book.epub"
    report = merge_epubs(two_articles, out, title="A Pile")
    assert [s.dropped for s in report.sources] == [["title.xhtml"], ["title.xhtml"]]
    assert not [n for n in merged_names(out) if n.endswith("title.xhtml")]
    names = [i.get_name() for i in documents(safe_read_epub(out))]
    assert not [n for n in names if n.endswith("title.xhtml")], names


def test_a_short_article_is_not_mistaken_for_a_title_page(tmp_path):
    """The second threshold is the one that matters: one real paragraph is enough."""
    short = article_epub(tmp_path / "short.epub", "A Short Note",
                         paragraphs=1, title_page=False, image_name=None)
    out = tmp_path / "book.epub"
    report = merge_epubs([short], out, title="A Pile")
    assert report.chapter_count == 1
    assert report.sources[0].dropped == []


def test_the_chapter_name_beats_the_documents_own_heading(tmp_path):
    """A converter's first heading is routinely the byline, not the title."""
    from app.epub import safe_read_epub, spine_documents_from_book
    from app.translatability import _chapter_label

    odd = article_epub(tmp_path / "odd.epub", "What The Article Is Called",
                       first_heading="58 Comments")
    out = tmp_path / "book.epub"
    merge_epubs([odd], out, title="A Pile")
    docs, _l, toc_map, _f = spine_documents_from_book(safe_read_epub(out))
    cid, name, content = docs[0]
    assert _chapter_label(cid, name, content, toc_map.get(name)) == \
        "What The Article Is Called"


def test_a_supplied_title_overrides_the_epubs_own(two_articles, tmp_path):
    out = tmp_path / "book.epub"
    report = merge_epubs(two_articles, out, title="A Pile",
                         titles=["Renamed", None])
    assert [s.chapters[0] for s in report.sources] == ["Renamed", "The Second Piece"]


def test_a_filename_with_a_space_survives(tmp_path):
    """An OPF href is a URI: `a b.jpg` is written `a%20b.jpg` there and `a b.jpg`
    in the archive. Without unquoting, every such file is silently lost."""
    spaced = article_epub(tmp_path / "spaced.epub", "Spaced Out",
                          image_name="images/a photo.jpg")
    out = tmp_path / "book.epub"
    merge_epubs([spaced], out, title="A Pile")
    assert [n for n in merged_names(out) if n.endswith("a photo.jpg")]


def test_a_percent_escaped_href_is_not_encoded_twice(tmp_path):
    """The source href arrives already encoded; quoting it again writes
    `a%2520photo.jpg`, and the manifest, the nav and the NCX then all point at
    files the book does not contain — while the files themselves sit in the
    archive under their decoded names. The read side survives this (`_zip_name`
    unquotes), so the damage is confined to the book that gets written."""
    src = article_epub(tmp_path / "spaced.epub", "Spaced Out",
                       image_name="images/a photo.jpg",
                       chapter_name="a chapter.xhtml")
    out = tmp_path / "book.epub"
    merge_epubs([src], out, title="A Pile")

    with zipfile.ZipFile(out) as z:
        entries = set(z.namelist())
        opf = z.read("OEBPS/content.opf").decode()
        nav = z.read("OEBPS/nav.xhtml").decode()
        ncx = z.read("OEBPS/toc.ncx").decode()

    hrefs = (re.findall(r'<item [^>]*href="([^"]+)"', opf)      # the manifest
             + re.findall(r'<a href="([^"]+)"', nav)            # …and both
             + re.findall(r'<content src="([^"]+)"', ncx))      # TOC arms
    assert hrefs
    assert [h for h in hrefs if f"OEBPS/{unquote(h)}" not in entries] == []
    # Encoded exactly once, not zero times either: a bare space is not a URI.
    assert "a001/images/a%20photo.jpg" in hrefs
    assert "a001/a%20chapter.xhtml" in hrefs


def test_an_epub2_source_merges(tmp_path):
    """No nav document, no `properties="nav"` — only an NCX."""
    old = article_epub(tmp_path / "old.epub", "An Older File", epub2=True)
    out = tmp_path / "book.epub"
    report = merge_epubs([old], out, title="A Pile")
    assert report.chapter_count == 1
    assert not [n for n in merged_names(out) if n.endswith("toc.ncx")
                and "/a001/" in n]


def test_disagreeing_languages_warn_rather_than_fail(tmp_path):
    out = tmp_path / "book.epub"
    report = merge_epubs(
        [article_epub(tmp_path / "en.epub", "In English", language="en"),
         article_epub(tmp_path / "sv.epub", "På svenska", language="sv")],
        out, title="A Pile")
    assert report.chapter_count == 2
    assert any("do not agree on a language" in w for w in report.warnings)


def test_the_word_count_is_the_sum_of_the_parts(two_articles, tmp_path):
    out = tmp_path / "book.epub"
    each = [merge_epubs([src], tmp_path / f"{src.stem}-solo.epub", title="x").words
            for src in two_articles]
    both = merge_epubs(two_articles, out, title="A Pile").words
    assert both == sum(each)


def test_a_file_that_is_not_an_epub_is_refused_readably(tmp_path):
    junk = tmp_path / "notes.epub"
    junk.write_bytes(b"this is not a zip")
    with pytest.raises(MergeError, match="not a readable EPUB"):
        merge_epubs([junk], tmp_path / "book.epub", title="A Pile")


def test_an_epub_with_nothing_to_read_is_refused_readably(tmp_path):
    """Zero words is the only bar that needs no threshold to defend."""
    empty = article_epub(tmp_path / "empty.epub", "Nothing Here",
                         paragraphs=0, image_name=None, first_heading="")
    with pytest.raises(MergeError, match="no readable article"):
        merge_epubs([empty], tmp_path / "book.epub", title="A Pile")


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(MergeError, match="gone.epub"):
        merge_epubs([tmp_path / "gone.epub"], tmp_path / "book.epub", title="A Pile")


def test_nothing_is_left_behind_when_the_merge_fails(tmp_path):
    """The write is atomic: a refusal must not leave a half-built book."""
    good = article_epub(tmp_path / "good.epub", "Fine")
    bad = tmp_path / "bad.epub"
    bad.write_bytes(b"not a zip")
    out = tmp_path / "book.epub"
    with pytest.raises(MergeError):
        merge_epubs([good, bad], out, title="A Pile")
    assert not out.exists()


def test_a_title_page_that_is_not_first_is_kept(tmp_path):
    """Deliberate narrowness: only the first document can be front matter.

    A converter that puts the article first leaves a stray 12-word chapter,
    which the reader can see and delete. The alternative — scanning every
    document — risks deleting a short article, which nothing downstream notices.
    """
    import zipfile as zf

    src = article_epub(tmp_path / "reversed.epub", "Article First")
    # Rewrite the spine so the title page comes second.
    with zf.ZipFile(src) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    entries["OEBPS/content.opf"] = entries["OEBPS/content.opf"].replace(
        b'<itemref idref="titlepage"/><itemref idref="body"/>',
        b'<itemref idref="body"/><itemref idref="titlepage"/>')
    with zf.ZipFile(src, "w") as z:
        z.writestr("mimetype", entries.pop("mimetype"), zf.ZIP_STORED)
        for name, data in entries.items():
            z.writestr(name, data)

    report = merge_epubs([src], tmp_path / "book.epub", title="A Pile")
    assert report.sources[0].dropped == []
    assert report.chapter_count == 2
