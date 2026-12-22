"""The pile: article EPUBs waiting to be bound.

What these pin:

  1. The pile survives the app closing — it is folders on disk, not a table,
     and it reads back in the order it will be bound.
  2. An EPUB that could not be bound is refused when it is ADDED, with the same
     message, so the user finds out while looking at the file.
  3. A refusal leaves nothing behind. A half-added clipping would be a chapter
     nobody asked for the next time the pile is bound.
  4. Binding does not consume the pile.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_epub_merge import article_epub  # noqa: E402


@pytest.fixture()
def pile(tmp_path, monkeypatch):
    """A work dir of our own, so a test never touches the real pile."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    for module in ("app.paths", "app.clippings"):
        sys.modules.pop(module, None)
    import app.clippings as clippings
    return clippings


def add(clippings, path: Path):
    return clippings.add_clipping(path.name, path.read_bytes())


def test_a_clipping_waits_on_disk(pile, tmp_path):
    src = article_epub(tmp_path / "one.epub", "The First Piece", author="A Writer")
    clipping = add(pile, src)
    assert clipping.title == "The First Piece"
    assert clipping.author == "A Writer"
    assert clipping.words > 0
    assert clipping.paths.source.is_file(), "the bytes were not copied in"
    assert clipping.paths.meta.is_file()


def test_the_pile_survives_a_restart(pile, tmp_path):
    """Nothing is held in memory — a fresh import sees the same pile."""
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    add(pile, article_epub(tmp_path / "two.epub", "Second"))
    sys.modules.pop("app.clippings", None)
    import app.clippings as reloaded
    assert [c.title for c in reloaded.list_clippings()] == ["First", "Second"]


def test_the_source_is_copied_not_referenced(pile, tmp_path):
    """The pile has to outlive the download it came from."""
    src = article_epub(tmp_path / "one.epub", "First")
    clipping = add(pile, src)
    src.unlink()
    assert clipping.paths.source.is_file()
    out = tmp_path / "book.epub"
    assert pile.bind_clippings(out, title="A Pile").chapter_count == 1


def test_order_is_the_order_it_was_added(pile, tmp_path):
    for n, name in enumerate(["First", "Second", "Third"]):
        add(pile, article_epub(tmp_path / f"{n}.epub", name))
    assert [c.title for c in pile.list_clippings()] == ["First", "Second", "Third"]


def test_reordering_sticks(pile, tmp_path):
    ids = [add(pile, article_epub(tmp_path / f"{n}.epub", name)).id
           for n, name in enumerate(["First", "Second", "Third"])]
    pile.reorder_clippings([ids[2], ids[0], ids[1]])
    assert [c.title for c in pile.list_clippings()] == ["Third", "First", "Second"]
    sys.modules.pop("app.clippings", None)
    import app.clippings as reloaded
    assert [c.title for c in reloaded.list_clippings()] == ["Third", "First", "Second"]


def test_a_stale_id_does_not_lose_the_whole_reorder(pile, tmp_path):
    """The caller is a list that may have been drawn before something moved."""
    ids = [add(pile, article_epub(tmp_path / f"{n}.epub", name)).id
           for n, name in enumerate(["First", "Second"])]
    order = pile.reorder_clippings(["a-clipping-that-is-gone", ids[1], ids[0]])
    assert [c.title for c in order] == ["Second", "First"]


def test_renaming_changes_the_chapter_name(pile, tmp_path):
    clipping = add(pile, article_epub(tmp_path / "one.epub", "Ugly Converter Title"))
    pile.rename_clipping(clipping.id, "  What It Should Say  ")
    assert pile.get_clipping(clipping.id).title == "What It Should Say"
    out = tmp_path / "book.epub"
    report = pile.bind_clippings(out, title="A Pile")
    assert report.sources[0].chapters == ["What It Should Say"]


def test_an_empty_name_is_refused(pile, tmp_path):
    from app.epub_merge import MergeError
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First"))
    with pytest.raises(MergeError, match="needs a name"):
        pile.rename_clipping(clipping.id, "   ")


def test_a_file_that_cannot_be_bound_is_refused_when_added(pile, tmp_path):
    from app.epub_merge import MergeError
    junk = tmp_path / "notes.epub"
    junk.write_bytes(b"this is not a zip")
    with pytest.raises(MergeError, match="not a readable EPUB"):
        add(pile, junk)


def test_a_refusal_leaves_nothing_in_the_pile(pile, tmp_path):
    """A half-added clipping would surface as a chapter nobody asked for."""
    from app.epub_merge import MergeError
    add(pile, article_epub(tmp_path / "good.epub", "Fine"))
    junk = tmp_path / "notes.epub"
    junk.write_bytes(b"not a zip")
    with pytest.raises(MergeError):
        add(pile, junk)
    assert [c.title for c in pile.list_clippings()] == ["Fine"]
    assert len(list(pile.clippings_dir().iterdir())) == 1


def test_removing_takes_the_folder_with_it(pile, tmp_path):
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First"))
    assert pile.remove_clipping(clipping.id) is True
    assert not clipping.paths.root.exists()
    assert pile.list_clippings() == []
    assert pile.remove_clipping(clipping.id) is False


def test_binding_leaves_the_pile_alone(pile, tmp_path):
    """A bind is not a consume — a mis-click must not empty the pile."""
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    add(pile, article_epub(tmp_path / "two.epub", "Second"))
    report = pile.bind_clippings(tmp_path / "book.epub", title="A Pile")
    assert report.chapter_count == 2
    assert len(pile.list_clippings()) == 2


def test_binding_marks_the_articles_that_went_into_the_book(pile, tmp_path):
    """The only trace a bind leaves on the pile.

    Binding does not empty it, so without a mark an article used in June and one
    added five minutes ago are the same row.
    """
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    add(pile, article_epub(tmp_path / "two.epub", "Second"))
    assert [c.bound_at for c in pile.list_clippings()] == ["", ""]

    pile.bind_clippings(tmp_path / "book.epub", title="A Pile")
    marked = pile.list_clippings()
    assert all(c.bound_at for c in marked)
    # …and it survives the app closing, because it is on the record and not in
    # a variable: the pile is folders on disk.
    assert all(pile.get_clipping(c.id).bound_at == c.bound_at for c in marked)


def test_only_the_articles_that_were_bound_are_marked(pile, tmp_path):
    """A bind of a chosen few says nothing about the ones left out of it."""
    ids = [add(pile, article_epub(tmp_path / f"{n}.epub", name)).id
           for n, name in enumerate(["First", "Second", "Third"])]
    pile.bind_clippings(tmp_path / "book.epub", title="A Pile", ids=[ids[0], ids[2]])
    marks = {c.id: bool(c.bound_at) for c in pile.list_clippings()}
    assert marks == {ids[0]: True, ids[1]: False, ids[2]: True}


def test_a_bind_that_produced_no_book_marks_nothing(pile, tmp_path):
    """A mark that lies is worse than no mark: an article said to be in a book
    that was never written sends the reader looking for it.

    The failure has to happen AFTER the pile has been chosen, or the test passes
    on the empty-pile refusal and never reaches the stamp at all — so the pile is
    real and it is the WRITE that cannot happen.
    """
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    add(pile, article_epub(tmp_path / "two.epub", "Second"))
    # A real filesystem refusal rather than a mock, and one that happens on the
    # WRITE: a directory standing where the book is to be written.
    out = tmp_path / "book.epub"
    out.mkdir()
    with pytest.raises(OSError):
        pile.bind_clippings(out, title="A Pile")
    assert [c.bound_at for c in pile.list_clippings()] == ["", ""]


def test_binding_again_says_when_it_was_last_bound(pile, tmp_path):
    """A timestamp rather than a flag, at the same cost: "already used" and
    "used in June" are different answers, and the second is the one that decides
    whether to put the article in this collection too."""
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    pile.bind_clippings(tmp_path / "a.epub", title="A Pile")
    first = pile.list_clippings()[0].bound_at
    pile.bind_clippings(tmp_path / "b.epub", title="Another Pile")
    assert pile.list_clippings()[0].bound_at > first


def test_a_record_written_before_the_field_reads_as_never_bound(pile, tmp_path):
    """Unknown is shown as nothing rather than guessed — the same rule `origin`
    follows, and here the guess corrects itself the next time it is bound."""
    import json

    clip = add(pile, article_epub(tmp_path / "one.epub", "First"))
    data = json.loads(clip.paths.meta.read_text(encoding="utf-8"))
    del data["bound_at"]
    clip.paths.meta.write_text(json.dumps(data), encoding="utf-8")
    assert pile.list_clippings()[0].bound_at == ""


def test_binding_a_chosen_few_uses_the_order_given(pile, tmp_path):
    ids = [add(pile, article_epub(tmp_path / f"{n}.epub", name)).id
           for n, name in enumerate(["First", "Second", "Third"])]
    report = pile.bind_clippings(tmp_path / "book.epub", title="A Pile",
                                 ids=[ids[2], ids[0]])
    assert [s.chapters[0] for s in report.sources] == ["Third", "First"]


def test_binding_an_empty_pile_is_refused_readably(pile, tmp_path):
    from app.epub_merge import MergeError
    with pytest.raises(MergeError, match="nothing in the pile"):
        pile.bind_clippings(tmp_path / "book.epub", title="A Pile")


def test_a_half_written_folder_is_skipped_not_fatal(pile, tmp_path):
    """Killed between the two writes in `add`; the pile must still read."""
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    orphan = pile.clippings_dir() / "deadbeefdead"
    orphan.mkdir(parents=True)
    (orphan / "source.epub").write_bytes(b"")
    assert [c.title for c in pile.list_clippings()] == ["First"]


def test_the_bound_book_is_one_the_app_accepts(pile, tmp_path):
    """The end of the road: what comes out is an ordinary book."""
    from app.translatability import assess_epub
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    add(pile, article_epub(tmp_path / "two.epub", "Second"))
    out = tmp_path / "book.epub"
    pile.bind_clippings(out, title="Reading pile")
    report = assess_epub(out)
    assert report.verdict == "green"
    assert [c.label for c in report.chapters] == ["First", "Second"]


def test_a_bound_book_lands_somewhere_findable(pile, tmp_path):
    """A temp folder is right for a conversion and wrong for a thing just made."""
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    out = pile.bound_book_path("Reading pile — August")
    assert pile.bound_dir() in out.parents
    out.parent.mkdir(parents=True, exist_ok=True)
    pile.bind_clippings(out, title="Reading pile — August")
    assert out.is_file()


def test_the_bound_folder_is_not_read_as_a_clipping(pile, tmp_path):
    """Nested inside the pile, every book bound would come back as an article."""
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    out = pile.bound_book_path("A Pile")
    out.parent.mkdir(parents=True, exist_ok=True)
    pile.bind_clippings(out, title="A Pile")
    # Same two files a clipping folder has, on purpose — the reading view opens
    # on it exactly as it opens on a conversion.
    (out.parent / "source.epub").write_bytes(out.read_bytes())
    (out.parent / "meta.json").write_text("{}", encoding="utf-8")
    assert [c.title for c in pile.list_clippings()] == ["First"]


def test_binding_the_same_name_twice_does_not_overwrite(pile, tmp_path):
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    first = pile.bound_book_path("A Pile")
    first.parent.mkdir(parents=True, exist_ok=True)
    pile.bind_clippings(first, title="A Pile")
    second = pile.bound_book_path("A Pile")
    assert second != first
    assert second.parent != first.parent
    assert first.is_file(), "the first book was overwritten"


def test_refresh_re_reads_a_clipping_edited_underneath_it(pile, tmp_path):
    """The reading view rewrites source.epub in place; the row must follow."""
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First", paragraphs=12))
    before = clipping.words
    # Stand in for an edit that removed most of the article.
    article_epub(clipping.paths.source, "First", paragraphs=2)
    assert pile.get_clipping(clipping.id).words == before, "stale count expected"
    refreshed = pile.refresh_clipping(clipping.id)
    assert refreshed.words < before


def test_refresh_keeps_the_name_the_user_gave_it(pile, tmp_path):
    """The title is the user's; the counts are the file's."""
    clipping = add(pile, article_epub(tmp_path / "one.epub", "Converter Title"))
    pile.rename_clipping(clipping.id, "What I call it")
    article_epub(clipping.paths.source, "Converter Title", paragraphs=3)
    assert pile.refresh_clipping(clipping.id).title == "What I call it"


def test_refreshing_a_clipping_that_is_gone_is_refused_readably(pile):
    from app.epub_merge import MergeError
    with pytest.raises(MergeError, match="no longer in the pile"):
        pile.refresh_clipping("deadbeefdead")


def test_every_call_describes_a_clipping_the_same_way(pile, tmp_path):
    """`add` and `list` must agree, or the newly added row is the one the
    editor cannot open — it is the only row with no folder to open on."""
    src = article_epub(tmp_path / "one.epub", "First")
    added = pile.as_payload(add(pile, src))
    listed = pile.as_payload(pile.list_clippings()[0])
    assert set(added) == set(listed)
    assert added["root"] and added["root"] == listed["root"]
    assert pile.clipping_paths(added["id"]).root == Path(added["root"])


# ── a PASTED article enters through the same door ────────────────────────────

def test_a_paste_becomes_a_clipping_like_any_other(pile, tmp_path):
    """`compose_clipping` deliberately has no door of its own.

    It composes an EPUB and then calls `add_clipping`, so the paste is validated
    by the same `inspect_epub`, stored in the same folder shape, and bound by
    the same merge. Nothing below the door can tell a pasted article from a
    converted one — which is the property the whole pile was built for (D-478).
    """
    clipping = pile.compose_clipping(
        "<h1>A Pasted Piece</h1><p>Body text that survives the trip.</p>",
        fetch_pictures=False)
    assert clipping.title == "A Pasted Piece"
    assert clipping.words > 0
    assert clipping.paths.source.is_file()
    assert clipping.paths.meta.is_file()
    # …and it is in the pile, in order, alongside a file-added one.
    assert [c.id for c in pile.list_clippings()] == [clipping.id]


def test_a_pasted_article_can_be_bound_with_a_converted_one(pile, tmp_path):
    src = article_epub(tmp_path / "converted.epub", "The Converted One")
    add(pile, src)
    pile.compose_clipping("<h1>The Pasted One</h1><p>Words here.</p>",
                          fetch_pictures=False)
    out = tmp_path / "bound.epub"
    report = pile.bind_clippings(out, title="Both Kinds")
    assert report.chapter_count == 2
    assert [s.title for s in report.sources] == ["The Converted One", "The Pasted One"]


def test_a_picture_that_could_not_come_is_reported_to_the_user(pile):
    """The warning has to reach the pile row, and `inspect_epub` cannot know it.

    By the time the EPUB exists, a picture that was never fetched is simply a
    picture that was never there — so the composer's own report is the only
    place the fact survives.
    """
    clipping = pile.compose_clipping(
        '<p>Text.</p><img src="https://x.test/a.png">', fetch_pictures=False)
    assert clipping.warnings, "the user is never told a picture went missing"
    assert "picture" in clipping.warnings[0]


def test_an_empty_paste_never_reaches_the_pile(pile):
    from app.paste_compose import ComposeError

    with pytest.raises(ComposeError):
        pile.compose_clipping("<div><button>Share</button></div>", fetch_pictures=False)
    assert pile.list_clippings() == [], "a refusal left something behind"


# ── What the book panel is priced from ───────────────────────────────────────
#
# The pile counted words, and words are not what the pre-run cost estimate is
# priced from — `estimateJobCostUsd` takes characters, calibrated against the
# raw byte length of every chapter document (markup included). A words × k
# conversion would have been a second, worse estimator hiding behind the first.

def test_a_clipping_records_the_characters_the_estimate_is_priced_from(pile, tmp_path):
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First"))
    assert clipping.chars > 0
    assert clipping.chars > clipping.words, \
        "chars is not counting markup — it is not the number the estimate wants"


def test_a_clipping_written_before_chars_existed_is_measured_once(pile, tmp_path):
    """An older pile must not quote the whole book at nothing.

    A record with words in it and `chars = 0` predates the book panel. Left
    alone it would price the pile at $0.00 — a figure that reads like an answer
    rather than like a missing field.
    """
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First"))
    real = clipping.chars
    clipping.chars = 0
    pile._save(clipping)

    listed = pile.list_clippings()
    assert listed[0].chars == real, "the older record was never measured"
    # …and written down, so the EPUB is opened once and not on every draw.
    reread = pile.get_clipping(clipping.id)
    assert reread is not None and reread.chars == real


def test_a_clipping_that_cannot_be_measured_still_lists(pile, tmp_path):
    """Refusing to show the pile over a stale count is the worse failure."""
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First"))
    clipping.chars = 0
    pile._save(clipping)
    clipping.paths.source.write_bytes(b"not an epub at all")

    listed = pile.list_clippings()
    assert len(listed) == 1
    assert listed[0].chars == 0


def test_an_edit_keeps_the_character_count_true(pile, tmp_path):
    """The reading view rewrites source.epub in place, so the count recorded at
    add time stops being true — the same reason `words` is refreshed."""
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First"))
    longer = article_epub(tmp_path / "long.epub", "First", paragraphs=60)
    clipping.paths.source.write_bytes(longer.read_bytes())
    refreshed = pile.refresh_clipping(clipping.id)
    assert refreshed.chars > clipping.chars


def test_a_fetched_article_remembers_where_it_came_from(pile):
    """The pile row shows the source domain. Reading it back out of the EPUB on
    every redraw would mean opening every file in the pile."""
    clipping = pile.compose_clipping(
        "<h1>A Piece</h1><p>Some prose that is long enough to survive.</p>",
        source_url="https://example.test/a/piece", fetch_pictures=False)
    assert clipping.source_url == "https://example.test/a/piece"


def test_a_dropped_epub_claims_no_source(pile, tmp_path):
    clipping = add(pile, article_epub(tmp_path / "one.epub", "First"))
    assert clipping.source_url == ""


def test_the_door_an_article_came_in_by_is_recorded(pile, tmp_path):
    """The row says so: "3 649 words" reads the same whether the article was
    converted by a tool the user trusts or fetched off a page five seconds ago."""
    dropped = add(pile, article_epub(tmp_path / "one.epub", "First"))
    assert dropped.origin == "epub"

    pasted = pile.compose_clipping(
        "<h1>A Piece</h1><p>Prose long enough to survive the door.</p>",
        fetch_pictures=False)
    assert pasted.origin == "paste"

    fetched = pile.compose_clipping(
        "<h1>A Piece</h1><p>Prose long enough to survive the door.</p>",
        source_url="https://example.test/piece", fetch_pictures=False)
    assert fetched.origin == "fetch", \
        "an address is the only thing separating a fetch from a paste"


# ── The cover ────────────────────────────────────────────────────────────────

def _jpeg_bytes() -> bytes:
    """A tiny but real JPEG. Written by hand rather than by Pillow, which is in
    the frozen app but in neither pyproject.toml nor the venv (D-482)."""
    return bytes.fromhex(
        "ffd8ffe000104a46494600010100000100010000ffdb004300"
        + "08" * 64
        + "ffc2000b080001000101011100ffc40014000100000000000000000000000000000009"
        + "ffda0008010100000010"
        + "d2cf20ffd9"
    )


def test_the_cover_lives_beside_the_pile_and_not_inside_it(pile):
    """`list_clippings` reads every subfolder of the pile as a clipping, so a
    cover that needed a folder would come back as an article."""
    pile.set_cover(_jpeg_bytes())
    assert pile.stored_cover() is not None
    assert pile.cover_path().parent != pile.clippings_dir()
    assert pile.list_clippings() == []


def test_choosing_a_second_cover_replaces_the_first(pile):
    """One book is being assembled, so there is one answer to what is on it."""
    pile.set_cover(b"first-bytes")
    pile.set_cover(_jpeg_bytes())
    assert pile.cover_path().read_bytes() == _jpeg_bytes()


def test_the_cover_can_be_taken_off_again(pile):
    pile.set_cover(_jpeg_bytes())
    assert pile.clear_cover() is True
    assert pile.stored_cover() is None
    assert pile.clear_cover() is False, "removing nothing reported a removal"


def test_the_cover_survives_a_restart(pile, tmp_path):
    """It is on disk beside the pile, not in the window that chose it."""
    pile.set_cover(_jpeg_bytes())
    sys.modules.pop("app.clippings", None)
    import app.clippings as fresh
    assert fresh.stored_cover() is not None


def test_a_bound_book_carries_the_cover_under_both_conventions(pile, tmp_path):
    """The two conventions are not belt-and-braces for their own sake: they are
    exactly the first two strategies `read_epub_cover_data_url` tries, and a
    book Libyx made whose cover Libyx cannot find would be an odd thing."""
    import zipfile
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    pile.set_cover(_jpeg_bytes())
    out = tmp_path / "bound.epub"
    pile.bind_clippings(out, title="A Book")

    with zipfile.ZipFile(out) as z:
        assert "OEBPS/cover.jpg" in z.namelist()
        assert z.read("OEBPS/cover.jpg") == _jpeg_bytes()
        opf = z.read("OEBPS/content.opf").decode("utf-8")
    assert 'properties="cover-image"' in opf            # EPUB3
    assert '<meta name="cover" content="cover-image"/>' in opf   # EPUB2
    # …and not a chapter: a cover in the spine comes back as one (D-458).
    assert "cover-image" not in opf.split("<spine")[1]


def test_the_app_finds_the_cover_it_just_wrote(pile, tmp_path):
    """End to end through the app's own reader, not through the markup."""
    from app.storage import read_epub_cover_data_url

    add(pile, article_epub(tmp_path / "one.epub", "First"))
    pile.set_cover(_jpeg_bytes())
    out = tmp_path / "bound.epub"
    pile.bind_clippings(out, title="A Book")
    url = read_epub_cover_data_url(out)
    assert url and url.startswith("data:image/jpeg;base64,")


def test_a_book_bound_with_no_cover_gets_none(pile, tmp_path):
    """No synthesised cover — the bound EPUB gets whatever it gets today."""
    import zipfile
    add(pile, article_epub(tmp_path / "one.epub", "First"))
    out = tmp_path / "bound.epub"
    pile.bind_clippings(out, title="A Book")
    with zipfile.ZipFile(out) as z:
        assert "OEBPS/cover.jpg" not in z.namelist()
        assert "cover-image" not in z.read("OEBPS/content.opf").decode("utf-8")


def test_a_cover_that_vanished_costs_a_warning_and_not_the_book(pile, tmp_path):
    from app.epub_merge import merge_epubs
    src = article_epub(tmp_path / "one.epub", "First")
    out = tmp_path / "bound.epub"
    report = merge_epubs([src], out, title="A Book", cover=tmp_path / "gone.jpg")
    assert out.is_file()
    assert any("cover" in w for w in report.warnings)
