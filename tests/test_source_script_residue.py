"""A Japanese book translated into English should contain no Japanese.

Nothing checked. `count_untranslated_blocks` (app/storage.py) sees only blocks
the translator itself stamped — text that was never sent anywhere leaves no
stamp — and `app/language_check.py` is a per-chapter aggregate whose own
docstring records why per-paragraph checking was rejected ("a stream of false
alarms"). Between them sits the whole class of defect this measures: source
language reaching the finished book with nothing visibly having failed.

Two of them turned up in one session on one book, and this would have caught
both: 52 passages that lived outside every translatable block
(docs/STRANDED_TEXT_INVESTIGATION.md) and a few `<ruby>` bases the model left
alone (docs/RUBY_FURIGANA_INVESTIGATION.md §P2).

MEASURED, and these are the numbers the module is allowed to ship on:

  * the delivered EPUB — 1 608 characters over **132** text nodes;
  * the repaired one   — **1**, a stray `ー` that the Japanese source has too,
    so a faithful translation's floor is not zero;
  * the library        — **0 for all 74** books that have both a source and an
    output on disk, every one of them Latin-source. That is the negative
    control: the check never fires spuriously on real books.

It counts. It does not judge, threshold or block — there are no CJK books in
the library to calibrate against, and the precedent is `language_check`, which
found 24 of its 29 flags correct and still ships as advisory.
"""

from __future__ import annotations

import json
import pathlib
import re
import zipfile

from app.source_script import (
    HAN_KANA,
    HANGUL,
    RESIDUE_WARN_NODES,
    residue_for_book,
    residue_in_documents,
    script_of,
)

REPO = pathlib.Path(__file__).resolve().parents[1]

JA = ("<html><body><p>綺麗っていうより可愛い。</p>"
      "<p>オーバーオールの服装も、ここには似合わない。</p></body></html>")
EN = ("<html><body><p>Cute, more than beautiful.</p>"
      "<p>Her overalls suit her very well indeed.</p></body></html>")
KO = "<html><body><p>안녕하세요. 오늘은 날씨가 좋습니다.</p></body></html>"


def d(*docs: str) -> list[bytes]:
    return [x.encode("utf-8") for x in docs]


# ── Which script, and read off the page ─────────────────────────────────────

def test_the_script_comes_from_the_text_not_the_metadata():
    """The book that motivated this declares `"language": "en"` in its OPF for
    a wholly Japanese novel. Nothing here is allowed to ask the metadata."""
    assert script_of(d(JA)) == HAN_KANA
    assert script_of(d(KO)) == HANGUL
    assert script_of(d(EN)) is None


def test_an_english_book_quoting_japanese_is_not_a_japanese_book():
    """Same 0.30 share threshold as `_expansion_ceiling`, and the same reason:
    a quoted title must not drag a whole book across the line."""
    mixed = ("<html><body><p>The volume was titled 月が導く異世界道中, and it ran "
             "to four hundred closely printed pages of ordinary English prose "
             "about the making of it, chapter after chapter after chapter.</p>"
             "</body></html>")
    assert script_of(d(mixed)) is None


def test_no_source_at_all_answers_nothing_to_check():
    assert script_of([]) is None
    assert script_of(d("<html><body><p>   </p></body></html>")) is None
    assert script_of(d("not xml at all")) is None


# ── The count ────────────────────────────────────────────────────────────────

def test_a_clean_english_output_has_no_residue():
    assert residue_in_documents(d(EN), HAN_KANA, "English") == (0, 0)


def test_japanese_left_in_an_english_output_is_counted():
    chars, nodes = residue_in_documents(d(JA), HAN_KANA, "English")
    assert nodes == 2 and chars > 0


def test_a_target_that_writes_the_same_script_is_not_residue():
    """Han in a Japanese-to-Chinese translation is the point, not a defect."""
    for target in ("Chinese", "Simplified Chinese", "japanese", " Japanese "):
        assert residue_in_documents(d(JA), HAN_KANA, target) == (0, 0), target
    assert residue_in_documents(d(KO), HANGUL, "Korean") == (0, 0)


def test_a_latin_source_short_circuits_before_reading_anything():
    assert residue_in_documents(d(JA), None, "English") == (0, 0)


def test_an_unparseable_chapter_contributes_nothing_rather_than_raising():
    """This runs on the save path of a run that otherwise succeeded."""
    chars, nodes = residue_in_documents(
        d("<<< not xml", JA), HAN_KANA, "English")
    assert nodes == 2 and chars > 0


# ── Furigana ─────────────────────────────────────────────────────────────────

def test_a_reading_inside_rt_is_not_residue():
    """73 of the 82 surviving ruby elements in the one Japanese book here are
    the model using ruby as a translator's gloss. Counting the reading would
    make the number mostly noise about a thing that is not wrong."""
    gloss = ("<html><body><p>He reached for the "
             "<ruby>soy sauce<rt>しょうゆ</rt></ruby> without looking.</p>"
             "</body></html>")
    assert residue_in_documents(d(gloss), HAN_KANA, "English") == (0, 0)


def test_but_an_untranslated_ruby_BASE_is():
    bad = ("<html><body><p><ruby>凄<rt>すご</rt></ruby>i. Not an exaggeration.</p>"
           "</body></html>")
    chars, nodes = residue_in_documents(d(bad), HAN_KANA, "English")
    assert nodes == 1 and chars == 1


def test_and_so_is_the_prose_that_follows_a_ruby():
    """`el.tail` after `</rt>` is the rest of the sentence, in the parent's
    flow — the exact shape of the 52 stranded runs, which all began with a
    ruby and carried the sentence in the tail."""
    bad = ("<html><body><p><ruby>綺麗<rt>きれい</rt></ruby>っていうより可愛い。</p>"
           "</body></html>")
    chars, nodes = residue_in_documents(d(bad), HAN_KANA, "English")
    assert nodes == 2, "the base and the tail are two separate text nodes"
    assert chars >= 10


def test_the_skip_set_does_not_leak_onto_later_elements():
    """The first draft built a set of `id()`s for everything under an <rt>.

    lxml makes element proxies on demand, so those ids belong to objects that
    are garbage the moment the generator moves on; CPython reuses the
    addresses, and a later element collides with a dead one and is silently
    treated as skipped. That draft reported ZERO residue for a file that has
    some — a green number measuring nothing. This is the regression test.
    """
    many_ruby = "".join(
        f"<p><ruby>語{i}<rt>ご</rt></ruby> word {i}.</p>" for i in range(200))
    doc = f"<html><body>{many_ruby}<p>これは残った日本語の文です。</p></body></html>"
    chars, nodes = residue_in_documents(d(doc), HAN_KANA, "English")
    assert nodes >= 200, (
        f"only {nodes} nodes counted — the skip set is leaking again")


# ── The book-level entry point ──────────────────────────────────────────────

def test_residue_for_book_reads_the_source_dir_when_it_exists(tmp_path):
    ch = tmp_path / "chapters"
    src = ch / "source"
    src.mkdir(parents=True)
    (src / "a.xhtml").write_text(JA, encoding="utf-8")
    (ch / "a.xhtml").write_text(JA, encoding="utf-8")
    got = residue_for_book(ch, src, tmp_path / "source.epub", "English")
    assert got and got["script"] == HAN_KANA and got["nodes"] == 2


def test_residue_for_book_falls_back_to_the_source_epub(tmp_path):
    """`chapters/source/` is written by the live side-by-side view and so
    exists only on recent runs — 17 of the 114 books here. The fallback is what
    makes the check apply to a book translated before it existed."""
    ch = tmp_path / "chapters"
    ch.mkdir()
    (ch / "a.xhtml").write_text(EN, encoding="utf-8")
    epub = tmp_path / "source.epub"
    with zipfile.ZipFile(epub, "w") as z:
        z.writestr("Text/a.xhtml", JA)
    got = residue_for_book(ch, ch / "source", epub, "English")
    assert got and got["script"] == HAN_KANA and got["nodes"] == 0


def test_residue_for_book_answers_none_for_a_latin_book(tmp_path):
    ch = tmp_path / "chapters"
    ch.mkdir()
    (ch / "a.xhtml").write_text(EN, encoding="utf-8")
    epub = tmp_path / "source.epub"
    with zipfile.ZipFile(epub, "w") as z:
        z.writestr("Text/a.xhtml", EN)
    assert residue_for_book(ch, ch / "source", epub, "Swedish") is None


def test_residue_for_book_never_raises(tmp_path):
    assert residue_for_book(tmp_path / "nope", tmp_path / "nope2",
                            tmp_path / "nope3.epub", "English") is None


# ── The wiring and the shared floor ─────────────────────────────────────────

def test_the_save_path_records_it_for_both_modes():
    """`_save_production_summary` is the one place batch and realtime converge
    — the same argument its docstring makes for `untranslated_blocks`."""
    jobs = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
    fn = jobs[jobs.index("def _save_production_summary("):]
    fn = fn[: fn.index("\ndef ", 1)]
    assert "residue_for_book(" in fn
    assert 'final_stats["source_script_residue"] = residue' in fn


def test_the_frontend_floor_matches_the_python_one():
    ts = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
    m = re.search(r"const RESIDUE_WARN_NODES = (\d+);", ts)
    assert m, "the constant is gone or renamed"
    assert int(m.group(1)) == RESIDUE_WARN_NODES


def test_the_floor_separates_the_only_two_observations_there_are():
    """132 nodes in the delivered book, 1 in the repaired one. Any cut between
    those two works; this asserts the constant stays inside that gap rather
    than drifting to a number that would fire on a faithful book or miss the
    defect."""
    assert 1 < RESIDUE_WARN_NODES <= 132


def test_the_detail_row_exists_and_names_both_numbers():
    en = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(
        encoding="utf-8"))
    assert "bookdetails.field.sourceScriptResidue" in en
    v = en["bookdetails.value.sourceScriptResidue"]
    assert "{{nodes}}" in v and "{{chars}}" in v
    assert "deliberate" in v, "the row must not read as a verdict"
