"""Reading an imported book's text before paying to translate it.

A PDF import produces a source EPUB that nothing else in the app can show. Until
this door existed, seeing what had been imported meant paying for a translation
first — on one measured magazine issue, 57,000 words.

Three gates stood in the way and only one of them should have (see
docs/SOURCE_REVIEW_INVESTIGATION.md). These pin the split, because each half
looks like a detail a later change could quietly re-merge:

  1. The sidecar reports the book whether or not it has been translated. It used
     to return an empty chapter list, which was right about the COMPARISON and
     wrong about the book.
  2. Compare & Edit opens on a book with no run. `CHAPTERS_HIDDEN` still guards
     Chapters and the glossary editor's door, which really do need a run behind
     them — widening that set instead of splitting the question would open two
     surfaces that have nothing to show.
  3. It opens as a READER: one column, and every control that needs two texts is
     gone. A book being written is still kept out, because an edit made to a
     chapter a running job is about to write is an edit the job destroys.

Session 301 moved (3) out of Compare & Edit into a view of its own, Proof & Fix
(docs/IMPORT_PROOFING_VIEW_INVESTIGATION.md). The three gates are unchanged and
still pinned here; what changed is WHICH view they open, so the assertions
below name `proof-*` where they used to name `cmp-source-only`. The point of the
split is that "one column" is no longer a mode of a two-column view that has to
remember to suppress itself twenty-three times — it is the only shape this view
has.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX = (REPO / "index.html").read_text(encoding="utf-8")
CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
SIDECAR = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
RUST = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")


def test_the_sidecar_no_longer_short_circuits_on_an_untranslated_book():
    """It used to return before the spine parse, so the source never travelled.

    The behaviour itself is tested in test_sidecar_compare.py; this pins that
    the early return is gone, because restoring it as an optimisation would
    close the door again without failing anything that names it.
    """
    body = SIDECAR[SIDECAR.index("def _compare_impl("):]
    body = body[: body.index("\ndef ")]
    assert "if not translated:" not in body
    assert 'return {\n            "ok": True, "translated": False' not in body
    # …and the flag still travels, because the frontend decides on it.
    assert '"translated": translated' in body or "translated," in body


def test_the_gate_is_split_and_not_widened():
    """`CHAPTERS_HIDDEN` keeps its four statuses and its two remaining callers."""
    assert ('const CHAPTERS_HIDDEN = new Set(["preview", "glossary", "draft", '
            '"in_progress"]);') in MAIN
    assert 'const READING_HIDDEN = new Set(["in_progress"]);' in MAIN
    # Chapters and the glossary editor's door still ask the old question, and
    # since session 301 so does `openBookViewer` — which is the one place the
    # choice between the two reading views is made.
    assert MAIN.count("CHAPTERS_HIDDEN.has(") == 4, \
        "expected Chapters, the glossary door, the card label, and openBookViewer"
    assert "function openBookViewer(" in MAIN, \
        "the choice of view is back at its call sites, where three callers can " \
        "answer it three ways"


def test_a_book_being_written_is_still_kept_out():
    """The one status where the view must not open: an edit made to a chapter a
    running job is about to write is an edit the job destroys."""
    assert '"in_progress"' in MAIN[MAIN.index("const READING_HIDDEN"):][:80]
    assert "if (!READING_HIDDEN.has(b.status)) {" in MAIN


def test_the_label_says_which_of_the_two_it_will_be():
    """"Compare versions" on a book with one version is a promise the view
    cannot keep — and neither is "Edit the translation" on a book without one,
    which is why the label moved again in session 301."""
    assert "library.action.proof" in MAIN
    assert EN["library.action.proof"]
    assert EN["library.action.proof.title"]
    assert "compare_versions" in MAIN
    # The old label is gone from both sides, not merely unused on one.
    assert "library.action.read_source" not in MAIN
    assert "library.action.read_source" not in EN


def test_the_reader_is_one_column():
    """Two columns for a book with one text is an empty half-screen.

    Pinned as a property of the MARKUP now, not of a runtime flag: Proof & Fix
    has one column element, so there is no second one to forget to hide.
    """
    assert 'id="proof-col"' in INDEX
    assert 'id="proof-columns"' in INDEX
    assert 'compare-col-right' not in INDEX[INDEX.index('id="proof-dialog"'):]
    assert ".proof-columns {" in CSS and "grid-template-columns: 1fr;" in CSS
    # …and the flag that used to make one view pretend to be two is gone.
    assert "compareSourceOnly" not in MAIN


def test_every_control_that_needs_two_texts_is_gone():
    """The export writes one side against the other, the filter marks what
    differs between them, the pairing picker chooses which two, and the model
    picker feeds paragraph actions that rewrite a TRANSLATION. None of the four
    has anything to work on here.

    Absent rather than hidden, which is the whole gain from the split: a control
    that is not in the view cannot come back by someone forgetting a branch.
    """
    proof = INDEX[INDEX.index('id="proof-dialog"'):]
    proof = proof[: proof.index("</dialog>")]
    for dead in ("filter-seg", "pairing-select", "compare-model", "compare-export",
                 "compare-build", "only-changes", "compare-strip"):
        assert dead not in proof, f"{dead} is still in the proofing view"


def test_the_editor_is_offered_here_and_writes_the_source_instead():
    """This one REVERSED. It used to assert the edit toggle was hidden, because
    the editor writes an overlay keyed by a pass this book has not run — and
    that was the right reading of the editor as it then was.

    It is no longer the only editor. A book with no translation has nothing
    downstream keyed to its source's shape, so a correction there rewrites
    `source.epub` itself and needs no pass; see `app/source_edit.py` and
    docs/SOURCE_EDIT_INVESTIGATION.md. What must stay true is that the two
    editors are told apart by ONE fact and never by two — `compareSourceOnly`
    is `!res.translated`, which is the same question the sidecar refuses on.
    """
    assert "compareEditToggle.hidden = false;" in MAIN
    assert '"edit_source"' in MAIN
    # …and in Proof & Fix the editor is not a mode at all. Nothing has been paid
    # for, the book has never been run, and "Put the book back" restores the
    # import — so a toggle would be ceremony, and it was the toggle that produced
    # the two-press bug the split was made after (§1 of the investigation).
    assert "proof-edit-toggle" not in INDEX
    assert 'row.setAttribute("contenteditable", COMPARE_EDITABLE_MODE);' in \
        MAIN[MAIN.index("function proofStampRows("):][:1200]


def test_the_status_line_stops_calling_the_view_a_fault():
    """Saying "this chapter was not translated" of every chapter in turn reports
    the view's own purpose as a defect — and so do the two alarm chips that used
    to sit at the top of it ("No chapter of this book was translated",
    "10 chapters with no right-hand side").

    The split settles this by construction: Proof & Fix never renders the
    quality bar those chips belong to, and its own line is a count of what is in
    front of you.
    """
    assert "compare.cross.nothingTranslated" not in \
        MAIN[MAIN.index("// ═══ Proof & Fix"):]
    assert "compare.chip.missing" not in MAIN[MAIN.index("// ═══ Proof & Fix"):]
    assert EN["proof.blocks"] and EN["proof.hint"]
    assert "not translated" not in EN["proof.hint"].lower()


def test_no_new_string_is_left_untranslatable():
    """Every key the door adds exists in en.json, which is the only file a
    feature change may touch — the 42-language sweep is batched at release."""
    for key in re.findall(r't\("(proof\.[^"{]*|library\.action\.proof[^"]*)"', MAIN):
        assert key in EN, key


# ── …and the door a converted PDF actually comes through ────────────────────

def test_a_conversion_leaves_a_folder_that_can_be_read():
    """A book gets an epub_id only when a RUN starts — `new_book` is called from
    the four `_handle_start*` and nowhere else — so a converted PDF is not in
    the Library and the card menu can never reach it. The conversion therefore
    leaves its own folder readable: the EPUB hard-linked as `source.epub`, plus
    a meta.json, which is all `_compare_impl` takes from a root."""
    body = SIDECAR[SIDECAR.index("def _run_convert_pdf("):]
    body = body[: body.index("\ndef ")]
    assert '(out_dir / "source.epub").hardlink_to(out)' in body
    assert '"preview_root": preview_root' in body
    # Best-effort: a filesystem that refuses the link must not fail the import.
    assert "except OSError as exc:" in body


def test_the_reader_opens_on_a_folder_not_an_id():
    assert 'def _run_compare_source(root: str) -> int:' in SIDECAR
    assert '_compare_impl("", root=Path(root))' in SIDECAR
    assert 'async fn get_source_preview(' in RUST
    assert "get_source_preview,\n" in RUST, "command not in the invoke_handler"


def test_the_preview_is_confined_to_folders_libyx_owns():
    """Without a gate these commands would read — and `edit_source` WRITE — any
    folder on the machine that happened to hold a source.epub.

    The rule was `starts_with(temp_dir())` inline in both commands while a PDF
    conversion was the only thing they opened, since that is the only place
    `convert_pdf` writes. The pile widened it: a clipping has to survive the app
    closing, so it lives under the work dir instead. It moved into
    `is_editable_root` rather than being copied a second time.
    """
    for command in ("get_source_preview", "edit_source"):
        body = RUST[RUST.index(f"async fn {command}("):]
        body = body[: body.index("\n}\n")]
        assert "is_editable_root(" in body, f"{command} does not go through the gate"

    gate = RUST[RUST.index("fn is_editable_root("):]
    gate = gate[: gate.index("\n}\n")]
    assert 'join("source.epub").is_file()' in gate
    assert "root_is_allowed(dir," in gate

    rule = RUST[RUST.index("fn root_is_allowed("):]
    rule = rule[: rule.index("\n}\n")]
    # A conversion, or one of the pile's two folders — and by the folder's
    # PARENT, so a path merely starting with the pile's does not pass.
    assert "starts_with(real(temp))" in rule
    assert 'work.join("clippings")' in rule and 'work.join("bound")' in rule
    assert "let Some(parent) = here.parent()" in rule
    # …and never the work dir as a whole, which also holds every book's
    # chapters, its glossaries and the state database.
    assert "here.starts_with(real(work))" not in rule


def test_the_preview_costs_nothing():
    """Like `compare` and its export: spawned without keys, and it must stay
    that way — this is the surface a user opens to check what they have NOT yet
    paid for."""
    body = RUST[RUST.index("async fn get_source_preview("):]
    body = body[: body.index("\n}\n")]
    assert "inject_keychain_keys" not in body


def test_converting_a_pdf_shows_what_it_made():
    """The conversion is the one step whose result nobody could see: the EPUB it
    writes is read by the pipeline and by nothing else, so the first sight of an
    imported book used to be its TRANSLATION — after the money was spent."""
    assert "await openProofFromConversion(result.preview_root" in MAIN
    assert "async function openProofFromConversion(" in MAIN
    assert 'invoke<CompareResult>("get_source_preview", { root: proofRoot })' in MAIN
    # …and what it made is now SAID, not merely shown. Every one of these was
    # already computed and already returned; until session 301 all of it went to
    # the log, where nobody proofreading a book is looking.
    body = MAIN[MAIN.index("await openProofFromConversion(result.preview_root"):][:600]
    for fact in ("folios_dropped", "running_heads_dropped",
                 "publisher_marks_dropped", "hyphens_repaired",
                 "sections_written", "references_carried", "apparatus_carried"):
        assert fact in body, f"the receipt drops {fact}"


def test_a_correction_never_writes_a_data_url_into_the_book():
    """Pictures are shown inlined because the webview cannot reach into the
    EPUB's archive — and the book must keep its own reference.

    `compareRowHtml` is what a correction SAVES. If it serialised the swapped
    `src`, a 40 KB reference would be replaced by a megabyte of base64 and every
    other reader's view of that picture would break.
    """
    body = MAIN[MAIN.index("function compareRowHtml("):]
    body = body[: body.index("\n}\n")]
    assert 'img[data-libyx-src]' in body, "the serialiser does not look for them"
    assert 'img.setAttribute("src", img.dataset.libyxSrc' in body
    assert 'img.removeAttribute("data-libyx-src")' in body
    # …and the swap keeps the original where the serialiser can find it.
    swap = MAIN[MAIN.index("async function proofShowImages("):]
    swap = swap[: swap.index("\n}\n")]
    assert "img.dataset.libyxSrc = raw" in swap
    assert 'img.setAttribute("src", data)' in swap


def test_pictures_are_read_one_chapter_at_a_time():
    """Measured over the 1003-book library: the median book carries 0.27 MB of
    pictures and the heaviest 102 MB across 321 of them, while the reading view
    loads every chapter's text at once. Inlining them into that payload would
    have made the worst book unopenable to make the median one prettier."""
    assert "async fn read_chapter_images(" in RUST
    assert "read_chapter_images,\n" in RUST, "command not in the invoke_handler"
    body = RUST[RUST.index("fn read_chapter_images_sync("):]
    body = body[: body.index("\n}\n")]
    # Only the entries it was asked for, with a cap per picture and per chapter.
    assert "MAX_ONE" in body and "MAX_ALL" in body
    assert "skipped" in body, "a picture left out must be reported, not silent"
    # A zip entry is relative by construction; anything climbing out is refused.
    assert 'href.contains("..")' in body
    # The gate applies here too — this reads a file the frontend named.
    gated = RUST[RUST.index("async fn read_chapter_images("):]
    gated = gated[: gated.index("\n}\n")]
    assert "is_editable_root(dir)" in gated
    assert "is_epub_id(&epub_id)" in gated


# ── The measurement a correction threw away has to be taken again ───────────
#
# A save in Proof & Fix calls `compareInvalidateStagedAssessment()`, and rightly:
# the word count, the chapter list and the PRICE were all read off a file that
# has just changed, and an estimate quoting for a book that no longer exists is
# the one failure here a user would pay for.
#
# But it only cleared the variable. Nothing re-rendered the scorecard or the
# chapter chip, and nothing measured again — so the reader came back to a
# Translate screen that still said "6 of 6 · all look ready" while every surface
# reading the report fresh saw an empty list: the chapter picker opened on
# "Translating 0 of 0" with no rows, and the model cards lost the per-book
# price. Reported from the app after binding a pile in Collect, which opens
# Proof & Fix straight over the scorecard.

def test_a_correction_rearms_the_assessment_it_invalidated():
    fn = MAIN[MAIN.index("function compareInvalidateStagedAssessment("):]
    fn = fn[: fn.index("\n}\n")]
    assert "stagedAssessmentInvalidated = {" in fn, (
        "the invalidation no longer records WHAT it threw away, so nothing can "
        "measure it again"
    )
    assert "lastAssessedPath || lastAssessedEpubId" in fn, (
        "arming must be conditional — an unstaged book has nothing to re-measure"
    )


def test_closing_the_correcting_view_measures_the_book_again():
    fn = MAIN[MAIN.index("async function proofClose("):]
    fn = fn[: fn.index("\n}\n")]
    assert "await restageAssessment()" in fn, (
        "the reader returns to a scorecard, a picker and a price that were "
        "thrown away and never taken again"
    )
    # …and after the dialog is gone, not before: the save that arms it can still
    # fail and keep the view open.
    assert fn.index("proofDialog?.close()") < fn.index("await restageAssessment()")


def test_the_re_measurement_happens_on_close_and_not_on_every_save():
    """Six corrections would otherwise pay for six assessments, five of them
    describing a book the reader was still in the middle of changing."""
    save_fn = MAIN[MAIN.index("compareInvalidateStagedAssessment();"):]
    save_fn = save_fn[: save_fn.index("\n}\n")]
    assert "restageAssessment(" not in save_fn, "re-measuring on every save"


def test_rearming_is_cleared_when_it_is_read():
    """A second close with no correction in between must not spend another
    assessment."""
    fn = MAIN[MAIN.index("async function restageAssessment("):]
    fn = fn[: fn.index("\n}\n")]
    assert "stagedAssessmentInvalidated = null;" in fn
    assert "if (!staged) return;" in fn
