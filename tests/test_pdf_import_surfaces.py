"""The door a PDF comes in through, and the one question the app must ask.

Supporting PDFs changed nothing below the conversion — that is §7 of
docs/PDF_TRANSLATION_INVESTIGATION.md, and it only stays true if the conversion
keeps happening at the DOOR. These pin the three places that make it so, each of
which looks like a detail a later change could undo:

  1. `acceptDroppedPath` is the single entry, and it converts before anything
     else in the app sees the file. Route a caller straight to
     `acceptEpubPath` again and the app will try to open a PDF as a zip.
  2. Book or magazine is ASKED. The two produce different EPUBs — one continuous
     document for Detect chapters, or one per article with the furniture
     discarded — and a wrong guess yields a plausible-looking book that is wrong
     from end to end, which no error message will ever reveal.
  3. Cancelling asks nothing and starts nothing. The dialog resolves to null on
     Esc as well as on the button, because a dialog that starts a paid
     conversion when dismissed is worse than one that never opened.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX = (REPO / "index.html").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
SIDECAR = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
RUST = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    """The body of a top-level `async function name(` / `function name(`."""
    for head in (f"async function {name}(", f"function {name}("):
        start = MAIN.find(head)
        if start != -1:
            break
    assert start != -1, f"{name} not found in main.ts"
    end = MAIN.find("\n}\n", start)
    return MAIN[start:end]


# ── 1. The conversion happens at the door ───────────────────────────────────

def test_both_entry_points_go_through_the_pdf_door():
    """The picker and drag-and-drop must both route via acceptDroppedPath.

    Either one calling acceptEpubPath directly would hand a .pdf to code that
    opens EPUBs, and the failure would surface as a zip error deep inside.
    """
    assert "await acceptDroppedPath(result)" in _fn("pickEpub")
    drop = MAIN[MAIN.find('event.payload.type === "drop"'):][:1200]
    assert "acceptDroppedPath(accepted[0])" in drop
    assert "acceptEpubPath(" not in drop, "drag-and-drop bypassed the PDF door"


def test_a_pdf_is_converted_before_anything_else_sees_it():
    body = _fn("acceptDroppedPath")
    convert_at = body.find('invoke<')
    accept_at = body.find("acceptEpubPath(result.epub_path)")
    assert convert_at != -1 and accept_at != -1
    assert convert_at < accept_at, "the file reached acceptEpubPath unconverted"


def test_a_non_pdf_still_takes_the_direct_path():
    """An EPUB must not be dragged through a conversion it does not need."""
    body = _fn("acceptDroppedPath")
    assert '.endsWith(".pdf")' in body
    assert "await acceptEpubPath(path)" in body


def test_both_formats_are_accepted_by_picker_and_drop():
    assert '"epub", "pdf"' in _fn("pickEpub")
    drop = MAIN[MAIN.find('event.payload.type === "drop"'):][:1200]
    assert '.endsWith(".epub")' in drop and '.endsWith(".pdf")' in drop


# ── 2. Book or magazine is asked, never inferred ────────────────────────────

def test_the_mode_question_is_asked_not_guessed():
    body = _fn("acceptDroppedPath")
    assert "await askPdfMode(name)" in body
    # Field by field rather than as one literal: the argument object grew a
    # progress channel and had to wrap, and an assertion that a call is spelled
    # on one line fails for a reformatting while passing for a dropped answer —
    # which is backwards from what it is here to catch.
    call = body[body.find('invoke<'):body.find('if (!result.ok')]
    for field in ("pdfPath: path", "mode,", "repairHyphens,", "hyphenModel"):
        assert field in call, f"the user's answer {field!r} must reach the backend"


def test_the_dialog_offers_both_answers_and_a_way_out():
    for element in ("pdf-mode-dialog", "pdf-mode-book", "pdf-mode-magazine",
                    "pdf-mode-cancel"):
        assert f'id="{element}"' in INDEX, f"{element} missing from index.html"


def test_cancelling_starts_nothing():
    """Including Esc, which fires `close` with no button pressed."""
    body = _fn("askPdfMode")
    assert 'dialog.addEventListener("close", onCancel)' in body, (
        "Esc would leave the promise pending forever")
    caller = _fn("acceptDroppedPath")
    assert "if (choice === null) return;" in caller


def test_the_dialog_says_what_will_be_lost():
    """The user is told before choosing, rather than after reading a strange EPUB.

    The hint used to say that images do not survive either. That stopped being
    true when `read_page_images` shipped, and measuring the corpus says neither
    absolute is right: `Antibrittle` carries 233 of its 308 pictures across,
    while an illustrated natural history carries 0 of 405 — every one of them
    caught by a picture rule (54% "it IS the page", 31% decoration, 14% a tile
    of a sliced illustration), not by the JPEG-only limit, which costs 4 of 717.
    So the hint must name both, and must not promise that all pictures survive.
    """
    hint = EN["pdf.mode.hint"].lower()
    assert "layout" in hint, "the reader is not told the page layout is lost"
    assert "picture" in hint or "image" in hint, "pictures go unmentioned"
    assert "not all" in hint or "some" in hint, \
        "the hint promises every picture survives; measured, a whole book can carry none"


def test_both_choices_are_explained():
    for key in ("pdf.mode.book", "pdf.mode.bookHint",
                "pdf.mode.magazine", "pdf.mode.magazineHint"):
        assert EN.get(key), f"{key} missing or empty in en.json"
    assert "chapter" in EN["pdf.mode.magazineHint"].lower()


def test_every_dialog_string_is_translatable():
    """No English hard-coded into the markup — the app ships in 42 languages."""
    dialog = INDEX[INDEX.find('id="pdf-mode-dialog"'):]
    dialog = dialog[:dialog.find("</dialog>")]
    for match in re.finditer(r">([A-Za-z][^<>{]{3,})<", dialog):
        text = match.group(1).strip()
        if text:
            fragment = dialog[max(0, match.start() - 220):match.start()]
            assert "data-i18n" in fragment, f"untranslated text in dialog: {text!r}"


# ── 3. Refusals reach the user ──────────────────────────────────────────────

def test_a_refusal_is_shown_rather_than_swallowed():
    body = _fn("acceptDroppedPath")
    assert "result.error" in body, "the classifier's explanation never reached the UI"
    assert "showDropMsg" in body


def test_the_backend_separates_a_refusal_from_a_fault():
    """A scanned PDF is not a bug; the user's next step differs from a crash."""
    assert '"refused": True' in SIDECAR
    assert '"reason": verdict.reason' in SIDECAR


# The three modes are named in four places by hand: argparse, the Rust
# validation, the dialog's buttons and the frontend's own union type. A mode
# missing from any one of them is a button that errors or an answer that never
# reaches the converter, so each seam gets an assertion.
MODES = ("book", "article", "magazine")


def test_the_sidecar_command_exists_and_takes_a_mode():
    assert '"convert-pdf",' in SIDECAR
    assert 'choices=("book", "article", "magazine")' in SIDECAR
    assert "_run_convert_pdf(args.pdf_path, args.mode," in SIDECAR


def test_every_mode_is_named_in_all_four_places():
    from app.pdf_epub import convert  # noqa: F401 — the fifth is its own check

    for mode in MODES:
        assert f'id="pdf-mode-{mode}"' in INDEX, f"{mode} has no button"
        assert f'mode != "{mode}"' in RUST, f"Rust does not accept {mode}"
        assert f'answerOf("{mode}")' in MAIN, f"the dialog never answers {mode}"
    assert '"book" | "article" | "magazine"' in MAIN, "the union type drifted"


def test_the_conversion_can_be_asked_not_to_spend_anything():
    """The conversion makes one model call — the hyphen repair — and it is the
    only paid step in an import. A user must be able to say no to it."""
    assert '"--no-hyphen-repair", action="store_true"' in SIDECAR
    assert "not args.no_hyphen_repair" in SIDECAR


def test_the_working_panel_does_not_promise_privacy_it_is_breaking():
    """D-587. The panel's only prose said "Nothing is sent anywhere" while the
    hyphen repair — ON unless the user turned it off — POSTed the book's broken
    words to a provider underneath it. The assurance is true only with the
    repair off, so it may only be rendered then."""
    body = _fn("pdfWorkingBegin")
    assert "repairHyphens" in body, (
        "the privacy line is unconditional again; it is only true with the "
        "repair off, and the repair defaults to on"
    )
    assert '"pdf.working.hintRepair"' in body and '"pdf.working.hint"' in body, (
        "both wordings must be reachable from the panel"
    )
    assert "pdfWorkingBegin(name, repairHyphens)" in _fn("acceptDroppedPath"), (
        "the panel is told nothing about the setting it is meant to reflect"
    )


def test_the_repair_wording_says_what_leaves_the_machine():
    on, off = EN["pdf.working.hintRepair"], EN["pdf.working.hint"]
    assert "Nothing is sent anywhere" not in on, (
        "the repair-on wording still carries the assurance it exists to retract"
    )
    assert "go to the model" in on, "the repair-on wording never says text is sent"
    assert "Nothing is sent anywhere" in off, "the repair-off assurance was lost"


def test_the_keys_reach_the_conversion():
    """Without injection the repair has no key, silently keeps the rule's guess
    and nobody can tell why. The three other sidecar commands that call a model
    all inject; this one did not, because until now it called none."""
    convert = RUST[RUST.index("async fn convert_pdf("):]
    convert = convert[: convert.index("\n}\n")]
    assert "keychain::inject_keychain_keys(" in convert


def test_the_rust_command_is_registered_and_validates_the_mode():
    assert "async fn convert_pdf(" in RUST
    assert "            convert_pdf,\n" in RUST, "command not in the invoke_handler"
    assert 'mode != "book" && mode != "article" && mode != "magazine"' in RUST


def test_the_converted_file_is_not_written_beside_the_users_pdf():
    """The folder may be read-only, and a stray .epub in a library is litter."""
    assert "tempfile.mkdtemp" in SIDECAR


# ── 4. Shape before text ────────────────────────────────────────────────────
#
# A conversion that came out as one enormous chapter has to be cut into chapters
# BEFORE the reader starts correcting words in it. That is not a matter of
# taste: a Proof & Fix dismissal is keyed on `chapter_id` (app/proof_flags.py),
# so a re-split — which turns one `chapter_0` into `section_001…N` — orphans
# every hint the reader has already judged. The text corrections survive it
# (they anchor on `{was, occurrence}`, never on a position); the dismissals do
# not.
#
# Until this ordering existed, the scorecard's "Detect chapters" button was
# drawn and then immediately covered by the Proof & Fix sheet, so the reader met
# the correcting view first and the splitting one only if they went looking.


def test_detect_chapters_is_offered_before_the_correcting_view():
    body = _fn("acceptDroppedPath")
    detect = body.find("openDetectDialogAndWait")
    proof = body.find("openProofFromConversion")
    assert detect != -1, "the import never offers Detect chapters"
    assert proof != -1, "the import never opens Proof & Fix"
    assert detect < proof, (
        "Proof & Fix opens before the split — a re-split afterwards orphans "
        "every dismissal the reader made"
    )


def test_the_import_waits_for_the_scorecard_before_asking():
    """`ensureTranslatability` is called from `render()`, which cannot be
    awaited, so without the handle it leaves behind the import would read
    `is_monolith` off a report that has not landed yet — and never ask."""
    body = _fn("acceptDroppedPath")
    assert "await assessmentSettled()" in body
    assert "assessInFlight = runTranslatabilityCheck({ path })" in MAIN


def test_the_question_is_asked_on_the_shape_not_on_the_mode():
    """Article and magazine arrive already divided, so the report answers false
    for them and this is a no-op. Gating on the mode instead would both ask
    pointlessly there and miss a book-mode PDF that came out fine."""
    body = _fn("acceptDroppedPath")
    assert "lastAssessReport?.is_monolith" in body
    assert 'mode === "book"' not in body


def test_the_import_cannot_hang_on_a_dialog_that_never_opened():
    """`openDetectDialog` returns early when the book is not a monolith or the
    dialog is not in the DOM — and then `close` never fires."""
    body = _fn("openDetectDialogAndWait")
    assert "if (!detectDialog) { resolve(); return; }" in body
    assert "if (!detectDialog.open) done();" in body


# ── 5. The cut happens when it is confirmed, not at Start ───────────────────
#
# The re-split used to be staged in the frontend and applied by
# `_read_epub_bytes` when the run started. Everything between Detect chapters
# and Start therefore described the book as it was BEFORE the cut. Three things
# reported from the app in one sitting, all the same cause:
#
#   * Proof & Fix opened on "1 chapter · 2716 ¶" — accurate about the file, and
#     the opposite of what the reader had just confirmed;
#   * a scorecard reading "18 of 18" still carried "No chapter divisions — press
#     Detect chapters" and a "Large chapters · sent in about 44 pieces" warning
#     about a document that was about to stop existing, because
#     `detectConfirmChapters` patched `rep.chapters` by hand and left every
#     other reading of the old file standing;
#   * and a Proof & Fix dismissal is keyed on `chapter_id`, which the cut
#     replaces with `libyxch000…` — so every hint judged in that window was
#     orphaned. Verified against a real conversion.


def test_confirming_chapters_cuts_the_book_there_and_then():
    body = _fn("detectConfirmChapters")
    assert '"resplit_book"' in body, "the cut is still deferred to Start"
    assert "stagedConversionRoot" in body, (
        "the cut must be confined to a folder Libyx owns and wrote"
    )


def test_the_scorecard_is_re_measured_rather_than_patched():
    body = _fn("detectConfirmChapters")
    cut = body[body.index('"resplit_book"'):]
    assert "runTranslatabilityCheck({ path: lastAssessedPath })" in cut, (
        "patching rep.chapters by hand is what left a green '18 of 18' above a "
        "warning that the book had no chapters at all"
    )


def test_nothing_stays_staged_once_the_file_itself_is_cut():
    """A staged boundary list plus an already-cut file would cut it twice."""
    body = _fn("detectConfirmChapters")
    cut = body[body.index('"resplit_book"'):]
    assert "resplitBoundaries = null;" in cut


def test_a_folder_libyx_may_not_rewrite_still_gets_its_chapters():
    """A user's own EPUB has no conversion folder. The staged path stays — the
    cut then happens at Start, as it always did."""
    body = _fn("detectConfirmChapters")
    assert "resplitBoundaries = bounds;" in body, "the fallback path is gone"


def test_the_rust_command_is_registered_and_confined():
    assert "async fn resplit_book(" in RUST
    assert "            resplit_book,\n" in RUST, "command not in the invoke_handler"
    fn = RUST[RUST.index("async fn resplit_book("):]
    fn = fn[: fn.index("\n}\n")]
    assert "is_editable_root(std::path::Path::new(&root))" in fn, (
        "this command REWRITES the book — it must take the same confinement as "
        "edit_source"
    )


def test_the_cut_writes_through_the_hard_link_pair():
    """A conversion folder holds the book under two names sharing one inode. A
    bare atomic write breaks that link and leaves the reading view and the run
    looking at different bytes — `write_source` exists for it."""
    fn = SIDECAR[SIDECAR.index("def _run_resplit("):]
    fn = fn[: fn.index("\ndef ", 1)]
    assert "from app.source_edit import write_source" in fn
    assert "write_source(root_dir, out)" in fn
