"""Cancel a batch and the provider keeps it for a while. Nothing said so.

`batch_state.status = "cancelling"` means the provider has accepted the cancel
and has not finished acting on it. Whatever completed before the stop is
**billed**, and the provider publishes it only once the batch settles — so the
poll loop keeps watching (app/jobs.py, the STATUS_CANCELLING branch) and writes
`cancelled`, the state Recover appears on, when it lands. Measured on a real
run: 35 minutes on OpenAI.

For all of that time:

  * the progress box hid, because its gate was `submitted | polling`;
  * `list_library` had **no arm for the status at all** and it is not in
    `in_progress` either, so the row fell through to `jstatus == "cancelled"`
    and drew a plain Cancelled card with no Recover;
  * and then the card silently grew a Recover button with nothing having said
    anything.

D-566 turned this from a corner case into the ordinary experience: an Anthropic
cancel could never reach `cancelling` before, because the decision keyed on a
count Anthropic freezes at zero, and now every one of them does.

Two smaller things ride along, both measured absent rather than assumed:

  * `document.title` appeared **zero** times in main.ts, and `notifyIfAway`
    fires only on a terminal status — so a wait the app itself describes as
    "go and do something else" had nothing outside the window to come back to.
  * the box named the provider and never the MODEL, on a run where the model is
    the cost lever.
"""

from __future__ import annotations

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
RS = (REPO / "src-tauri" / "src" / "db.rs").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(
    encoding="utf-8"))


def _fn(src: str, header: str, end: str = "\n}\n") -> str:
    start = src.index(header)
    return src[start: src.index(end, start)]


BOX = _fn(TS, "async function updateBatchProgressBox(")


# ── 1. The settle window has a surface ──────────────────────────────────────

def test_the_box_stays_up_while_the_provider_settles():
    assert 'p.status === "cancelling"' in BOX
    assert "stillWaiting || settling" in BOX, (
        "the gate must admit the settling state, not only submitted/polling")


def test_the_settling_copy_says_the_work_is_paid_for_and_coming():
    """The only question at this screen is whether something is still owed to
    the user. Both halves of the answer have to be in the words."""
    s = EN["batch.progress.settlingDetail"].lower()
    assert "paid for" in s
    assert "recover" in s
    assert "library" in s


def test_the_library_has_an_arm_for_it():
    fn = RS[RS.index("pub fn list_library("):]
    assert 'bstatus == Some("cancelling")' in fn[:60000], (
        "without an arm the row falls through to a plain Cancelled card")


def test_the_settling_card_is_not_recoverable_yet():
    """There is nothing to re-fetch until the provider settles; the poll loop
    writes `cancelled` when there is, and THAT is the recoverable state."""
    arm = RS[RS.index('bstatus == Some("cancelling")'):]
    arm = arm[: arm.index("} else if")]
    assert '("stopping".to_string(), false,' in arm


def test_the_frontend_knows_the_status():
    assert '| "stopping"' in TS, "the LibraryEntry union must carry it"
    assert 'stopping:    { key: "library.chip.stopping"' in TS
    assert "library.chip.stopping" in EN
    assert "library.chip.stopping.title" in EN


def test_the_chip_carries_its_explanation():
    """"Stopping" alone is a verb with no object — the tooltip is where the
    money question is answered."""
    assert 'b.status === "stopping"' in TS
    assert 't("library.chip.stopping.title")' in TS
    assert "recover" in EN["library.chip.stopping.title"].lower()


# ── 2. Something outside the window ─────────────────────────────────────────

def test_the_window_title_reports_a_running_batch():
    assert "function batchTitleFor(" in TS
    assert "setBatchDocumentTitle(batchTitleFor(p))" in BOX


def test_the_title_is_handed_back_when_the_run_ends():
    """`updateBatchProgressBox` restores it on its own hide path, but that path
    stops running the moment the meta timer is cleared — so a finished run
    would otherwise leave the counter in the dock for the session."""
    stop = _fn(TS, "function stopBatchMetaTimer(")
    assert "setBatchDocumentTitle(null)" in stop
    assert "setBatchDocumentTitle(null)" in BOX, "…and on the box's own hide path"


def test_the_title_falls_back_to_whatever_the_document_started_as():
    fn = _fn(TS, "function setBatchDocumentTitle(")
    assert "BASE_DOCUMENT_TITLE" in fn
    assert "const BASE_DOCUMENT_TITLE = document.title" in TS


def test_the_title_does_not_quote_a_frozen_zero():
    """A "0/29" on Anthropic would be the same false claim about progress the
    box stopped making in D-566."""
    fn = _fn(TS, "function batchTitleFor(")
    assert "c.completed > 0" in fn


# ── 3. Which model is spending the money ────────────────────────────────────

def test_the_box_names_the_model():
    assert "batchProgressDetail.textContent += modelNote(p)" in BOX
    fn = _fn(TS, "function modelNote(")
    assert "_modelLabel(p.model)" in fn
    assert 'return label ? " " + t("batch.progress.onModel"' in fn


def test_a_row_without_a_model_renders_no_empty_clause():
    """Books batched before the field existed have no model in `extra`."""
    fn = _fn(TS, "function modelNote(")
    assert ': ""' in fn


def test_rust_forwards_the_model():
    fn = _fn(RS, "pub fn read_batch_progress(", "\n}\n")
    assert 'v.get("model")' in fn
    struct = RS[RS.index("pub struct BatchProgress {"):]
    assert "pub model:" in struct[: struct.index("}")]


def test_the_new_strings_exist():
    for key in ("batch.progress.settling", "batch.progress.settlingDetail",
                "batch.progress.onModel", "batch.title.stopping",
                "library.chip.stopping", "library.chip.stopping.title"):
        assert key in EN, key
