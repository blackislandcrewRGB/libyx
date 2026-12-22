"""Three facts the batch box held and did not show.

docs/investigations/batch-run-information.md, findings A4, A1 and A6, triaged in
`batch-run-information-triage.md` as T4, T5 and T6. Each one is a value that was
already in the payload, or one line of arithmetic away from it, on a screen a
user watches for hours.

  T4 — `last_check_error`. The glossary chain's box has rendered its twin since
       it was built (`main.ts`, glossaryChain.stalled); the translate reader
       dropped the column before it left Rust. A run whose polls were failing —
       no key, a 5xx, a timeout — was indistinguishable from one being watched.

       The triage corrected the report on this one: the field is **never
       cleared anywhere**, so forwarding it as-is would have pinned a recovered
       run's stale error on screen for the rest of the run. Both poll loops now
       clear it on success, which also fixes the same latent bug in the glossary
       box.

  T5 — `counts.total` counts REQUESTS; `total_chapters` counts chapters; the
       word on screen said "sections". Measured on the real library: 8 of 30
       rows disagree, the widest 16 chapters against 29 requests.

  T6 — the 24 h bound is quoted on the commit line and the Speed card and then
       never again. The first word about expiry arrived on the completed
       screen, after the money was spent.
"""

from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
RS = (REPO / "src-tauri" / "src" / "db.rs").read_text(encoding="utf-8")
JOBS = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
GLOS = (REPO / "app" / "glossary_batch.py").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(
    encoding="utf-8"))


def _fn(src: str, header: str, end: str = "\n}\n") -> str:
    start = src.index(header)
    return src[start: src.index(end, start)]


# ── T4: the failing poll is visible, and stops being visible when it stops ──

def test_rust_forwards_last_check_error_on_a_translate_batch():
    read = _fn(RS, "pub fn read_batch_progress(")
    assert "last_check_error" in read, (
        "the column is selected and mapped, or the frontend cannot see it")
    struct = RS[RS.index("pub struct BatchProgress {"):]
    assert "last_check_error" in struct[: struct.index("}")]


def test_the_box_renders_it_on_a_line_of_its_own():
    """Not a fifth clause on the dot-separated checked line. That line is four
    facts about the clock; the one fact that says the screen may be stale
    cannot be the last of them, and it is warning-coloured."""
    line = _fn(TS, "function repaintBatchCheckedLine(")
    assert "p.last_check_error" in line
    assert "batchProgressPollError.textContent" in line
    assert "batchProgressPollError.hidden" in line
    html = (REPO / "index.html").read_text(encoding="utf-8")
    assert 'id="batch-progress-poll-error"' in html
    assert 'class="batch-progress-stall"' in html.split(
        'id="batch-progress-poll-error"')[1][:80], (
        "it should carry the same advisory styling as the stall note")


def test_no_api_key_is_not_echoed_as_a_machine_token():
    """The key screen already says it in words the user can act on. Same
    exclusion the glossary box makes, for the same reason."""
    line = _fn(TS, "function repaintBatchCheckedLine(")
    assert 'p.last_check_error !== "no_api_key"' in line


def test_a_successful_translate_poll_clears_the_column():
    """Without this the field is write-only: two writers set it and nothing
    ever unset it, so one failed poll would caption the rest of the run."""
    fn = JOBS[JOBS.index("async def poll_batch_jobs("):]
    fn = fn[: fn.index("\nasync def ", 1)]
    pending = fn[fn.index('if new_status == STATUS_PENDING:'):]
    pending = pending[: pending.index("if new_status == STATUS_CANCELLING:")]
    assert "last_check_error=None" in pending


def test_a_successful_glossary_poll_clears_it_too():
    """The chain's box has rendered this field all along and nothing cleared
    it — the same bug, older, and hidden only by chains being short."""
    pending = GLOS[GLOS.index("if new_status == STATUS_PENDING:"):]
    pending = pending[: pending.index("if new_status == STATUS_CANCELLING:")]
    assert "last_check_error=None" in pending


def test_clearing_cannot_reach_a_row_the_library_reads_from():
    """`list_library` reads this column only for a `failed` row (db.rs), and a
    failed row is terminal — out of the poll scan. Every finalize-abort writer
    sets that status in the same call, so the clear can never erase one."""
    for anchor in ('status="failed", failed_at=time.time(), last_check_error=',
                   'status="failed", failed_at=time.time(),\n            last_check_error='):
        if anchor in JOBS:
            break
    else:
        raise AssertionError("no abort writer sets failed + last_check_error together")
    lib = RS[RS.index('let error = if bstatus == Some("failed")'):]
    assert "last_check_error" in lib[:200]


# ── T5: requests are not chapters ───────────────────────────────────────────

def test_the_split_note_appears_only_when_the_two_counts_disagree():
    fn = _fn(TS, "function splitIntoSectionsNote(")
    assert "chapters === sections" in fn and 'return ""' in fn
    assert "p.total_chapters" in fn and "p.counts?.total" in fn


def test_the_bar_still_counts_requests():
    """Deliberate: requests are the finer measure and the only one that moves
    smoothly. What was missing was the sentence, not a different denominator."""
    box = _fn(TS, "async function updateBatchProgressBox(")
    assert "Math.round((succeeded / total) * 100)" in box
    assert "splitIntoSectionsNote(p)" in box


def test_the_split_string_names_both_numbers():
    s = EN["batch.progress.splitIntoSections"]
    assert "{{chapters}}" in s and "{{sections}}" in s


# ── T6: the 24 h bound is a clock ───────────────────────────────────────────

def test_the_deadline_counts_down_from_the_real_submit():
    line = _fn(TS, "function repaintBatchCheckedLine(")
    assert "batchSubmittedAt + BATCH_PROVIDER_DEADLINE_MS" in line, (
        "batchSentAt is when the FRONTEND first saw the box, not the submit")
    assert "batch.progress.deadlineIn" in line
    assert "batch.progress.deadlinePassed" in line


def test_the_deadline_is_quiet_until_the_last_stretch():
    """At minute forty "23h 19m left" is noise on a line that already has four
    clauses. The measured median wait in this library is 12 minutes and the
    longest batch ran 105, so a run with six hours left of twenty-four is
    somewhere no book here has been — which is when the number decides
    something."""
    line = _fn(TS, "function repaintBatchCheckedLine(")
    assert "left <= BATCH_DEADLINE_VISIBLE_MS" in line
    m = re.search(r"const BATCH_DEADLINE_VISIBLE_MS = ([^;]+);", TS)
    assert m and eval(m.group(1)) == 6 * 60 * 60 * 1000


def test_the_expired_line_is_not_gated_behind_the_same_window():
    """Past the bound there is no "how much is left" to be quiet about."""
    line = _fn(TS, "function repaintBatchCheckedLine(")
    passed = line.index("batch.progress.deadlinePassed")
    gated = line.index("left <= BATCH_DEADLINE_VISIBLE_MS")
    assert passed < gated, "the expiry branch must come before the window gate"


def test_the_deadline_constant_is_twenty_four_hours():
    m = re.search(r"const BATCH_PROVIDER_DEADLINE_MS = ([^;]+);", TS)
    assert m, "the constant is gone or renamed"
    assert eval(m.group(1).replace("_", "")) == 24 * 60 * 60 * 1000


def test_it_matches_the_bound_the_rest_of_the_app_quotes():
    """The commit line and the Speed card both promise 24 h. A box quoting a
    different number would be the app disagreeing with itself."""
    assert "24 h" in EN["start.hint.batchBound"]
    assert "24 h" in EN["speed.batch.meta"]
    assert "24 h" in EN["batch.progress.deadlineIn"]


def test_past_the_deadline_the_line_says_what_happens_next():
    """Expiry is not a dead end — finished sections are kept and paid, and the
    rest are re-run. Today the first word of that arrives on the completed
    screen."""
    s = EN["batch.progress.deadlinePassed"].lower()
    assert "collect" in s and "re-run" in s


def test_the_new_strings_exist():
    for key in ("batch.progress.lastCheckFailed", "batch.progress.deadlineIn",
                "batch.progress.deadlinePassed",
                "batch.progress.splitIntoSections"):
        assert key in EN, key
