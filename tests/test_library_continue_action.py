"""Every stopped state must offer a way back into the book; running must not.

THE DEFECT THIS PREVENTS. A run that is *taken down* rather than cancelled —
the app quit, a crash, a recoverable abort — lands at `interrupted`. The Library
card's continue action listed preview / glossary / cancelled only, so an
interrupted book's sole remaining door was the button labelled "Chapters".
It worked (it calls the same `continueTranslationFromLibrary`) but nothing on
the card said "resume", which is the word someone who just lost a run is
looking for.

The other half of the rule matters more, and in the opposite direction:
`in_progress` must NOT be offered. That status means a job is running, and
offering a second run for the same book is how a book gets billed twice.

Context (session 258): a realtime run stopped by quitting the app stayed at
`in_progress` because nothing swept its row, so it got neither this action nor
the interrupted banner. That half is fixed in Rust — `db::get_stale_running_job`
plus its two tests — by making the sweep happen. This file pins the frontend
half: what the Library offers once the status is honest.

Behavioural: the real function is sliced out of `src/main.ts`, transpiled with
the repo's own TypeScript and executed. The returned value is also checked
against `en.json`, so a state cannot be added here without its wording.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LOCALE = REPO / "src" / "i18n" / "locales" / "en.json"

_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[2], "node_modules", "typescript"));
const src = fs.readFileSync(path.join(process.argv[2], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");  // CRLF checkout on Windows

const i = src.indexOf("function libraryContinueAction(");
const j = src.indexOf("\nfunction _libRowAmount", i);
if (i < 0 || j < 0) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}
const fn = src.slice(i, j);

// The real signature is keyed on LibraryEntry["status"]; the test only needs the
// union of strings that type can hold, declared here so the slice compiles.
const PRELUDE = `
type LibraryEntry = { status:
  "completed" | "completed_with_gaps" | "failed" | "cancelled" | "interrupted"
  | "in_progress" | "draft" | "preview" | "glossary" };
`;

const HARNESS = `
const STATUSES = ["completed", "completed_with_gaps", "failed", "cancelled",
                  "interrupted", "in_progress", "draft", "preview", "glossary"];
const OUT: any = { byKind: {} };
// Called with ONE argument, exactly as a caller that has not been taught about
// job kinds would: the second parameter is optional, and a book whose row
// predates job_kind must not lose its door.
for (const s of STATUSES) OUT[s] = libraryContinueAction(s as any);
// …and the full matrix. "recover" stands in for any kind that is neither
// translate nor polish.
for (const k of ["translate", "polish", "recover", "__null", "__undefined"]) {
  const kind = k === "__null" ? null : k === "__undefined" ? undefined : k;
  OUT.byKind[k] = {};
  for (const s of STATUSES) OUT.byKind[k][s] = libraryContinueAction(s as any, kind);
}
console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, fn, HARNESS].join("\n"), {
  compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.None },
  reportDiagnostics: true,
});
if (out.diagnostics && out.diagnostics.length) {
  console.log(JSON.stringify({ error: "transpile: " +
    out.diagnostics.map(d => ts.flattenDiagnosticMessageText(d.messageText, " ")).join(" | ") }));
  process.exit(0);
}
try { eval(out.outputText); }
catch (e) { console.log(JSON.stringify({ error: String(e) })); }
"""


@pytest.fixture(scope="module")
def actions(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("tempdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_an_interrupted_run_offers_resume(actions) -> None:
    """The state a run reaches when the app is quit mid-translate. This is the
    assertion that fails if `interrupted` drops out of the set again."""
    assert actions["interrupted"] == "resume_translation"


def test_a_cancelled_run_offers_resume(actions) -> None:
    assert actions["cancelled"] == "resume_translation"


def test_the_two_finished_starting_points_keep_their_own_wording(actions) -> None:
    """A glossary-only book and a finished preview continue INTO a translation;
    they are not resuming an interrupted one, and they say so."""
    assert actions["glossary"] == "continue_translation"
    assert actions["preview"] == "continue_full_translation"


def test_a_running_job_is_never_offered_a_second_run(actions) -> None:
    """The money assertion. `in_progress` means a job is live; a continue action
    there starts a parallel run for the same book and bills it twice."""
    assert actions["in_progress"] is None


@pytest.mark.parametrize("status", ["completed", "completed_with_gaps", "failed", "draft"])
def test_states_with_nothing_to_continue_offer_nothing(actions, status: str) -> None:
    assert actions[status] is None


def test_every_offered_action_has_a_label_and_a_tooltip() -> None:
    """The return value is an i18n key stem. A new state added without its
    wording would render a raw key on the button."""
    strings = json.loads(LOCALE.read_text(encoding="utf-8"))
    for action in ("resume_translation", "resume_polish", "continue_translation",
                   "continue_full_translation"):
        assert f"library.action.{action}" in strings
        assert f"library.action.{action}.title" in strings


# ── What stopped decides where Resume goes ──────────────────────────────────
# `job_map` is last-writer-wins (db.rs), so a book that was translated in full
# and then stopped mid-polish carries the POLISH row's status. Reading only the
# status, the card offered "Resume translation" and opened the translate config
# screen — the wrong verb for the wrong pass, on a book whose translation had
# finished long before.

def test_a_stopped_polish_resumes_the_polish(actions) -> None:
    assert actions["byKind"]["polish"]["interrupted"] == "resume_polish", (
        "an app-closed polish offered to resume the TRANSLATION — the pass that "
        "stopped was the polish, and the translation was already complete"
    )
    assert actions["byKind"]["polish"]["cancelled"] == "resume_polish"


def test_a_stopped_translation_is_untouched_by_the_kind_check(actions) -> None:
    assert actions["byKind"]["translate"]["interrupted"] == "resume_translation"
    assert actions["byKind"]["translate"]["cancelled"] == "resume_translation"


@pytest.mark.parametrize("kind", ["recover", "__null", "__undefined"])
def test_an_unknown_or_absent_kind_keeps_the_translate_route(actions, kind: str) -> None:
    """Only "polish" is special-cased. A row written before job_kind was
    recorded, and any kind that is neither, must keep the door they have had —
    the failure mode of guessing here is a button that opens a screen for a pass
    the book never ran."""
    assert actions["byKind"][kind]["interrupted"] == "resume_translation"
    assert actions["byKind"][kind]["cancelled"] == "resume_translation"


def test_the_kind_cannot_conjure_a_door_where_there_is_none(actions) -> None:
    """The money assertion again, one dimension wider: a polish job_kind must
    not make `in_progress` continuable. A live job offered a second run is a
    book billed twice, and that is true whichever pass is live."""
    for kind in ("translate", "polish", "recover", "__null", "__undefined"):
        assert actions["byKind"][kind]["in_progress"] is None
        for status in ("completed", "completed_with_gaps", "failed", "draft"):
            assert actions["byKind"][kind][status] is None
    # And the two continue-from states keep their own wording regardless.
    assert actions["byKind"]["polish"]["glossary"] == "continue_translation"
    assert actions["byKind"]["polish"]["preview"] == "continue_full_translation"
