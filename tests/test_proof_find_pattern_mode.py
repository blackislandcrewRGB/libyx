"""Find-and-replace can read its box as a pattern, and cannot be talked into
destroying a book.

The find bar escaped every metacharacter, so a reader facing ~470 stray
endnote markers scattered through a scanned import had no way to remove them:
the numbers differ, so there is no literal string to search for, and replacing
"12" by hand would also hit years and page citations
(docs/PDF_NOTE_MARKERS_INVESTIGATION.md §9).

Pattern mode drops the escaping. Three things then become possible that were
not, and each is pinned below:

  * **Alternation binds wrong under Whole words.** The wrapper concatenates —
    `a|b` becomes `(^|[^\\p{L}\\p{N}])a|b(?![\\p{L}\\p{N}])`, i.e. "a at a word
    start, OR b anywhere". Escaping hid this, because an escaped `|` cannot
    alternate. Whole words is therefore forced OFF while Pattern is on.
  * **A pattern can match the empty string.** `\\d*` matches at every position,
    and one Replace all would insert the replacement between every letter of
    the book. Refused outright.
  * **`$1` has to work**, or half the point is gone — while a literal `$` in
    the replacement must still be literal in the ordinary mode it always was.

Behavioural: `proofFindPattern`, `proofSyncFindOpts` and `proofDiffSnippet` are
sliced out of `src/main.ts`, transpiled with the repo's own TypeScript and
driven against stub inputs. A grep for "checked" would pass on a version that
reads the checkbox and then escapes the query anyway.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[2], "node_modules", "typescript"));
const src = fs.readFileSync(path.join(process.argv[2], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");

function slice(a, b) {
  const i = src.indexOf(a);
  if (i < 0) return null;
  const j = src.indexOf(b, i);
  return j < 0 ? null : src.slice(i, j);
}
const srcPattern = slice("interface ProofPattern", "function proofFindRun(");
const srcSnippet = slice("function proofDiffSnippet(", "\n/** The example block");
if (!srcPattern || !srcSnippet) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

const PRELUDE = `
const box: any = { value: "" };
const caseOpt: any = { checked: false };
const wordOpt: any = { checked: true, disabled: false };
const reOpt: any = { checked: false };
const optClasses = new Set<string>();
const wordLabel: any = {
  title: "",
  classList: {
    toggle: (c: string, on: boolean) => { on ? optClasses.add(c) : optClasses.delete(c); },
  },
};
const proofFindQ = box, proofFindCase = caseOpt, proofFindWord = wordOpt;
const proofFindRe = reOpt, proofFindWordOpt = wordLabel;
// The note slot the worked example renders into, plus just enough DOM for it.
const noteKids: any[] = [];
const proofFindNote: any = {
  replaceChildren: () => { noteKids.length = 0; },
  append: (...k: any[]) => { noteKids.push(...k); },
};
const proofFindR: any = { value: "" };
const document: any = {
  createElement: () => ({
    type: "", className: "", textContent: "", title: "",
    addEventListener(_e: string, fn: any) { this.onclick = fn; },
  }),
};
function proofFindRun(): void { /* the search itself is not under test here */ }
const STRINGS: any = JSON.parse(fs.readFileSync(
  path.join(process.argv[2], "src/i18n/locales/en.json"), "utf8"));
function t(k: string, p?: any): string {
  const s = STRINGS[k];
  if (s === undefined) return "MISSING:" + k;
  return p ? s.replace(/{{(\w+)}}/g, (_m: string, n: string) => String(p[n])) : s;
}
const PROOF_PREVIEW_CTX = 34;
`;

const HARNESS = `
const OUT: any = {};

/** Compile with the given box state, then apply it the way
 *  proofReplaceInHtml does — including the $-doubling rule. */
function drive(query: string, opts: any, subject: string, replacement: string) {
  box.value = query;
  caseOpt.checked = !!opts.matchCase;
  wordOpt.checked = opts.wholeWords !== false;
  reOpt.checked = !!opts.pattern;
  proofSyncFindOpts();
  const found = proofFindPattern();
  if (!found) {
    return { ok: false, error: proofFindError,
             wordDisabled: wordOpt.disabled, dimmed: optClasses.has("is-disabled") };
  }
  // NB the doubled backslash: this line lives inside a template literal, so a
  // single one would collapse and leave /$/g — end-of-string, not a dollar.
  const literal = found.pattern ? replacement : replacement.replace(/\\$/g, "$$$$");
  const template = found.lead ? "$1" + literal : literal;
  found.re.lastIndex = 0;
  const hit = found.re.test(subject);
  found.re.lastIndex = 0;
  return { ok: true, hit, out: subject.replace(found.re, template),
           lead: found.lead, pattern: found.pattern, flags: found.re.flags,
           wordDisabled: wordOpt.disabled, dimmed: optClasses.has("is-disabled") };
}

// The reader's actual job: strip an endnote marker glued to a sentence end,
// without touching the year in the same paragraph.
OUT.strip_markers = drive(
  "(?<=[a-z.,])\\\\s?\\\\d{1,3}(?=\\\\s[A-Z])", { pattern: true },
  "deny fight as an option. 11 And it seems that in 1998 he wrote", "");

// Same box, pattern mode OFF: the metacharacters are text and match nothing.
OUT.literal_mode_escapes = drive(
  "\\\\d+", { pattern: false }, "note 12 here", "");

// Whole words + alternation. The wrapper would make this "cat at a word start
// OR dog anywhere"; forcing whole-words off keeps the alternation intact.
OUT.alternation = drive("cat|dog", { pattern: true, wholeWords: true },
                        "the dog barked", "X");

// The same alternation in literal mode is a literal string, as it always was.
OUT.alternation_literal = drive("cat|dog", { pattern: false, wholeWords: true },
                                "the cat|dog sign", "X");

// Patterns that can match nothing are refused, whatever shape they take.
OUT.empty_star   = drive("\\\\d*", { pattern: true }, "abc", "X");
OUT.empty_opt    = drive("x?", { pattern: true }, "abc", "X");
OUT.empty_anchor = drive("^", { pattern: true }, "abc", "X");
OUT.empty_group  = drive("(foo)?", { pattern: true }, "abc", "X");
// …and the same source in literal mode is harmless text, so it must still work.
OUT.empty_literal = drive("\\\\d*", { pattern: false }, "a \\\\d* b", "X");

// A pattern that is simply broken says so rather than reporting "no matches".
OUT.broken = drive("(\\\\d", { pattern: true }, "abc", "X");

// $1 substitutes in pattern mode …
OUT.group_ref = drive("(\\\\w+) \\\\1", { pattern: true }, "the the book", "$1");
// … and stays literal in the mode that never promised it.
OUT.dollar_literal = drive("cost", { pattern: false, wholeWords: false },
                           "the cost here", "$1");

// Case folding still reaches a pattern.
OUT.case_insensitive = drive("N\\\\d", { pattern: true }, "n7", "X");
OUT.case_sensitive   = drive("N\\\\d", { pattern: true, matchCase: true }, "n7", "X");

// Unicode-mode strictness must not reject a pattern a reader would type.
OUT.forgiving = drive("a{,3}", { pattern: true }, "a{,3}b", "X");

// THE OFFERED EXAMPLE, compiled and applied exactly as the box would.
// Endnote markers go; a street number and a chapter heading stay.
const EX = PROOF_FIND_EXAMPLE_REPLACE;
OUT.example_markers = drive(PROOF_FIND_EXAMPLE, { pattern: true },
  "basic emotions. 26 It has a characteristic feel.", EX);
OUT.example_address = drive(PROOF_FIND_EXAMPLE, { pattern: true },
  "the rear yard of 704 Newington, a clue", EX);
OUT.example_chapter = drive(PROOF_FIND_EXAMPLE, { pattern: true },
  "Chapter 16 THE RAG SHOP", EX);
OUT.example_glued = drive(PROOF_FIND_EXAMPLE, { pattern: true },
  "irreducible.23 Some argue that", EX);
OUT.example_src = PROOF_FIND_EXAMPLE;

// The confirmation's example line windows on the change, not on the paragraph.
const long_before = "x".repeat(200) + " option. 11 And" + "y".repeat(200);
const long_after  = "x".repeat(200) + " option. And" + "y".repeat(200);
OUT.snippet = proofDiffSnippet(long_before, long_after);
OUT.snippet_short = proofDiffSnippet("note 12 here", "note here");

console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, srcPattern, srcSnippet, HARNESS].join("\n"), {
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
def find(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("findrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


# ── the job it exists for ───────────────────────────────────────────────────

def test_a_pattern_strips_note_markers_and_leaves_the_year(find) -> None:
    """The case the feature was built for. The markers differ from each other,
    so no literal search reaches them; the year in the same sentence is the
    thing a careless literal replace would have eaten."""
    got = find["strip_markers"]
    assert got["ok"] is True, got
    assert got["out"] == "deny fight as an option. And it seems that in 1998 he wrote", got


def test_the_same_box_is_still_literal_with_pattern_off(find) -> None:
    """Nothing about the old behaviour moves: `\\d+` typed without Pattern is
    four characters of text, and matches a paragraph containing them."""
    got = find["literal_mode_escapes"]
    assert got["ok"] is True
    assert got["hit"] is False, "metacharacters must stay escaped in literal mode"


# ── the three ways it could have gone wrong ─────────────────────────────────

def test_whole_words_is_forced_off_so_alternation_binds_correctly(find) -> None:
    """`cat|dog` under the whole-word wrapper means "cat at a word start OR dog
    anywhere" — a silent change of meaning. Escaping hid it; pattern mode would
    have exposed it."""
    got = find["alternation"]
    assert got["ok"] is True
    assert got["lead"] is False, "whole-words must not wrap a user's pattern"
    assert got["out"] == "the X barked", got
    assert got["wordDisabled"] is True, "the checkbox must show the state it is in"
    assert got["dimmed"] is True


def test_whole_words_still_works_in_literal_mode(find) -> None:
    """The forcing is scoped to pattern mode and nothing else."""
    got = find["alternation_literal"]
    assert got["ok"] is True
    assert got["lead"] is True
    assert got["wordDisabled"] is False


@pytest.mark.parametrize("case", ["empty_star", "empty_opt", "empty_anchor", "empty_group"])
def test_a_pattern_that_matches_nothing_is_refused(find, case: str) -> None:
    """The one input that can destroy a book from a single click: a global
    replace over a pattern matching the empty string puts the replacement
    between every letter of all ~1900 paragraphs."""
    got = find[case]
    assert got["ok"] is False, f"{case} compiled — it would rewrite every gap"
    assert got["error"] == "empty-match", got


def test_the_refusal_does_not_reach_literal_mode(find) -> None:
    """`\\d*` as TEXT is a perfectly ordinary search, and refusing it would be
    a regression in the mode that always escaped."""
    got = find["empty_literal"]
    assert got["ok"] is True and got["hit"] is True


def test_a_broken_pattern_says_so_rather_than_no_matches(find) -> None:
    """A half-typed pattern is invalid most of the time, and "No matches" about
    `(\\d` is an answer to a question nobody asked."""
    got = find["broken"]
    assert got["ok"] is False
    assert got["error"] == "bad", got


# ── the replacement side ────────────────────────────────────────────────────

def test_a_group_reference_substitutes_in_pattern_mode(find) -> None:
    got = find["group_ref"]
    assert got["ok"] is True
    assert got["out"] == "the book", got


def test_a_dollar_stays_literal_in_literal_mode(find) -> None:
    """`$1` typed into the replacement box without Pattern is two characters
    the reader wants on the page, not a group reference."""
    got = find["dollar_literal"]
    assert got["ok"] is True
    assert got["out"] == "the $1 here", got


# ── the details that make it usable ─────────────────────────────────────────

def test_case_folding_reaches_a_pattern(find) -> None:
    assert find["case_insensitive"]["out"] == "X"
    assert find["case_sensitive"]["out"] == "n7"


def test_unicode_strictness_does_not_reject_what_a_reader_types(find) -> None:
    """`u` mode rejects a bare `{` and a `\\-` inside a class. A reader typing a
    pattern should not have to know which dialect they are in, so the flag is
    dropped for their pattern — and only for theirs."""
    got = find["forgiving"]
    assert got["ok"] is True, got
    assert "u" not in got["flags"], got["flags"]


def test_the_literal_path_keeps_its_unicode_flag(find) -> None:
    """It is load-bearing there: the whole-word wrapper uses `\\p{L}`."""
    assert "u" in find["alternation_literal"]["flags"]


def test_the_example_windows_on_the_change_not_the_paragraph(find) -> None:
    """A 400-character paragraph in a confirmation box is not a preview."""
    snippet = find["snippet"]
    before, after = snippet.split("\n→ ")
    assert len(before) < 120 and len(after) < 120, snippet
    assert "option. 11 And" in before and "option. And" in after
    assert before.startswith("…") and before.endswith("…")


def test_a_short_paragraph_is_shown_whole(find) -> None:
    """No ellipsis where nothing was cut."""
    assert find["snippet_short"] == "note 12 here\n→ note here"


# ── the surfaces that fail silently ─────────────────────────────────────────

def _main_ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _index() -> str:
    return (REPO / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("element_id", ["proof-find-re", "proof-find-word-opt"])
def test_every_id_the_code_looks_up_exists_in_the_html(element_id: str) -> None:
    """A getElementById that misses returns null, the option silently never
    works, and nothing says so."""
    assert f'id="{element_id}"' in _index(), f"{element_id} missing from index.html"
    assert f'"{element_id}"' in _main_ts(), f"{element_id} not read by main.ts"


@pytest.mark.parametrize("key", [
    "proof.find.regex", "proof.find.regexTitle", "proof.find.badPattern",
    "proof.find.emptyMatch", "proof.find.wordOffInPattern",
    "proof.find.preview", "proof.find.previewMore",
])
def test_every_new_string_is_in_the_catalogue(key: str) -> None:
    """A missing key renders as the key itself — "proof.find.badPattern" in the
    place a sentence should be."""
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert key in en, f"{key} missing from en.json"


def test_pattern_mode_does_not_survive_a_reset() -> None:
    """A literal search typed into a box still in pattern mode is a different
    search, and `.` quietly matching everything ends in a Replace all."""
    reset = _main_ts().split("if (proofFindNav) proofFindNav.hidden = true;", 1)[1][:500]
    assert re.search(r"proofFindRe\.checked = false", reset), \
        "the find reset leaves pattern mode on"


# ── the worked example ──────────────────────────────────────────────────────

def test_the_example_removes_endnote_markers(find) -> None:
    """Both shapes a PDF leaves: spaced after the full stop, and glued to it."""
    assert find["example_markers"]["out"] == "basic emotions. It has a characteristic feel."
    assert find["example_glued"]["out"] == "irreducible. Some argue that"


def test_the_example_leaves_a_street_number_alone(find) -> None:
    """Measured: the looser form a reader would reach for first scored 20 hits
    on a work of reportage, every one of them a house number in an address.
    A canned pattern is applied without being read."""
    assert find["example_address"]["hit"] is False, find["example_address"]


def test_the_example_leaves_a_chapter_heading_alone(find) -> None:
    """…and 20 on a novel with no endnotes at all, all of them chapter
    numbers in headings."""
    assert find["example_chapter"]["hit"] is False, find["example_chapter"]


def test_the_offered_example_stays_the_tight_one() -> None:
    """Requiring sentence punctuation is the whole safety margin. Loosening it
    to accept any lowercase letter is what put addresses and chapter numbers in
    range, and it is the exact edit someone would make to "catch a few more"."""
    src = _main_ts().split("const PROOF_FIND_EXAMPLE = ", 1)[1].split("\n", 1)[0]
    assert "[.!?" in src, f"the example no longer requires sentence punctuation: {src}"
    assert "a-z" not in src, f"the example accepts a bare lowercase letter again: {src}"


def test_the_offered_example_uses_no_lookbehind() -> None:
    """Lookbehind is Safari 16.4 and the app's floor is macOS 12.3 (D-441).
    There the constructor throws and the reader is told the app's OWN example is
    an invalid pattern — on the machines least able to work out why. The
    punctuation is captured and handed back through $1 instead."""
    src = _main_ts().split("const PROOF_FIND_EXAMPLE = ", 1)[1].split("\n", 1)[0]
    assert "(?<" not in src, f"a lookbehind is back in the offered example: {src}"


def test_the_examples_replacement_puts_the_punctuation_back(find) -> None:
    """The capture group stands in for the lookbehind, so the example is a
    substitution. An empty replacement here would eat the full stop at every
    marker in the book."""
    assert "(?<" not in find["example_src"]
    fn = _main_ts().split("function proofSyncFindOpts(", 1)[1].split("\n}", 1)[0]
    assert "PROOF_FIND_EXAMPLE_REPLACE" in fn, \
        "the example no longer sets a replacement — it would delete the full stop"


def test_the_example_is_offered_only_in_pattern_mode() -> None:
    """A regex handed to a box that escapes everything is a string of
    punctuation the reader then has to delete."""
    fn = _main_ts().split("function proofSyncFindOpts(", 1)[1].split("\n}", 1)[0]
    assert "if (!pattern) return;" in fn, \
        "the example is rendered regardless of pattern mode"


def test_taking_the_example_always_writes_the_replacement_box() -> None:
    """Set, never merely left alone: a replacement from an earlier search would
    otherwise be applied at every marker in the book."""
    fn = _main_ts().split("function proofSyncFindOpts(", 1)[1].split("\n}", 1)[0]
    assert "proofFindR.value = PROOF_FIND_EXAMPLE_REPLACE" in fn, \
        "a stale replacement survives the example"
