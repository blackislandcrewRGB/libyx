"""While calls are failing, the screen must not show the reassuring number.

THE DEFECT, measured 2026-09-02. Every call in a run was timing out, and the
status line under the cover read:

    OpenAI: 1 987 645 of 2 000 000 tokens left this minute

— the most reassuring sentence the app can produce, shown during the most
alarming state it can be in. The waiting message that would have said
"OpenAI didn't answer" existed and was reached, but only during the 11-72 s
retry sleep that follows a 120 s call, so headroom won roughly two thirds of
every cycle. $1.34 burned unbooked behind that line.

The fix is a priority, not a new string: a failure STREAK outranks both the
wait and the headroom. Two thresholds, because they say different things —
WARN names the error, STALL names what the user can do. Both count CALLS, not
minutes: a local model may legitimately spend twenty minutes on one chapter
(app/custom_endpoint.py) and must not be accused of stalling for it.

Behavioural: `repaintRateLimitLine` is sliced out of `src/main.ts`, transpiled
with the repo's own TypeScript and driven against stub state. A grep for
"consecutive_failures" would pass on a version that reads the field and then
prints headroom anyway.
"""

import json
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
  .split(String.fromCharCode(13)).join("");  // CRLF checkout on Windows

function slice(a, b) {
  const i = src.indexOf(a);
  if (i < 0) return null;
  const j = src.indexOf(b, i);
  return j < 0 ? null : src.slice(i, j);
}
const srcThresholds = slice("const WARN_FAILURES", "/** Human \"34 s\"");
const srcCountdown  = slice("function formatCountdown(", "\n/** Repaint the readout");
const srcRepaint    = slice("function repaintRateLimitLine(", "\nfunction updateRateLimitLine(");
if (!srcThresholds || !srcCountdown || !srcRepaint) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

const PRELUDE = `
// The app calls toLocaleString() with no locale, which is the VIEWER's:
// "180,000" on an en-US Mac, "180 000" (no-break space) on a Swedish Windows
// box. What the assertions below are about is that the number is GROUPED, not
// which separator a machine prefers, so pin the locale here. Which locale the
// app itself should use is an open question, not one this test may answer:
// src/main.ts has three conventions live at once (18 bare toLocaleString, one
// pinned to en-US with the commas swapped for spaces, and fmtSummaryAmount
// with no grouping at all).
const _toLocaleString = Number.prototype.toLocaleString;
(Number.prototype as any).toLocaleString = function (l?: any, o?: any) {
  return _toLocaleString.call(this, l ?? "en-US", o);
};
const classes = new Set<string>();
const rateLimitLine: any = {
  textContent: "", hidden: true,
  classList: {
    add: (...c: string[]) => c.forEach(x => classes.add(x)),
    remove: (...c: string[]) => c.forEach(x => classes.delete(x)),
    toggle: (c: string, on: boolean) => { on ? classes.add(c) : classes.delete(c); },
  },
};
let rateLimitState: any = null;
let rateLimitSeenAt = 0;
// The REAL strings, so errorLabel's "is there a translation for this class?"
// check behaves as it does in the app — and so a missing i18n key fails here
// rather than shipping as a bare exception name.
const STRINGS: any = JSON.parse(fs.readFileSync(
  path.join(process.argv[2], "src/i18n/locales/en.json"), "utf8"));
function t(k: string, p?: any): string {
  const s = STRINGS[k];
  if (s === undefined) return p ? k + "|" + JSON.stringify(p) : k;
  return p ? k + "|" + JSON.stringify(p) + "|" + s : s;
}
function providerLabel(p: string): string { return p; }
`;

const HARNESS = `
const OUT: any = {};
const HEALTHY = {
  provider: "openai", tightest: "tokens",
  tokens: { remaining: 1_987_645, limit: 2_000_000 },
};

function paint(extra: any) {
  classes.clear();
  rateLimitState = { ...HEALTHY, ...extra };
  rateLimitSeenAt = Date.now();
  repaintRateLimitLine();
  return { text: rateLimitLine.textContent, hidden: rateLimitLine.hidden,
           classes: [...classes].sort() };
}

OUT.thresholds = { warn: WARN_FAILURES, stall: STALL_FAILURES };

// Healthy AND roomy: §3a hides the line entirely. "1 987 645 of 2 000 000
// tokens left this minute" only ever means "fine", and it cost three lines of
// a 148px column to say so.
OUT.healthy = paint({});

// Healthy but TIGHT — under the same 20% at which the adaptive brake starts
// pacing calls, which is the point the number starts explaining something.
OUT.tight = paint({ tokens: { remaining: 180_000, limit: 2_000_000 } });

// One failure is weather, not a pattern — the reading is unchanged.
OUT.one_failure = paint({ consecutive_failures: 1, last_error: "Timeout" });

// THE MEASURED CASE: failing, and full of headroom. The headroom must lose.
OUT.failing = paint({ consecutive_failures: 3, last_error: "Timeout" });

// …including while it sits in the retry sleep, which used to outrank headroom
// and would otherwise now hide the more specific message.
OUT.failing_while_waiting = paint({
  consecutive_failures: 3, last_error: "Timeout",
  waiting_seconds: 30, waiting_is_rate_limit: false,
});

// A streak long enough to be a stall says what to DO about it.
OUT.stalled = paint({ consecutive_failures: 5, last_error: "Timeout" });

// An error class with no translation still reaches the user as itself.
OUT.unknown_error = paint({ consecutive_failures: 3, last_error: "WeirdError" });

// A recovered run goes quiet again.
OUT.recovered = paint({ consecutive_failures: 0, last_error: null });

// A rate limit is still a rate limit: the wait message wins when nothing is
// failing outright, which is the behaviour that already existed.
OUT.rate_limited_wait = paint({ waiting_seconds: 45, waiting_is_rate_limit: true });

console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, srcThresholds, srcCountdown, srcRepaint, HARNESS].join("\n"), {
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
def line(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("rldrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_a_roomy_run_says_nothing_at_all(line) -> None:
    """§3a. Above the brake's threshold the headroom number can only say
    "fine", and it said it in three lines of a 148px column."""
    assert line["healthy"]["hidden"] is True


def test_a_tight_quota_still_shows_the_headroom(line) -> None:
    """…and below it the same number is the explanation for why the run just
    got slower, which is the one moment it is worth the space."""
    assert line["tight"]["hidden"] is False
    assert line["tight"]["text"].startswith("rateLimit.tokens")
    assert "180,000" in line["tight"]["text"]
    assert "is-tight" in line["tight"]["classes"]


def test_a_single_failure_is_not_an_alarm(line) -> None:
    """One timeout against a frontier API is ordinary weather, and a warning
    that fires on it would be trained away within a book."""
    assert line["one_failure"]["hidden"] is True, "one blip is not an alarm"


def test_the_measured_case_stops_showing_the_reassuring_number(line) -> None:
    """The whole point. Three failures in a row with 99% of the quota free:
    the quota is not the story."""
    got = line["failing"]["text"]
    assert got.startswith("rateLimit.failingWithReason"), got
    assert "1987645" not in got.replace(" ", "")
    # Resolved through the real en.json: "Timeout" reaches the user as words.
    assert '"reason":"timed out"' in got, got


def test_the_streak_outranks_the_retry_wait_too(line) -> None:
    """The wait message is more specific than headroom and less specific than
    "nothing has answered in three calls". Without this the alarm would still
    be invisible for the part of the cycle spent sleeping."""
    assert line["failing_while_waiting"]["text"].startswith("rateLimit.failingWithReason")


def test_a_stall_says_what_the_user_can_do(line) -> None:
    """The only message on this screen that names an action. It is also the
    only one that admits the calls may be costing money."""
    assert line["stalled"]["text"].startswith("rateLimit.stalled")
    assert "is-tight" in line["stalled"]["classes"], "and it looks urgent"
    assert "is-tight" not in line["failing"]["classes"], "a warning does not"


def test_an_untranslated_error_class_still_reaches_the_user(line) -> None:
    """`errorLabel` falls through to the class name. Not prose — but it is the
    string that can be pasted into a search, which beats hiding it."""
    assert "WeirdError" in line["unknown_error"]["text"]


def test_a_recovered_run_goes_quiet(line) -> None:
    """The streak describes now. A run that starts answering again must stop
    being accused — and with a roomy quota (§3a) it says nothing at all."""
    assert line["recovered"]["hidden"] is True


def test_a_plain_rate_limit_wait_is_unaffected(line) -> None:
    """Nothing failed — the provider asked us to slow down and we are. That
    message existed and keeps winning over headroom."""
    assert line["rate_limited_wait"]["text"].startswith("rateLimit.waitingQuota")


def test_the_thresholds_are_counted_in_calls(line) -> None:
    """Pinned so a later 'improvement' to minutes has to argue with the local
    model, which legitimately spends twenty of them on one chapter."""
    assert line["thresholds"] == {"warn": 2, "stall": 5}
