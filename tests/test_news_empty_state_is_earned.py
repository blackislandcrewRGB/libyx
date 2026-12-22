"""The News panel may not say "nothing to report" before it has looked.

FIELD REPORT 2026-09-02: a published, unexpired, provider-matching news item
"disappeared after being read". It had not. The panel renders `_newsItems`,
and that array is empty until the fetch scheduled 4.2 s after boot completes —
a fetch that may then take up to 10 s. Opening News inside that window rendered
"Nothing to report right now.", which is a claim about the feed made before the
feed had been read.

The window is not only a launch-time curiosity: changing the interface language
HARD-RELOADS the frontend (src/i18n/index.ts wireLangSwitcher — module-level
t() lookup tables are built once at boot), so it reopens on every language
switch. That is what made it look like reading an item removed it.

Two things are pinned: that reading an item never removes it (the actual
question the field report asked), and that the three states — not asked,
asked-and-empty, asked-and-failed — no longer render as one sentence.

Behavioural: renderNews and the read-marker are sliced out of `src/main.ts`,
transpiled and driven against stub DOM. A grep for "_newsLoaded" would pass on
a version that sets the flag and never reads it.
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
const srcRender = slice("function renderNews(", "\n/** Advance the read marker");
const srcMark   = slice("function markNewsSeen(", "\n// Rides the same post-launch");
if (!srcRender || !srcMark) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

const PRELUDE = `
type NewsItem = any;
const mk = (id: string, hidden: boolean) => ({ id, hidden, children: [] as any[] });
const newsList: any = { kids: [] as any[], replaceChildren() { this.kids = []; },
                        append(x: any) { this.kids.push(x); } };
const newsEmpty: any   = mk("empty", true);
const newsOffline: any = mk("offline", true);
const newsLoadingEl: any = mk("loading", true);
const newsBadge: any   = mk("badge", true);
let _newsItems: NewsItem[] = [];
let _newsFromCache = false;
let _newsLoaded = false;
let _newsSeenAt = 0;
function t(k: string): string { return k; }
function _newsText(m: any): string { return (m && (m.en ?? "")) || ""; }
function _newsDate(e: number): string { return String(e); }
function openUrl(u: string): Promise<void> { return Promise.resolve(); }
function invoke(cmd: string, args?: any): Promise<any> { return Promise.resolve(0); }
const NEWS_SEEN_PREF = "newsLastSeenAt";
// renderNews paints the provider-status section before its own list. That
// section is a separate surface with its own tests
// (test_provider_status_panel.py); stubbed here so this file keeps testing the
// one thing it is about — that the panel does not answer before it has asked.
function renderProviderStatus(): void {}
const document: any = {
  createElement: (tag: string) => ({
    tag, className: "", textContent: "", type: "",
    classList: { _s: new Set<string>(),
                 add(...c: string[]) { c.forEach(x => this._s.add(x)); } },
    kids: [] as any[],
    append(...x: any[]) { this.kids.push(...x); },
    addEventListener() {},
  }),
};
`;

const HARNESS = `
const OUT: any = {};
const ITEM = { id: "a", published_at: "2026-09-01T09:00:00Z", expires_at: null,
               severity: "issue", providers: ["openai"], min_app_version: null,
               max_app_version: null, title: { en: "OpenAI batch jobs are failing" },
               body: { en: "..." }, link: null, published_epoch: 1_787_000_000 };

function paint() {
  renderNews();
  return { empty: newsEmpty.hidden === false, loading: newsLoadingEl.hidden === false,
           offline: newsOffline.hidden === false, rows: newsList.kids.length,
           unread: newsList.kids.filter((k: any) => k.classList._s.has("news-item-unread")).length };
}

// 1. THE BUG: the boot window, before any fetch has completed.
_newsLoaded = false; _newsItems = []; _newsFromCache = false;
OUT.before_fetch = paint();

// 2. The fetch landed and the feed really is empty. NOW the sentence is true.
_newsLoaded = true; _newsItems = [];
OUT.after_fetch_empty = paint();

// 3. The field report's actual case: one item, never read.
_newsItems = [ITEM]; _newsSeenAt = 0;
OUT.unread_item = paint();

// 4. …and the same item AFTER reading it. The question the report asked.
markNewsSeen();
OUT.seen_at_after_read = _newsSeenAt;
OUT.after_read = paint();

// 5. Offline notice belongs to a completed load, not to the boot window.
_newsFromCache = true;
_newsLoaded = false;
OUT.offline_before_fetch = paint();
_newsLoaded = true;
OUT.offline_after_fetch = paint();

console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, srcRender, srcMark, HARNESS].join("\n"), {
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
def news(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("newsdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_the_panel_does_not_answer_before_it_has_asked(news) -> None:
    """The measured defect. Open News inside the boot window — or right after a
    language switch, which reloads the frontend — and this was the sentence."""
    got = news["before_fetch"]
    assert got["empty"] is False, "claimed there was no news before fetching any"
    assert got["loading"] is True


def test_an_empty_feed_still_says_so_once_it_has_been_read(news) -> None:
    """The fix must not turn the empty state into a permanent spinner: when the
    answer is genuinely 'nothing', that is what the panel says."""
    assert news["after_fetch_empty"] == {
        "empty": True, "loading": False, "offline": False, "rows": 0, "unread": 0}


def test_an_item_shows_and_is_marked_unread(news) -> None:
    assert news["unread_item"]["rows"] == 1
    assert news["unread_item"]["unread"] == 1
    assert news["unread_item"]["empty"] is False


def test_reading_an_item_does_not_remove_it(news) -> None:
    """The question the field report actually asked. Reading advances the read
    marker and drops the dot — the item stays until it expires."""
    assert news["seen_at_after_read"] == 1_787_000_000
    assert news["after_read"]["rows"] == 1, "the item vanished on being read"
    assert news["after_read"]["unread"] == 0, "…but it should stop being bold"
    assert news["after_read"]["empty"] is False


def test_the_offline_notice_waits_for_the_load_too(news) -> None:
    """It says "this list may be out of date", which is a claim about a list
    that does not exist yet during the boot window."""
    assert news["offline_before_fetch"]["offline"] is False
    assert news["offline_after_fetch"]["offline"] is True
