// Full-page screenshots of the Library view — both of its modes, at the three
// sizes a collection view has to hold — as the evidence step of a Library
// change (docs/investigations/library-redesign.md).
//
//   npm run dev                                    # the harness must be serving
//   node dev/shoot-library.mjs <outDir>            # every shot, light and dark
//   node dev/shoot-library.mjs <outDir> big shelf:dark
//
// The sibling of dev/shoot-translate.mjs and dev/shoot-stats.mjs, and the same
// machinery: headless Chrome over raw CDP (Node 22+ has a global WebSocket, so
// no puppeteer), dark set through Emulation BEFORE the reload because a live
// theme flip does not repaint custom-property-derived colours, JPEG at quality
// 78 downscaled to 1100px because this is evidence at a point in time and not a
// regression baseline, one Chrome process per shot because twenty-eight app
// boots through one browser is more than it survives.
//
// What is different here: a Library shot is a SIZE as much as a state, and the
// biggest one cannot be captured whole. A 25,000px page carrying three hundred
// data-URL jackets never answers `Page.captureScreenshot` with
// captureBeyondViewport — the first run of this script hung there and exited on
// an unsettled await — so a shot with `maxH` is clipped to that height and
// captured as a viewport, and every capture has the same timeout every evaluate
// has.
//
// Dev-only, like everything under dev/: never imported by the app.
import { spawn, execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";

const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PORT = 9335;
const W = 1440;
const outDir = process.argv[2];
if (!outDir) {
  console.error("usage: node dev/shoot-library.mjs <outDir> [shot[:dark] ...]");
  process.exit(2);
}
/** Filename stem. `LIBRARY_SHOT_PREFIX=before` takes the same set against a
 *  checkout of the old view, which is what makes a pair comparable. */
const PREFIX = process.env.LIBRARY_SHOT_PREFIX ?? "library";
mkdirSync(outDir, { recursive: true });
const SCENARIO_KEY = "libyx.harness.scenario";

const LIB = `
  document.getElementById("tab-library").click();
  await until(() => !document.getElementById("view-library").hidden);
  await sleep(1200);`;

const SHELF = `
  document.getElementById("library-view-shelf").click();
  await sleep(900);`;

const SHOTS = {
  // ── Twelve books: the size the view was drawn at ─────────────────────────
  "list":         { scenario: "library", prep: LIB },
  "list-detail":  { scenario: "library", prep: LIB + `
    document.querySelectorAll(".library-row-select")[8].click(); await sleep(900);` },
  "list-recover": { scenario: "library", prep: LIB + `
    document.querySelectorAll(".library-row-select")[7].click(); await sleep(900);` },
  "shelf":        { scenario: "library", prep: LIB + SHELF },
  "shelf-detail": { scenario: "library", prep: LIB + SHELF + `
    document.querySelectorAll(".library-book")[8].click(); await sleep(900);` },
  "filter-on":    { scenario: "library", prep: LIB + `
    document.querySelectorAll(".library-chip")[1].click(); await sleep(600);` },
  "search-nomatch": { scenario: "library", prep: LIB + `
    const i = document.getElementById("library-search"); i.value = "zzzz";
    i.dispatchEvent(new Event("input", {bubbles:true})); await sleep(600);` },

  // ── The sorts, which is where the landmarks are ──────────────────────────
  "by-title":  { scenario: "library-big", maxH: 2600, prep: LIB + `
    const s = document.getElementById("library-sort"); s.value = "title";
    s.dispatchEvent(new Event("change", {bubbles:true})); await sleep(900);` },
  "by-author": { scenario: "library-big", maxH: 2600, prep: LIB + `
    const s = document.getElementById("library-sort"); s.value = "author";
    s.dispatchEvent(new Event("change", {bubbles:true})); await sleep(900);` },

  // ── Zero, and first run ──────────────────────────────────────────────────
  "empty":     { scenario: "library-empty", prep: LIB },
  "first-run": { scenario: "first-run", gates: false, prep: `
    document.getElementById("tab-library").click(); await sleep(1500);` },

  // ── A run in flight, which no fixture reached before ─────────────────────
  "running": { scenario: "library-running", prep: LIB },
  "batch":   { scenario: "library-batch", prep: LIB + `
    document.querySelectorAll(".library-row-select")[0].click(); await sleep(900);` },

  // ── Loading, which the app had no answer for at all ──────────────────────
  //
  // Two shots, and they are two states rather than one: the first load has
  // nothing to keep and draws placeholders; a reload keeps its rows and dims
  // them. `library-slow` answers list_library 2.5 s late so both can be caught.
  "loading":   { scenario: "library-slow", settle: 0, prep: `
    document.getElementById("tab-library").click(); await sleep(700);` },
  "reloading": { scenario: "library-slow", settle: 0, prep: `
    document.getElementById("tab-library").click();
    await until(() => document.querySelectorAll(".library-row:not(.is-placeholder)").length > 0, 12000);
    document.getElementById("library-refresh-btn").click(); await sleep(700);` },
  // Jackets that arrive a second or two late, so the generated ones are on
  // screen next to the real ones — which is what the lazy sweep looks like
  // while it is working.
  "covers-loading": { scenario: "library-slow-covers", maxH: 2200, prep: LIB },

  // ── Three hundred, which is the size it has to survive ───────────────────
  "big":        { scenario: "library-big", maxH: 3000, prep: LIB },
  "big-shelf":  { scenario: "library-big", maxH: 3000, prep: LIB + SHELF },
  "big-filter": { scenario: "library-big", maxH: 3000, prep: LIB + `
    document.querySelectorAll(".library-chip")[3].click(); await sleep(900);` },

  // ── Narrow, where the pane goes under the list ───────────────────────────
  "narrow": { scenario: "library", width: 860, prep: LIB + `
    document.querySelectorAll(".library-row-select")[8].click(); await sleep(900);` },
};

let shots = process.argv.slice(3);
if (shots.length === 0) shots = Object.keys(SHOTS).flatMap(n => [n, `${n}:dark`]);
const profile = `${outDir}/.chrome-profile`;
const sleep = ms => new Promise(r => setTimeout(r, ms));
let chrome = null, ws, seq = 0, pending = new Map();
function startChrome(w) {
  chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
    `--window-size=${w},2400`, "--hide-scrollbars", "--no-first-run", "about:blank"], { stdio: "ignore" });
}
function stopChrome() { chrome?.kill(); chrome = null; }
async function targets() {
  for (let i = 0; i < 50; i++) { try { return await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); } catch { await sleep(200); } }
  throw new Error("chrome did not come up");
}
function send(method, params = {}) {
  const id = ++seq; ws.send(JSON.stringify({ id, method, params }));
  return new Promise((res, rej) => pending.set(id, { res, rej }));
}
async function attach(url) {
  ws?.close(); pending = new Map(); ws = new WebSocket(url);
  await new Promise(r => ws.addEventListener("open", r));
  ws.addEventListener("message", ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); } });
  await send("Page.enable"); await send("Runtime.enable");
}
async function freshBrowser(w) {
  stopChrome(); await sleep(400); startChrome(w);
  const page = (await targets()).find(t => t.type === "page");
  await attach(page.webSocketDebuggerUrl);
}
const evaluate = async (expr, timeout = 60_000) => {
  const r = await Promise.race([
    send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }),
    new Promise((_, rej) => setTimeout(() => rej(new Error("evaluate timed out")), timeout)),
  ]);
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
};

try {
  for (const spec of shots) {
    const [name, theme = "light"] = spec.split(":");
    const shot = SHOTS[name];
    if (!shot) { console.error(`unknown shot ${name}`); continue; }
    const w = shot.width ?? W;
    for (let attempt = 1; attempt <= 2; attempt++) {
      try {
        await freshBrowser(w);
        await send("Emulation.setDeviceMetricsOverride", { width: w, height: 1000, deviceScaleFactor: 1, mobile: false });
        await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });
        await send("Page.navigate", { url: "http://localhost:1420/" });
        await sleep(2500);
        await evaluate(`
          sessionStorage.setItem(${JSON.stringify(SCENARIO_KEY)}, ${JSON.stringify(shot.scenario)});
          for (const k of Object.keys(localStorage)) if (k.startsWith("libyx.")) localStorage.removeItem(k);
          ${shot.gates === false ? "" : `for (const k of ["libyx.termsAcceptedV1","libyx.libraryIntroSeen","libyx.whatsNewV1Seen","libyx.onboardingCompleted"]) localStorage.setItem(k, "1");`}
          "ok"`);
        await send("Page.navigate", { url: "http://localhost:1420/" });
        await sleep(3000);
        await evaluate(`(async () => {
          ${shot.gates === false ? "" : `for (const d of document.querySelectorAll("dialog[open]")) d.close();`}
          const sleep = ms => new Promise(r => setTimeout(r, ms));
          const until = async (ok, ms = 8000) => { const deadline = Date.now() + ms; while (Date.now() < deadline) { if (ok()) return true; await sleep(100); } return ok(); };
          ${shot.prep}
          return "prepped";
        })()`);
        // A loading shot is the one kind that cannot wait for the page to
        // settle — settling is the state ending. `settle: 0` captures it where
        // the prep left it.
        await sleep(shot.settle ?? 1200);
        const full = await evaluate(`Math.max(document.documentElement.scrollHeight, 700)`);
        const h = Math.min(full, shot.maxH ?? 6000);
        await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
        await sleep(shot.settle === 0 ? 120 : 600);
        const info = await evaluate(`(() => {
          const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
          const r = el => el ? Math.round(el.getBoundingClientRect().width) : null;
          const busy = $("#library-list").getAttribute("aria-busy") === "true";
          return { scenario: __libyxHarness.current(), fullH: ${full}, rows: $$(".library-row").length, books: $$(".library-book").length,
            paneW: r($("#library-detail")), mainW: r($(".library-sheet-main")), cols: getComputedStyle($("#library-sheet")).gridTemplateColumns,
            selShadow: $(".library-row.is-sel") ? getComputedStyle($(".library-row.is-sel")).boxShadow : null,
            qaBars: $$(".library-row-actions").length, // must stay 0: the row carries no buttons
            rowH: $(".library-row") ? Math.round($(".library-row").getBoundingClientRect().height) : null,
            perShelfRow: (() => { const b = $$(".library-book"); if (!b.length) return null; const y0 = Math.round(b[0].getBoundingClientRect().y); return b.filter(x => Math.round(x.getBoundingClientRect().y) === y0).length; })(),
            jackets: $$("#library-list img, #library-shelf img").length,
            placeholders: $$(".library-row.is-placeholder").length,
            busy: $("#library-list").getAttribute("aria-busy"),
            headings: $$(".library-month").length,
            marks: $$(".library-book-state.is-marked").length,
            dialogs: $$("dialog[open]").map(d => d.id), chips: $$(".library-chip").length, chipsH: $("#library-chips").getBoundingClientRect().height | 0,
            // Synchronous: applyLibraryControls runs inside the dispatch, so no
            // timer (and no background-tab clamp) is in the measurement.
            // Both probes DRIVE the view, and a probe that drives a view
            // destroys any state that is not a function of the data: they call
            // applyLibraryControls, which rebuilds the list from the books it
            // holds — none, during a first load — so the loading shot measured
            // seven placeholders and then photographed the empty state the
            // probe had just put there. Skipped while the view is working,
            // which is the only time it matters.
            // (No backticks in this comment: it lives inside a template
            // literal, and one would end it.)
            searchMs: busy ? null : (() => { const i = $("#library-search"); if (!i || i.hidden) return null; i.value = "e"; const t = performance.now(); i.dispatchEvent(new Event("input", {bubbles:true})); const d = performance.now() - t; i.value = ""; i.dispatchEvent(new Event("input", {bubbles:true})); return +d.toFixed(1); })(),
            sortMs: busy ? null : (() => { const s = $("#library-sort"); if (!s) return null; s.value = "title"; const t = performance.now(); s.dispatchEvent(new Event("change", {bubbles:true})); const d = performance.now() - t; s.value = "recent"; s.dispatchEvent(new Event("change", {bubbles:true})); return +d.toFixed(1); })(),
            theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light" };
        })()`);
        const base = `${PREFIX}--${name}${theme === "dark" ? "--dark" : ""}`;
        console.log(base, JSON.stringify(info));
        // A 35,000px page with 300 data-URL jackets never answered a
        // beyond-viewport capture (the first run of this script exited on an
        // unsettled await here). Capped pages capture the viewport only, and
        // the capture itself gets the same timeout every evaluate has.
        const cap = await Promise.race([
          send("Page.captureScreenshot", { format: "png", captureBeyondViewport: h === full, clip: { x: 0, y: 0, width: w, height: h, scale: 1 } }),
          new Promise((_, rej) => setTimeout(() => rej(new Error("capture timed out")), 90_000)),
        ]);
        const png = `${outDir}/${base}.png`;
        writeFileSync(png, Buffer.from(cap.data, "base64"));
        execFileSync("sips", ["-s", "format", "jpeg", "-s", "formatOptions", "78", "-Z", "1100", png, "--out", `${outDir}/${base}.jpg`], { stdio: "ignore" });
        execFileSync("rm", [png]);
        break;
      } catch (e) {
        if (attempt === 1) console.error(`retrying ${name}:${theme}: ${e.message}`);
        else console.error(`SKIPPED ${name}:${theme}: ${e.message}`);
      }
    }
  }
} finally {
  ws?.close(); stopChrome(); await sleep(800);
  try { execFileSync("rm", ["-rf", profile]); } catch {}
}
