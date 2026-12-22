// Full-page screenshots of the Translate view — both of its modes, and the
// three screens a run can end on — as the evidence step of a Translate change
// (docs/investigations/translate-redesign.md).
//
//   npm run dev                                    # the harness must be serving
//   node dev/shoot-translate.mjs <outDir>          # every shot, light and dark
//   node dev/shoot-translate.mjs <outDir> picked running-batch:dark
//
// The sibling of dev/shoot-stats.mjs, and the same machinery: headless Chrome
// over raw CDP (Node 22+ has a global WebSocket, so no puppeteer), dark set
// through Emulation BEFORE the reload because a live theme flip does not
// repaint custom-property-derived colours, JPEG at quality 78 downscaled to
// 1100px because this is evidence at a point in time and not a regression
// baseline.
//
// What is different here, and why this could not be shoot-stats with another
// list of scenarios: Stats is a tab you click, and Translate is a machine you
// drive. Every shot below runs a `prep` step against `window.__libyxHarness` —
// pick the book, press Start, walk the chapters, fail the run — because the
// states worth photographing are the ones that only exist as the consequence of
// having done something. The harness methods are documented in dev/README.md.
//
// Dev-only, like everything under dev/: never imported by the app.
import { spawn, execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const CHROME = process.env.CHROME
  ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const PORT = 9334;
const W = 1440;

const outDir = process.argv[2];
if (!outDir) {
  console.error("usage: node dev/shoot-translate.mjs <outDir> [shot[:dark] ...]");
  process.exit(2);
}
mkdirSync(outDir, { recursive: true });

const boot = readFileSync(`${REPO}/dev/harness-boot.ts`, "utf8");
const SCENARIO_KEY = boot.match(/SCENARIO_KEY\s*=\s*"([^"]+)"/)?.[1];
if (!SCENARIO_KEY) throw new Error("SCENARIO_KEY not found in harness-boot.ts");

/** Pick the scenario's book and wait for the assessment that prices it. */
const PICK = `
  document.getElementById("pick-btn").click();
  await until(() => !document.getElementById("s-file-ready").hidden);
  await until(() => !!document.getElementById("start-hint-text").textContent);`;

/** Open the glossary section and turn on the two paid passes. Read-then-click,
 *  never a blind click: the section's open/closed state is remembered in
 *  localStorage, so a bare click on the disclosure closes it as often as it
 *  opens it — and the toggles inside a closed section take no clicks at all. */
const GLOSSARY_ON = `
  const sec = document.getElementById("glossary-section");
  if (sec.classList.contains("is-collapsed")) document.getElementById("glossary-disclosure-btn").click();
  await sleep(200);
  for (const id of ["glossary-toggle", "deep-analysis-toggle"]) {
    const box = document.getElementById(id);
    if (!box.checked) box.click();
    await sleep(150);
  }`;

const SHOTS = {
  // ── Configuration mode ───────────────────────────────────────────────────
  "idle":      { scenario: "translate-ready", prep: `` },
  "picked":    { scenario: "translate-ready", prep: PICK },
  "picked-options": {
    scenario: "translate-ready",
    prep: PICK + GLOSSARY_ON + `
      document.getElementById("start-hint-text").click();
      await sleep(300);`,
  },
  "openai-high": {
    scenario: "translate-ready",
    model: "gpt-5.6-luna",
    prep: PICK + `
      document.querySelector('input[name=openai-reasoning-card][value=high]')?.click();
      await sleep(400);`,
  },
  "long":      { scenario: "translate-long", prep: PICK },
  "big":       { scenario: "translate-big", model: "claude-opus-4-8", prep: PICK },
  "blocked":   { scenario: "translate-blocked", prep: PICK },
  "free":      { scenario: "translate-quotes", model: "gemini/gemini-3.6-flash", prep: PICK },

  // ── Running mode ─────────────────────────────────────────────────────────
  "running-realtime": {
    scenario: "translate-ready",
    prep: `
      await __libyxHarness.start({ mode: "realtime" });
      for (let n = 1; n <= 7; n++) __libyxHarness.progress(n);
      await sleep(600);`,
  },
  "running-batch": {
    scenario: "translate-ready",
    prep: GLOSSARY_ON + `
      await __libyxHarness.start({ mode: "batch" });
      __libyxHarness.stage("batch_polling");
      // The box is repainted by the app's own 30-second poll, not by the event
      // — that is the real cadence and the harness does not fake it, so this is
      // the one shot that has to wait for it.
      await until(() => !document.getElementById("batch-progress-box").hidden, 40000);
      await sleep(400);`,
  },
  "running-over-estimate": {
    scenario: "translate-ready",
    prep: `
      await __libyxHarness.start({ mode: "realtime" });
      const j = await import("/dev/fixtures/jobs.ts");
      for (let n = 1; n <= 6; n++) __libyxHarness.progress(n);
      __libyxHarness.fail({ ...j.progressAt(7), status: "running", cost_usd: 4.9, failed_indices: [5] });
      await sleep(600);`,
  },

  // ── The three ends ───────────────────────────────────────────────────────
  "completed": {
    scenario: "translate-failed",
    prep: `
      await __libyxHarness.start({ mode: "realtime" });
      for (let n = 1; n <= 12; n++) __libyxHarness.progress(n);
      const j = await import("/dev/fixtures/jobs.ts");
      __libyxHarness.fail(j.completedJob);
      await until(() => !document.getElementById("s-result").hidden);
      await sleep(800);`,
  },
  "failed": {
    scenario: "translate-failed",
    prep: `
      await __libyxHarness.start({ mode: "realtime" });
      for (let n = 1; n <= 7; n++) __libyxHarness.progress(n);
      __libyxHarness.fail();
      await until(() => !document.getElementById("s-result").hidden);
      await until(() => !document.getElementById("run-debrief").hidden, 4000);
      await sleep(400);`,
  },
  "failed-recoverable": {
    scenario: "translate-failed",
    prep: `
      await __libyxHarness.start({ mode: "realtime" });
      for (let n = 1; n <= 7; n++) __libyxHarness.progress(n);
      const j = await import("/dev/fixtures/jobs.ts");
      __libyxHarness.fail(j.recoverableFailedJob);
      await until(() => !document.getElementById("s-result").hidden);
      await until(() => !document.getElementById("run-debrief").hidden, 4000);
      await sleep(400);`,
  },
};

let shots = process.argv.slice(3);
if (shots.length === 0) shots = Object.keys(SHOTS).flatMap(n => [n, `${n}:dark`]);

const profile = `${outDir}/.chrome-profile`;
const sleep = ms => new Promise(r => setTimeout(r, ms));

let chrome = null;
function startChrome() {
  chrome = spawn(CHROME, [
    "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
    `--window-size=${W},2400`, "--hide-scrollbars", "--no-first-run", "about:blank",
  ], { stdio: "ignore" });
}
function stopChrome() {
  chrome?.kill();
  chrome = null;
}

async function targets() {
  for (let i = 0; i < 50; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/list`);
      return await r.json();
    } catch { await sleep(200); }
  }
  throw new Error("chrome did not come up");
}

// ── One Chrome per shot ────────────────────────────────────────────────────
//
// Not fastidiousness, and not the first thing tried. Driven through one reused
// page this script died partway through the set every time: around the seventh
// shot `Runtime.evaluate` stopped being answered — on the localStorage write,
// before any prep had run — and shortly after that the debugging port refused
// connections outright. The renderer was not wedged, it was gone; twenty-six
// app boots with their tickers, observers and full-page captures through one
// browser is more than it survived.
//
// A fresh TAB per shot was the cheaper fix and did not hold: a crash takes the
// browser with it when the crashing tab is the only one. A process per shot
// costs about four seconds and makes every shot independent of the last,
// including of the last one's crash.
let seq = 0;
let pending = new Map();
let ws;
function send(method, params = {}) {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((res, rej) => pending.set(id, { res, rej }));
}

/** Attach to a target's page session, replacing whatever this script was
 *  driving before. */
async function attach(wsUrl) {
  ws?.close();
  pending = new Map();
  ws = new WebSocket(wsUrl);
  await new Promise(r => ws.addEventListener("open", r));
  ws.addEventListener("message", ev => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(m.error.message)) : p.res(m.result);
    }
  });
  await send("Page.enable");
  await send("Runtime.enable");
}

/** Start a browser and attach to its first page. */
async function freshBrowser() {
  stopChrome();
  await sleep(400);
  startChrome();
  const page = (await targets()).find(t => t.type === "page");
  if (!page) throw new Error("chrome came up with no page");
  await attach(page.webSocketDebuggerUrl);
}
// `timeout` is not belt-and-braces: a prep step that waits on a condition the
// page will never reach leaves `Runtime.evaluate`'s promise unsettled forever,
// and Node exits with "unsettled top-level await" naming this file rather than
// the shot. One shot that cannot be taken must not cost the other twenty-five.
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

    // Two attempts. The prep timeouts that survive per-shot isolation are
    // intermittent rather than reproducible — the same shot that fails in a
    // set passes on its own — so a retry is what tells "this state cannot be
    // driven" apart from "that one was unlucky", and only the first is worth a
    // reader's attention.
    for (let attempt = 1; attempt <= 2; attempt++) {
    try {
    await freshBrowser();
    await send("Emulation.setDeviceMetricsOverride",
      { width: W, height: 1000, deviceScaleFactor: 1, mobile: false });
    await send("Emulation.setEmulatedMedia",
      { features: [{ name: "prefers-color-scheme", value: theme }] });
    // The app once to own the origin, so localStorage can be written for it,
    // then again so boot reads what was written.
    await send("Page.navigate", { url: "http://localhost:1420/" });
    await sleep(2500);
    await evaluate(`
      sessionStorage.setItem(${JSON.stringify(SCENARIO_KEY)}, ${JSON.stringify(shot.scenario)});
      for (const k of Object.keys(localStorage)) if (k.startsWith("libyx.")) localStorage.removeItem(k);
      for (const k of ["libyx.termsAcceptedV1","libyx.libraryIntroSeen","libyx.whatsNewV1Seen","libyx.onboardingCompleted"]) localStorage.setItem(k, "1");
      ${shot.model ? `localStorage.setItem("libyx.translateModel", ${JSON.stringify(shot.model)});` : ""}
      "ok"`);
    await send("Page.navigate", { url: "http://localhost:1420/" });
    await sleep(3000);

    // `until` waits on a WALL-CLOCK deadline rather than a count of sleeps: a
    // headless tab clamps setTimeout, and counting iterations turns an
    // 8-second wait into a minute of them.
    try {
      await evaluate(`(async () => {
      for (const d of document.querySelectorAll("dialog[open]")) d.close();
      const sleep = ms => new Promise(r => setTimeout(r, ms));
      const until = async (ok, ms = 8000) => {
        const deadline = Date.now() + ms;
        while (Date.now() < deadline) { if (ok()) return true; await sleep(100); }
        return ok();
      };
        ${shot.prep}
        return "prepped";
      })()`);
    } catch (e) {
      console.error(`${name}:${theme} — prep failed: ${e.message}`);
      throw e;   // handled by the per-shot catch below, which skips this shot
    }
    await sleep(1200);

    const h = await evaluate(`Math.max(document.documentElement.scrollHeight, 700)`);
    await send("Emulation.setDeviceMetricsOverride",
      { width: W, height: h, deviceScaleFactor: 1, mobile: false });
    await sleep(600);

    const info = await evaluate(`({
      scenario: __libyxHarness.current(), h: ${h},
      screen: !document.getElementById("s-progress").hidden ? "running"
            : !document.getElementById("s-result").hidden ? "result"
            : !document.getElementById("translate-layout").hidden ? "config" : "?",
      figure: document.getElementById("start-hint-text")?.textContent ?? "",
      // offsetParent, not \`hidden\`: every one of these buttons is un-hidden in
      // its own right while the whole result screen is hidden around it, so a
      // \`hidden\` check reports a primary on the configuration screen.
      primaries: [...document.querySelectorAll("#s-result .btn-primary")]
        .filter(b => b.offsetParent !== null).map(b => b.id),
      theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
    })`);

    const cap = await send("Page.captureScreenshot",
      { format: "png", captureBeyondViewport: true });
    const base = `translate--${name}${theme === "dark" ? "--dark" : ""}`;
    const png = `${outDir}/${base}.png`;
    writeFileSync(png, Buffer.from(cap.data, "base64"));
    execFileSync("sips", ["-s", "format", "jpeg", "-s", "formatOptions", "78",
      "-Z", "1100", png, "--out", `${outDir}/${base}.jpg`], { stdio: "ignore" });
    execFileSync("rm", [png]);
    console.log(base, JSON.stringify(info));
    break;
    } catch (e) {
      // One shot that cannot be taken must not cost the others. The next
      // attempt gets its own browser, so nothing here leaks forward — not a
      // wedged renderer and not a dead one.
      const label = `${name}${theme === "dark" ? " (dark)" : ""}`;
      if (attempt === 1) console.error(`retrying ${label}: ${e.message}`);
      else console.error(`SKIPPED ${label}: ${e.message}`);
    }
    }
  }
} finally {
  ws?.close();
  stopChrome();
  await sleep(800);
  try { execFileSync("rm", ["-rf", profile]); } catch { /* leftover profile is harmless */ }
}
