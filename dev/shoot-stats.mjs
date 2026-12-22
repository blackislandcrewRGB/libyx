// Full-page screenshots of the Stats view, one per harness scenario, as the
// evidence step of a Stats change (docs/investigations/stats-redesign.md).
//
//   npm run dev                                  # the harness must be serving
//   node dev/shoot-stats.mjs <outDir> library library:dark stats-big ...
//
// Headless Chrome driven over raw CDP — Node 22+ has a global WebSocket, so no
// puppeteer. Each shot boots the harness fresh, selects the scenario through
// the same sessionStorage key `__libyxHarness.use()` writes, mirrors the gates
// a returning user has passed into localStorage, opens the Stats tab, waits
// past every transition, and captures the full page at 1440px wide. Output is
// JPEG at quality 78, downscaled to 1100px: evidence at a point in time, not a
// regression baseline, so lossy costs nothing and 20 MB of PNG in a cloned
// repo does (design-md-audit.md §12).
//
// Two things this does deliberately, both measured in the audit (§1):
//   * dark mode is set through Emulation.setEmulatedMedia BEFORE the reload —
//     a live theme flip does not repaint custom-property-derived colours;
//   * it waits 1.8 s after the tab click — sampling inside the 0.15 s tab
//     transition captures interpolated colours.
//
// Dev-only, like everything under dev/: never imported by the app.
import { spawn, execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const CHROME = process.env.CHROME
  ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const PORT = 9333;
const W = 1440;

const outDir = process.argv[2];
const shots = process.argv.slice(3);
if (!outDir || shots.length === 0) {
  console.error("usage: node dev/shoot-stats.mjs <outDir> library library:dark stats-big ...");
  process.exit(2);
}
mkdirSync(outDir, { recursive: true });

const boot = readFileSync(`${REPO}/dev/harness-boot.ts`, "utf8");
const SCENARIO_KEY = boot.match(/SCENARIO_KEY\s*=\s*"([^"]+)"/)?.[1];
if (!SCENARIO_KEY) throw new Error("SCENARIO_KEY not found in harness-boot.ts");

const profile = `${outDir}/.chrome-profile`;
const chrome = spawn(CHROME, [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  `--window-size=${W},2400`, "--hide-scrollbars", "--no-first-run", "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise(r => setTimeout(r, ms));

async function targets() {
  for (let i = 0; i < 50; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/list`);
      return await r.json();
    } catch { await sleep(200); }
  }
  throw new Error("chrome did not come up");
}

let seq = 0;
const pending = new Map();
let ws;
function send(method, params = {}) {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((res, rej) => pending.set(id, { res, rej }));
}
const evaluate = async (expr) => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
};

try {
  const page = (await targets()).find(t => t.type === "page");
  ws = new WebSocket(page.webSocketDebuggerUrl);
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

  for (const spec of shots) {
    const [scenario, theme = "light"] = spec.split(":");
    await send("Emulation.setDeviceMetricsOverride", { width: W, height: 2000, deviceScaleFactor: 1, mobile: false });
    await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });
    await send("Page.navigate", { url: "http://localhost:1420/" });
    await sleep(2500);
    // Scenario + the gates a returning user has passed, mirrored in
    // localStorage exactly as the app would have written them (the harness's
    // own flags cannot reach the mirrors, dev/README.md "Limits"). Every
    // `libyx.*` key is cleared first: the Stats fold/sort mirrors outlive a
    // scenario switch, and a `collapsed` visit would otherwise fold every
    // section in the next scenario's shot.
    await evaluate(`
      sessionStorage.setItem(${JSON.stringify(SCENARIO_KEY)}, ${JSON.stringify(scenario)});
      for (const k of Object.keys(localStorage)) if (k.startsWith("libyx.")) localStorage.removeItem(k);
      for (const k of ["libyx.termsAcceptedV1","libyx.libraryIntroSeen","libyx.whatsNewV1Seen","libyx.onboardingCompleted"]) localStorage.setItem(k, "1");
      "ok"`);
    await send("Page.navigate", { url: "http://localhost:1420/" });
    await sleep(3000);
    await evaluate(`
      for (const d of document.querySelectorAll("dialog[open]")) d.close();
      document.getElementById("tab-stats").click(); "clicked"`);
    await sleep(1800);   // past every 0.15s transition, with margin (audit §1)
    const h = await evaluate(`Math.max(document.documentElement.scrollHeight, 900)`);
    await send("Emulation.setDeviceMetricsOverride", { width: W, height: h, deviceScaleFactor: 1, mobile: false });
    await sleep(600);
    const info = await evaluate(`({
      scenario: __libyxHarness.current(), h: ${h},
      cards: document.querySelectorAll("#view-stats .stats-card").length,
      sections: document.querySelectorAll("#view-stats .stats-section").length,
      empty: !document.getElementById("stats-empty").hidden,
      theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
      bg: getComputedStyle(document.body).backgroundColor,
    })`);
    const shot = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
    const name = `stats--${scenario}${theme === "dark" ? "--dark" : ""}`;
    const png = `${outDir}/${name}.png`;
    writeFileSync(png, Buffer.from(shot.data, "base64"));
    execFileSync("sips", ["-s", "format", "jpeg", "-s", "formatOptions", "78", "-Z", "1100", png, "--out", `${outDir}/${name}.jpg`], { stdio: "ignore" });
    execFileSync("rm", [png]);
    console.log(name, JSON.stringify(info));
  }
} finally {
  ws?.close();
  chrome.kill();
  await sleep(800);   // let Chrome release the profile before it is removed
  try { execFileSync("rm", ["-rf", profile]); } catch { /* leftover profile is harmless */ }
}
