/**
 * Do the matchers still match?
 *
 * Runs `build()` against captured excerpts of the vendors' REAL pages
 * (`tests/fixtures/provider_status/`, 2026-09-04) and asserts two things:
 *
 *   1. today's pages read as we measured them, and
 *   2. every way a matcher can break produces `unknown` — never `operational`.
 *
 * The second is the one that matters. Three of the six providers have to be
 * scraped from HTML we do not control, and a stale or invented `operational`
 * is the worst thing this feature can emit: the app telling someone their
 * provider is fine while it is down. A grey row is merely unhelpful.
 *
 * Node only, no dependencies, no network — so CI can gate the deploy on it
 * without installing the Python pipeline. `tests/test_provider_status_matchers.py`
 * runs this same file, so the assertions have one home.
 *
 *     node workers/status/check.mjs
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const FIX = join(HERE, "..", "..", "tests", "fixtures", "provider_status");
// pathToFileURL, not the joined path: on Windows `join` yields "D:\...", and
// the ESM loader reads "D:" as a URL scheme it does not support. This file runs
// on Linux in the deploy workflow and on Windows in the release gate.
const mod = await import(pathToFileURL(join(HERE, "src", "index.js")).href);

const URLS = {
  "https://status.claude.com/api/v2/summary.json": "anthropic_summary.json",
  "https://status.openai.com/api/v2/summary.json": "openai_summary.json",
  "https://status.mistral.ai/": "mistral_root.html",
  "https://status.openrouter.ai/": "openrouter_root.html",
  "https://status.deepseek.com/": "deepseek_root.html",
};

const today = () =>
  Object.fromEntries(Object.entries(URLS).map(([u, f]) =>
    [u, readFileSync(join(FIX, f), "utf8")]));

async function run(bodies) {
  globalThis.fetch = async (url) => {
    if (!(url in bodies)) throw new Error("host unreachable: " + url);
    const b = bodies[url];
    if (b === null) return { ok: false, text: async () => "" };
    return { ok: true, text: async () => b };
  };
  const doc = await mod.build("2026-09-04T13:00:00Z");
  const invalid = mod.validate(doc);
  if (invalid) throw new Error("the assembled file failed its own check: " + invalid);
  return Object.fromEntries(Object.entries(doc.providers).map(([k, v]) =>
    [k, `${v.realtime}/${v.batch === null ? "-" : v.batch}`]));
}

let failures = 0;
function check(name, got, want) {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (!ok) failures++;
  console.log(`${ok ? "ok  " : "FAIL"}  ${name}`);
  if (!ok) console.log(`        got  ${JSON.stringify(got)}\n        want ${JSON.stringify(want)}`);
}

// ── The pages as they really are ────────────────────────────────────────────
check("today's pages", await run(today()), {
  anthropic: "operational/operational",
  openai: "operational/operational",
  mistral: "operational/operational",
  openrouter: "operational/-",
  deepseek: "operational/-",
  // Nothing to read, permanently — a fact, not a failure. Keyed `gemini`
  // because that is the app key store's name for Google.
  gemini: "unknown/unknown",
});

// ── And every way they can break ────────────────────────────────────────────
const mutate = (url, from, to) => {
  const b = today();
  b[url] = b[url].replaceAll(from, to);
  return b;
};

check("a mistral restyle goes grey, not green",
  (await run(mutate("https://status.mistral.ai/", "bg-green-500", "bg-brand-500"))).mistral,
  "unknown/unknown");

check("a renamed openai component goes grey",
  (await run(mutate("https://status.openai.com/api/v2/summary.json",
                    '"name": "Batch"', '"name": "Batches"'))).openai,
  "operational/unknown");

check("deepseek needs both of its healthy sentences",
  (await run(mutate("https://status.deepseek.com/",
                    "All systems are operating as expected", "Some services are affected"))).deepseek,
  "unknown/-");

const oneDown = today();
oneDown["https://status.claude.com/api/v2/summary.json"] = null;      // 500
delete oneDown["https://status.openrouter.ai/"];                       // host gone
const partial = await run(oneDown);
check("one vendor failing leaves the others alone",
  [partial.anthropic, partial.openrouter, partial.openai],
  ["unknown/unknown", "unknown/-", "operational/operational"]);

const junk = Object.fromEntries(Object.keys(URLS).map((u) => [u, "<html>nope</html>"]));
const allJunk = await run(junk);
check("every vendor returning junk yields no green anywhere",
  Object.values(allJunk).every((v) => v.startsWith("unknown")), true);

// ── A REAL incident, captured while it was happening ───────────────────────
//
// 2026-09-04: Mistral's free tier was disabled for high load while the paid API
// kept serving. Their page marked Chat Completions red and Batch green. The
// first version of this matcher mapped that red to "down" and Libyx told a
// paying user their provider was dead.
{
  const b = today();
  b["https://status.mistral.ai/"] = readFileSync(join(FIX, "mistral_incident.html"), "utf8");
  const doc = await (async () => {
    globalThis.fetch = async (url) => {
      if (!(url in b)) throw new Error("unreachable");
      return { ok: true, text: async () => b[url] };
    };
    return mod.build("2026-09-04T13:00:00Z");
  })();
  const m = doc.providers.mistral;

  check("a real Mistral incident reads degraded, not down", m.realtime, "degraded");
  check("…and its healthy component stays healthy", m.batch, "operational");
  check("…and the vendor's own headline comes through",
    typeof m.incident === "string" && m.incident.length > 3, true);
  check("…which is worth more than any word of ours", m.incident,
    "Model mistral-ocr-2512 not available");
}

// ── The read path heals itself ──────────────────────────────────────────────
//
// The cron is the primary writer and it cannot be relied on alone: on the first
// deploy it registered and then produced no invocation at all for twelve
// minutes. A read of a stale file rebuilds it.
{
  const kv = new Map();
  const env = {
    LIBYX_STATUS: {
      get: async (k) => kv.get(k) ?? null,
      put: async (k, v) => void kv.set(k, v),
    },
  };
  const waits = [];
  const ctx = { waitUntil: (p) => waits.push(p) };
  globalThis.fetch = async (url) => {
    const b = today()[url];
    if (b === undefined) throw new Error("unreachable");
    return { ok: true, text: async () => b };
  };

  const first = await mod.default.fetch(new Request("https://libyx.app/status.json"), env, ctx);
  const firstDoc = await first.json();
  check("an empty store rebuilds inline rather than serving nothing",
    Object.keys(firstDoc.providers ?? {}).length, 6);

  // A fresh file is served untouched: no rebuild, no extra vendor traffic.
  const before = waits.length;
  await mod.default.fetch(new Request("https://libyx.app/status.json"), env, ctx);
  check("a fresh file triggers no rebuild", waits.length, before);

  // Age it past the window and the next read refreshes behind the response.
  const aged = JSON.parse(kv.get("status.json"));
  aged.generated_at = new Date(Date.now() - 60 * 60 * 1000).toISOString();
  kv.set("status.json", JSON.stringify(aged));
  const served = await (await mod.default.fetch(
    new Request("https://libyx.app/status.json"), env, ctx)).json();
  check("a stale file is still served, not withheld", served.generated_at, aged.generated_at);
  check("…and a rebuild was queued behind it", waits.length > before, true);
  await Promise.all(waits);
  check("…which replaced it", JSON.parse(kv.get("status.json")).generated_at !== aged.generated_at, true);
}

console.log(failures ? `\n${failures} check(s) failed` : "\nall checks passed");
process.exit(failures ? 1 : 0);
