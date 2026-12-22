#!/usr/bin/env node
// Targeted repair for keys whose translation is MISSING, dropped/added an HTML
// tag, or lost a {{placeholder}} vs the English source. The main sweep translates
// in big per-language
// batches; occasionally the model omits a key or mangles a nested <strong><em>.
// A plain re-run can't fix a tag-drop (attempt 0 is temp 0 → deterministic → same
// bad output), so this tool re-translates each offending (lang,key) individually
// and RETRIES with rising temperature until the tag multiset matches the English.
//
//   GEMINI_API_KEY=… node scripts/i18n-fix-tags.mjs           # fix all mismatches
//
// Writes fixed values back into the locale files + updates the cache. Reports any
// key it could not balance after all retries (hand-fix those few).
import { writeFileSync, renameSync } from "node:fs";
import { join } from "node:path";
import { TARGETS, LOCALES_DIR, sha, readJson, tagSig, phSig, verify, report } from "./i18n-verify.mjs";

const EN_PATH = join(LOCALES_DIR, "en.json");
const CACHE_PATH = join(LOCALES_DIR, ".i18n-cache.json");
// Same retirement as i18n-translate.mjs — gemini-2.5-flash now 404s ("no longer
// available to new users"). This repair tool runs after the sweep, so a dead
// default here fails at the worst moment: with the catalog already rewritten.
const MODEL = process.env.GEMINI_MODEL || "gemini-3.1-flash-lite";
const API_KEY = process.env.GEMINI_API_KEY;
if (!API_KEY) { console.error("ERROR: GEMINI_API_KEY is not set."); process.exit(1); }

const en = readJson(EN_PATH, null);
const cache = readJson(CACHE_PATH, {});
function writeCache() {
  const tmp = CACHE_PATH + ".tmp";
  writeFileSync(tmp, JSON.stringify(cache, null, 2) + "\n");
  renameSync(tmp, CACHE_PATH);
}

async function translateOne(langName, key, english, temperature) {
  // The instructions are conditional on what the string actually contains. This
  // tool used to repair tag damage only, so it could assert "It contains HTML
  // tags" unconditionally; it now also repairs absent, stale and empty keys,
  // most of which have no markup at all. Telling the model to preserve tags in
  // a string with none invites it to invent some.
  const hasTags = /<\w+/.test(english);
  const hasPh = /\{\{\w+\}\}/.test(english);
  const prompt = [
    `Translate this single UI string for the app "Libyx" from English into ${langName}.`,
    ...(hasTags ? [
      `It contains HTML tags. Keep EVERY tag exactly as-is — the same tag names, the`,
      `same count, the same nesting — and translate only the human text between them.`,
      `Do not add, drop, or reorder tags.`,
    ] : [`Do not add any HTML tags — the source has none.`]),
    ...(hasPh ? [`Keep every {{placeholder}} verbatim; all of them must appear in your output.`] : []),
    `Keep "Libyx" and "API" verbatim.`,
    `Use terse, natural UI language for ${langName}.`,
    `Reply ONLY with a JSON object: {"value": "<translation>"}.`,
    ``,
    JSON.stringify({ [key]: english }, null, 2),
  ].join("\n");
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent?key=${API_KEY}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      contents: [{ parts: [{ text: prompt }] }],
      generationConfig: { temperature, responseMimeType: "application/json" },
    }),
  });
  if (!res.ok) {
    const err = new Error(`Gemini ${res.status}: ${(await res.text()).slice(0, 120)}`);
    err.status = res.status;
    throw err;
  }
  const data = await res.json();
  const text = data.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!text) throw new Error("empty response");
  const obj = JSON.parse(text);
  return typeof obj.value === "string" ? obj.value : obj[key];
}

// Collect offenders. The checks live in i18n-verify.mjs so this tool and the
// sweep can never disagree about what "correct" means — they used to carry
// separate copies, and this one's copy was missing two classes it could have
// repaired: a key present but answering an OLDER English (invisible to a
// presence check, only the cache hash shows it) and a key returned empty.
const enKeys = Object.keys(en);
const jobs = verify({ en, cache }).repairable.map(({ code, key, why }) => ({
  code, langName: TARGETS[code], key, why,
}));
const byWhy = jobs.reduce((a, j) => ({ ...a, [j.why]: (a[j.why] || 0) + 1 }), {});
console.log(
  `Repair jobs: ${jobs.length} (across ${new Set(jobs.map((j) => j.code)).size} languages)` +
  (jobs.length ? ` — ${Object.entries(byWhy).map(([w, n]) => `${n} ${w}`).join(", ")}` : ""),
);

const TEMPS = [0.2, 0.5, 0.8, 1.0];
const dirty = new Set();
const failed = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// A rate limit is not a translation failure, and burning a temperature step on
// one is how 385 of this tool's first 420 jobs got reported as "could not match
// tags + placeholders" when the model had never been asked. A throttled or
// transient response retries the SAME temperature after a wait; only a real
// answer that fails the tag/placeholder check advances to the next one, which
// is what rising temperature is for. The failure list now distinguishes the two
// so an exhausted quota can never again read as 42 languages of bad output.
const RETRYABLE = new Set([429, 500, 502, 503, 504]);
const MAX_WAITS = 6;

async function attempt(langName, key, english, temperature) {
  for (let wait = 0; wait < MAX_WAITS; wait++) {
    try {
      return { value: await translateOne(langName, key, english, temperature) };
    } catch (e) {
      if (!RETRYABLE.has(e.status)) return { error: e };
      // 8s, 16s, 32s, 64s, 128s — free-tier quotas are per minute, so the
      // first couple of waits clear an ordinary burst and the long tail is
      // there for a daily cap that will not clear at all.
      await sleep(8000 * 2 ** wait);
    }
  }
  return { throttled: true };
}

for (const { code, langName, key } of jobs) {
  const want = tagSig(en[key]);
  const wantPh = phSig(en[key]);
  let ok = null;
  let throttled = false;
  for (const temperature of TEMPS) {
    const r = await attempt(langName, key, en[key], temperature);
    if (r.throttled) { throttled = true; break; }
    if (r.value && tagSig(r.value) === want && phSig(r.value) === wantPh) { ok = r.value; break; }
  }
  // Pace the next job. One call per ~1.2s keeps a free-tier key inside a
  // 60 RPM allowance without a token bucket; the retry above covers the rest.
  await sleep(1200);
  const loc = readJson(join(LOCALES_DIR, `${code}.json`), {});
  if (ok) {
    loc[key] = ok;
    const ordered = {};
    for (const k of enKeys) if (k in loc) ordered[k] = loc[k];
    writeFileSync(join(LOCALES_DIR, `${code}.json`), JSON.stringify(ordered, null, 2) + "\n");
    cache[code] = cache[code] || {};
    cache[code][key] = sha(en[key]);
    writeCache();
    dirty.add(code);
    console.log(`  ✓ ${code} ${key}`);
  } else {
    failed.push(`${code} ${key}${throttled ? " (rate limited)" : ""}`);
    console.log(
      `  ✗ ${code} ${key} (${throttled ? "rate limited — quota, not the model" : "could not match tags + placeholders"})`,
    );
  }
}
console.log(`\nFixed ${jobs.length - failed.length}/${jobs.length}. Languages touched: ${[...dirty].join(", ") || "none"}.`);
if (failed.length) console.log("COULD NOT BALANCE:\n  " + failed.join("\n  "));

// Re-verify from disk rather than trusting the loop's own bookkeeping — the
// same reason the sweep can no longer trust its tally. A key this tool believes
// it fixed is only fixed if the file says so.
console.log("");
const clean = report(verify({ en, cache }));
if (!clean) {
  console.log(
    `\nHand-fix the remaining hard defect(s), or — if a tag drop is correct for the\n` +
    `target language — add it to ACCEPTED_TAG_DROPS in scripts/i18n-verify.mjs.`,
  );
}
process.exitCode = clean ? 0 : 1;
