#!/usr/bin/env node
// ── Libyx UI catalog regeneration ────────────────────────────────────────────
//
// Translates src/i18n/locales/en.json into every target language via Gemini,
// re-translating ONLY the strings whose English value changed since last run.
//
//   English is the single source of truth. de.json / ja.json / ... are build
//   artifacts — never hand-edited. Editing one English string re-translates
//   exactly that one string in every language (per-key SHA-256 cache).
//
// Usage:
//   GEMINI_API_KEY=... node scripts/i18n-translate.mjs            # changed only
//   GEMINI_API_KEY=... node scripts/i18n-translate.mjs --force    # retranslate all
//   GEMINI_API_KEY=... node scripts/i18n-translate.mjs --lang de,ja,sw
//
// Env:
//   GEMINI_API_KEY      (required)
//   GEMINI_MODEL        (optional, default gemini-3.1-flash-lite)
//   GEMINI_CONCURRENCY  (optional, default 3)   — languages translated at once
//   GEMINI_CHUNK_SIZE   (optional, default 150) — keys per request; see CHUNK_SIZE
//
// The run checkpoints after every chunk, so it is safe to interrupt and re-run:
// what came back is on disk with its cache entries, and the re-run asks only for
// what is still missing.

import { readFileSync, writeFileSync, existsSync, mkdirSync, renameSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { verify, report } from "./i18n-verify.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const LOCALES_DIR = join(ROOT, "src", "i18n", "locales");
const EN_PATH = join(LOCALES_DIR, "en.json");
const CACHE_PATH = join(LOCALES_DIR, ".i18n-cache.json");

// gemini-2.5-flash was the default until session 204, when Google retired it:
//   404 "This model models/gemini-2.5-flash is no longer available to new users."
// Verified 3/3 against a live key. A 404 is marked `fatal` in translateBatch, so
// the retry ladder does NOT cover this — the sweep would have died instantly on
// all 42 languages at the next version bump. D-236 saw the same retirement in
// the app's model picker; this script was missed.
//
// Flash-Lite is the right tier here. Measured 2026-08-14 against a live key, on
// the 767-key-per-language backlog pending at the time: 27,747 input tokens per
// language (countTokens on the prompt this file actually builds), 1.165M in and
// 1.355M out across all 42 — $2.32 on 3.1 Flash-Lite at $0.25/$1.50 per 1M,
// against $7.19 on 3.6 Flash and $16.87 on 3.5. Output carries nine tenths of
// the bill and is NOT uniform per language: Greek spends 1.57 output tokens per
// English token where Japanese spends 1.07, so the script's per-language cost
// varies by half again depending on target script. Zero thinking tokens were
// billed across 17 live calls.
//
// A FREE-TIER key runs the whole sweep for $0. The binding limit is TPM, and it
// counts input only — 250K/min against ~28K per language, verified by reading
// the AI Studio meter after three concurrent full-size calls (83,241 input
// tokens showed as 80.9K; had output counted it would have read ~187K). RPM 15
// and RPD 500 are never close at CONCURRENCY=3. About 20 minutes wall-clock.
//
// The numbers above replace a stale note claiming ~263k in / ~314k out for
// $0.15. Both halves had rotted: the catalog grew roughly ninefold, and
// Flash-Lite is not $0.10/$0.40 per 1M. Re-measure before trusting this block
// after any large catalog growth — the arithmetic is in the note, so it can be
// redone without a live key.
//
// Cost is not what should pick the model at that scale — but nothing about
// per-key UI-string translation argues for a stronger one either, and 3.1
// Flash-Lite is already the app's own default for glossary extraction.
const MODEL = process.env.GEMINI_MODEL || "gemini-3.1-flash-lite";
const API_KEY = process.env.GEMINI_API_KEY;

// Target languages (code → name given to the model). Mirrors UI_LANGUAGES in
// src/i18n/index.ts, minus English (the source). Codes are locale FILENAMES, so
// a script subtag keeps its BCP-47 casing (zh-Hans, sr-Cyrl).
//
// The name is prompt text, not a label: for the four pairs that differ only by
// script it must SAY the script, or the model writes both halves of the pair in
// the majority one and the two catalogs come out identical.
export const TARGETS = {
  sq: "Albanian", ar: "Arabic", be: "Belarusian", bn: "Bengali",
  bs: "Bosnian", bg: "Bulgarian", ca: "Catalan", hr: "Croatian",
  cs: "Czech", da: "Danish", nl: "Dutch", et: "Estonian", fil: "Filipino",
  fi: "Finnish", fr: "French", gl: "Galician", de: "German", el: "Greek",
  he: "Hebrew", hi: "Hindi", hu: "Hungarian", is: "Icelandic",
  id: "Indonesian", it: "Italian", ja: "Japanese", ko: "Korean",
  lv: "Latvian", lt: "Lithuanian", mk: "Macedonian", ms: "Malay",
  ml: "Malayalam",
  "zh-Hans": "Mandarin Chinese, written in SIMPLIFIED characters",
  "zh-Hant": "Mandarin Chinese, written in TRADITIONAL characters (Taiwan usage)",
  mr: "Marathi", nb: "Norwegian Bokmål", nn: "Norwegian Nynorsk",
  fa: "Persian (Farsi)", pl: "Polish", pt: "Portuguese", ro: "Romanian",
  ru: "Russian",
  "sr-Cyrl": "Serbian, written in the CYRILLIC alphabet",
  "sr-Latn": "Serbian, written in the LATIN alphabet",
  sk: "Slovak", sl: "Slovenian", es: "Spanish", sw: "Swahili",
  sv: "Swedish", ta: "Tamil", te: "Telugu", th: "Thai", tr: "Turkish",
  uk: "Ukrainian", ur: "Urdu", vi: "Vietnamese",
};

const args = process.argv.slice(2);
const FORCE = args.includes("--force");
const langArg = args[args.indexOf("--lang") + 1];
const ONLY = args.includes("--lang") && langArg ? new Set(langArg.split(",")) : null;

if (!API_KEY) {
  console.error("ERROR: GEMINI_API_KEY is not set.");
  process.exit(1);
}

const sha = (s) => createHash("sha256").update(s).digest("hex").slice(0, 16);
const readJson = (p, fb) => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : fb);

const en = readJson(EN_PATH, null);
if (!en) { console.error(`ERROR: ${EN_PATH} not found.`); process.exit(1); }
const cache = readJson(CACHE_PATH, {}); // { "<code>": { "<key>": "<hash>" } }

async function translateBatch(langName, entries) {
  // entries: [[key, englishValue], ...] → returns { key: translatedValue }
  const payload = Object.fromEntries(entries);
  const prompt = [
    `You are localizing the UI of "Libyx", a desktop e-book translation app.`,
    `Translate the VALUES of this JSON object from English into ${langName}.`,
    `Rules:`,
    `- Return a JSON object with the EXACT same keys; translate only the values.`,
    `- Keep placeholders like {{source}}, {{count}} and HTML entities verbatim — do not translate or reorder them.`,
    `- Keep any HTML tags (e.g. <strong>, <em>, <code>, <br>, <a href="...">) EXACTLY as they appear — translate only the human text between the tags, never the tag names, attributes, or URLs. Tags may move to keep grammar natural, but every opening tag must keep its matching closing tag.`,
    `- Preserve any leading emoji or symbols (e.g. "✨", "ⓘ") exactly.`,
    `- Do NOT translate the brand name "Libyx" or "API".`,
    `- Use terse, natural UI language for ${langName} (button/label register), not literal word-for-word. Longer explanatory prose (help text) may read as natural full sentences.`,
    ``,
    JSON.stringify(payload, null, 2),
  ].join("\n");

  const url =
    `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent?key=${API_KEY}`;

  // Retry transient provider errors (429 rate-limit, 500/503 overload) with
  // backoff — a 42-language sweep otherwise loses whole languages to demand spikes.
  // Temperature is 0 on the first attempt (deterministic, best quality) but rises
  // on retries: at temp 0 a malformed-JSON response is deterministic, so retrying
  // reproduces the exact same broken output — nudging temperature varies it enough
  // to parse (this is what kept Arabic failing).
  const RETRY_DELAYS = [4000, 10000, 25000, 45000];
  let lastErr;
  for (let attempt = 0; attempt <= RETRY_DELAYS.length; attempt++) {
    try {
      const body = JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: {
          temperature: attempt === 0 ? 0 : 0.4,
          responseMimeType: "application/json",
          // Stated, not inherited. A chunk of 150 keys is ~32 KB of English at
          // the widest point, and Tamil/Telugu/Malayalam/Urdu spend well over
          // one output token per English one — an inherited default would be
          // the one limit in this file nobody could see.
          maxOutputTokens: 65536,
        },
      });
      const res = await fetch(url, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body,
      });
      if (res.status === 429 || res.status >= 500) {
        throw new Error(`Gemini ${res.status}: ${(await res.text()).slice(0, 120)}`);
      }
      if (!res.ok) throw Object.assign(new Error(`Gemini ${res.status}: ${(await res.text()).slice(0, 300)}`), { fatal: true });
      const data = await res.json();
      const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
      if (!text) throw new Error(`Empty response: ${JSON.stringify(data).slice(0, 200)}`);
      return JSON.parse(text);
    } catch (err) {
      lastErr = err;
      if (err.fatal || attempt === RETRY_DELAYS.length) break;
      await new Promise((r) => setTimeout(r, RETRY_DELAYS[attempt]));
    }
  }
  throw lastErr;
}

let totalStrings = 0;
const codes = Object.keys(TARGETS).filter((c) => !ONLY || ONLY.has(c));

if (!existsSync(LOCALES_DIR)) mkdirSync(LOCALES_DIR, { recursive: true });

// Atomic cache checkpoint (tmp + rename) so a mid-run interruption keeps the
// languages already finished — safe under concurrency (rename is atomic; the
// final write after the pool drains is authoritative).
function writeCache() {
  const tmp = CACHE_PATH + ".tmp";
  writeFileSync(tmp, JSON.stringify(cache, null, 2) + "\n");
  renameSync(tmp, CACHE_PATH);
}

// Keys per request. A language is NOT one call any more: the model silently
// drops keys near the END of a long response — Korean lost 143 of 767 across
// four contiguous runs at indices 2004–2224 of 2240, returning valid JSON that
// was simply short. That was survivable while every sweep was an incremental
// 70-key top-up; it is fatal the first time a language is generated, because
// then `changed` is the whole 2944-key catalog. Splitting costs almost nothing
// in money (the ~224-token rule block repeats) and buys the loss back: a chunk
// that fails takes 150 keys with it instead of a language.
const CHUNK_SIZE = Math.max(1, Number(process.env.GEMINI_CHUNK_SIZE) || 150);

async function processLang(code) {
  const langName = TARGETS[code];
  const outPath = join(LOCALES_DIR, `${code}.json`);
  const existing = readJson(outPath, {});
  const langCache = cache[code] || {};

  // Which keys are new or whose English changed since last run?
  const changed = Object.entries(en).filter(
    ([k, v]) => FORCE || langCache[k] !== sha(v) || !(k in existing),
  );

  // Deterministic key order (matches en.json) for clean diffs.
  const flush = () => {
    const ordered = {};
    for (const k of Object.keys(en)) if (k in existing) ordered[k] = existing[k];
    writeFileSync(outPath, JSON.stringify(ordered, null, 2) + "\n");
    cache[code] = langCache;
    writeCache();
  };

  // Drop keys English no longer has — from the catalog AND from its cache entry.
  //
  // Two things were wrong here, and they hid each other. The catalog prune
  // existed but ran BEFORE the "up to date" return, which writes nothing: a
  // release that only REMOVED English keys therefore pruned in memory and threw
  // the result away, leaving every catalog carrying the dead keys until some
  // unrelated key happened to change. The cache was never pruned at all — so a
  // catalog that did get rewritten dropped the key while its cache entry kept
  // it, which is why every language predating a removal carried MORE cache
  // entries than en.json has keys (82 per language, 3444 in all, when this was
  // found). Neither is a wrong string — nothing reads a key English does not
  // have — but the cache is committed, and a count that disagrees with en.json
  // reads as a defect to whoever measures it next.
  const stale = new Set([
    ...Object.keys(existing).filter((k) => !(k in en)),
    ...Object.keys(langCache).filter((k) => !(k in en)),
  ]);
  for (const k of stale) {
    delete existing[k];
    delete langCache[k];
  }

  if (changed.length === 0) {
    if (stale.size) flush();   // the prune is the whole reason to write
    const pruned = stale.size ? ` (pruned ${stale.size} removed key(s))` : "";
    console.log(`  ${code} (${langName}): up to date${pruned}`);
    return;
  }

  const chunks = [];
  for (let i = 0; i < changed.length; i += CHUNK_SIZE) {
    chunks.push(changed.slice(i, i + CHUNK_SIZE));
  }

  let done = 0;
  let lost = 0;
  for (const [n, chunk] of chunks.entries()) {
    try {
      const translated = await translateBatch(langName, chunk);
      for (const [k, v] of chunk) {
        if (typeof translated[k] === "string") {
          existing[k] = translated[k];
          langCache[k] = sha(v);
          totalStrings++;
          done++;
        } else {
          lost++;
        }
      }
    } catch (err) {
      lost += chunk.length;
      console.log(
        `  ${code} (${langName}): chunk ${n + 1}/${chunks.length} FAILED — ${err.message}`,
      );
    }
    // Checkpoint after EVERY chunk, not every language. A 20-chunk language
    // that dies on chunk 19 keeps the other 18 — and because the cache is
    // written with it, a re-run asks only for what is still missing.
    flush();
  }

  const tail = lost ? ` (${lost} not returned)` : "";
  const span = chunks.length > 1 ? ` in ${chunks.length} chunks` : "";
  console.log(`  ${code} (${langName}): ${done}/${changed.length} string(s)${span}… done${tail}`);
}

// Concurrency pool: translate CONCURRENCY languages at once. Each language is an
// independent file + cache key, so there is no cross-language shared state to
// race. Modest default (3) stays well under Gemini rate limits; the 429/5xx
// backoff in translateBatch absorbs any transient limit.
const CONCURRENCY = Math.max(1, Number(process.env.GEMINI_CONCURRENCY) || 3);
let cursor = 0;
async function worker() {
  while (cursor < codes.length) await processLang(codes[cursor++]);
}
await Promise.all(Array.from({ length: Math.min(CONCURRENCY, codes.length) }, worker));

writeCache();
console.log(`\n${totalStrings} string(s) translated across ${codes.length} language(s). Model: ${MODEL}`);

// The line above is a tally, not a check — see the header comment in
// i18n-verify.mjs for the sweep that printed a clean one over 32 corrupted
// strings. Verification is unconditional and reads only files, so it costs
// nothing and cannot be forgotten.
const result = verify({ en, cache, codes });
console.log("");
const clean = report(result);
if (result.repairable.length) {
  console.log(
    `\n${result.repairable.length} key(s) need a repair pass. A plain re-run will NOT fix all of\n` +
    `them — a corrupted string is cached as done, so the sweep skips it. Run:\n` +
    `  GEMINI_API_KEY=… node scripts/i18n-fix-tags.mjs`,
  );
}
// Tag mismatches alone do not fail the run: some drops are correct localization
// (see ACCEPTED_TAG_DROPS). Anything a user would read as wrong does fail.
process.exitCode = clean ? 0 : 1;
