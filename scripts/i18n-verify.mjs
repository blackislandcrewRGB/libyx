#!/usr/bin/env node
// ── Libyx UI catalog verification ───────────────────────────────────────────
//
// Checks the 42 generated catalogs against en.json. Needs no API key — it only
// reads files, so it is safe to run any time:
//
//   node scripts/i18n-verify.mjs            # report, exit 1 on a hard defect
//   node scripts/i18n-verify.mjs --quiet    # totals only
//
// WHY THIS EXISTS — the sweep's own success line cannot be trusted. Session 269
// ran a 767-key × 42-language sweep; i18n-translate.mjs printed "32052 string(s)
// translated" with zero FAILED lines against a true total of 32,214, and the
// shortfall was not the whole story. Three failure classes hid behind it:
//
//   158  keys the model never returned      → absent from the file
//     4  keys it never returned that still  → present, silently STALE
//        held an older translation
//    32  keys it returned CORRUPTED         → counted as successes
//
// The last class is why a tally can never be the check. `totalStrings++` in the
// sweep fires whenever the model returns a *string* for a key; it never looks at
// the string. A response that dropped a {{placeholder}} was written to the
// catalog AND cached as done, so every later re-run skipped it. Those 32 were
// only found by diffing against English.
//
// The middle class is why "is the key present?" is not enough either: the key is
// there, it just answers an older English. Only the cache hash reveals it.
import { readFileSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
export const LOCALES_DIR = join(ROOT, "src", "i18n", "locales");
const EN_PATH = join(LOCALES_DIR, "en.json");
const CACHE_PATH = join(LOCALES_DIR, ".i18n-cache.json");

// Mirrors TARGETS in i18n-translate.mjs (English is the source, so not listed).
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

export const sha = (s) => createHash("sha256").update(s).digest("hex").slice(0, 16);
export const readJson = (p, fb) => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : fb);

// Tag multiset, ignoring <br> (self-closing, carries no pairing) and attributes
// (a translated href/title is fine; a lost <strong> is not).
//
// The name must START WITH A LETTER, and that is not decoration: an HTML tag
// name cannot begin with a digit, but `\w` matches one — so a bare `<` in front
// of a number was read as a tag. `stats.money.underCent` is "<$0.01" in
// English, where `<$` matches nothing and the signature is empty; every
// language that puts the currency symbol after the number writes "<0,01 $",
// which scored a phantom tag called "0". That reported 13 correct translations
// as damaged, and it was UNREPAIRABLE by construction — the repair pass rewrote
// the string four times at rising temperature and every correct answer failed
// the same check. Caught by the 0.3.6 sweep; before that the string did not
// exist.
export function tagSig(v) {
  const t = {};
  for (const m of (v || "").matchAll(/<(\/?)([a-zA-Z]\w*)/g)) {
    const name = m[2].toLowerCase();
    if (name === "br") continue;
    const k = (m[1] ? "/" : "") + name;
    t[k] = (t[k] || 0) + 1;
  }
  return JSON.stringify(Object.entries(t).sort());
}

// Same idea for {{placeholders}}. A dropped one is worse than a dropped tag:
// i18next silently renders the sentence without it, so "{{count}} chapters"
// becomes "chapters" and the number the sentence exists to convey is gone —
// no error, no visual damage, just a quietly wrong string.
//
// The brace count is part of the signature: Estonian came back as
// "Vahemikus ${{low ${{low}} kuni ${{high}}" — a stray half-placeholder next to
// an intact one. The names alone still read low+high, so it passed as clean and
// i18next would have printed "{{low" on screen.
export function phSig(v) {
  const s = v || "";
  const names = [...s.matchAll(/\{\{(\w+)\}\}/g)].map((m) => m[1]).sort();
  return JSON.stringify([names, (s.match(/\{\{/g) || []).length, (s.match(/\}\}/g) || []).length]);
}

// Tag drops that are CORRECT localization, not defects. Each is pinned to the
// English it was judged against: if that string is reworded the hash stops
// matching and the check re-opens, so an accepted drop can never outlive the
// sentence that justified it.
//
// Both entries below are cases where the tag carries an English typographic
// convention the target language expresses differently. Verified session 269
// after four repair attempts at rising temperature each; the model is not
// failing, it is declining to italicise where italics are not the convention.
export const ACCEPTED_TAG_DROPS = {
  // <em> wraps a book title — ja/zh set titles with 『』 and 《》 instead.
  // Traditional Chinese does exactly what Simplified does here (《魔戒》), which
  // is why it joined the list the first time it was generated rather than
  // needing its own judgment.
  "prose.namesHelp.noanswer.p2": {
    enHash: "69534e3dc95840cf", codes: ["ja", "zh-Hans", "zh-Hant"],
  },
  // <em> wraps an emphatic "is" — ko/zh/tr carry that emphasis lexically.
  "prose.glossaryHelp.sent.p3": {
    enHash: "94a1c993d02a3bee", codes: ["ko", "zh-Hans", "zh-Hant", "tr"],
  },
  // The inner <em> around "your"; the outer <strong> survives and so does the
  // meaning. Telugu script has no italic forms — an oblique here would be a
  // synthetic slant, not emphasis. Four repair attempts at rising temperature
  // returned the same answer, which is the evidence the other two entries were
  // judged on.
  "prose.apiHelp.overview.pickDependsLanguage": {
    enHash: "266fb024d066b998", codes: ["te"],
  },
};

function tagDropAccepted(key, code, english) {
  const a = ACCEPTED_TAG_DROPS[key];
  return !!a && a.codes.includes(code) && a.enHash === sha(english);
}

/**
 * Check every catalog against English.
 *
 * Returns per-language findings plus a flat `repairable` list. Severity splits
 * two ways on purpose: `hard` defects are wrong strings a user would see
 * (absent, stale, empty, lost placeholder) and must fail a release; `tagBad` is
 * reported but never fatal, because some drops are legitimate and a hard gate
 * there would block on correct translations.
 */
export function verify({ en = readJson(EN_PATH, null), cache = readJson(CACHE_PATH, {}), codes = Object.keys(TARGETS) } = {}) {
  const enKeys = Object.keys(en);
  const byLang = {};
  const repairable = [];
  const totals = { missing: 0, stale: 0, empty: 0, phBad: 0, tagBad: 0, tagAccepted: 0 };

  for (const code of codes) {
    const loc = readJson(join(LOCALES_DIR, `${code}.json`), null);
    if (!loc) { byLang[code] = { fileMissing: true }; continue; }
    const lc = cache[code] || {};
    const f = { missing: [], stale: [], empty: [], phBad: [], tagBad: [], tagAccepted: [] };

    for (const k of enKeys) {
      const v = loc[k];
      // 1. never returned at all
      if (!(k in loc)) { f.missing.push(k); repairable.push({ code, key: k, why: "missing" }); continue; }
      // 2. returned nothing usable
      if (typeof v !== "string" || !v.trim()) { f.empty.push(k); repairable.push({ code, key: k, why: "empty" }); continue; }
      // 3. present, but answers an older English — invisible to a presence check
      if (lc[k] !== sha(en[k])) { f.stale.push(k); repairable.push({ code, key: k, why: "stale" }); continue; }
      // 4. returned, but the sentence lost a value it exists to carry
      if (phSig(v) !== phSig(en[k])) { f.phBad.push(k); repairable.push({ code, key: k, why: "placeholder" }); continue; }
      // 5. returned, but the markup changed
      if (tagSig(v) !== tagSig(en[k])) {
        if (tagDropAccepted(k, code, en[k])) f.tagAccepted.push(k);
        else { f.tagBad.push(k); repairable.push({ code, key: k, why: "html" }); }
      }
    }
    for (const kind of Object.keys(totals)) totals[kind] += f[kind].length;
    byLang[code] = f;
  }

  const hard = totals.missing + totals.stale + totals.empty + totals.phBad;
  return { byLang, totals, repairable, hard, enKeyCount: enKeys.length };
}

/** Human-readable report. Returns true when the catalogs are releasable. */
export function report(result, { quiet = false } = {}) {
  const { byLang, totals, hard } = result;
  if (!quiet) {
    const rows = Object.entries(byLang).filter(([, f]) => f.fileMissing || Object.values(f).some((a) => a.length));
    if (rows.length) {
      console.log("code  absent  stale  empty  placeholder  html  (accepted)");
      for (const [code, f] of rows) {
        if (f.fileMissing) { console.log(`${code.padEnd(5)} FILE MISSING`); continue; }
        console.log(
          `${code.padEnd(5)} ${String(f.missing.length).padStart(6)} ${String(f.stale.length).padStart(6)} ` +
          `${String(f.empty.length).padStart(6)} ${String(f.phBad.length).padStart(12)} ${String(f.tagBad.length).padStart(5)} ` +
          `${String(f.tagAccepted.length).padStart(11)}`,
        );
      }
      console.log("");
    }
  }
  console.log(
    `i18n verify: ${hard} hard defect(s) — ${totals.missing} absent, ${totals.stale} stale, ` +
    `${totals.empty} empty, ${totals.phBad} lost placeholder; plus ${totals.tagBad} tag mismatch(es) ` +
    `(${totals.tagAccepted} accepted as localization).`,
  );
  return hard === 0;
}

// CLI
if (import.meta.url === `file://${process.argv[1]}`) {
  const result = verify();
  const clean = report(result, { quiet: process.argv.includes("--quiet") });
  if (result.repairable.length) {
    console.log(`\nRepair with:\n  GEMINI_API_KEY=… node scripts/i18n-fix-tags.mjs`);
  }
  process.exitCode = clean ? 0 : 1;
}
