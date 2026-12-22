// ── Libyx UI internationalization (i18next core, framework-agnostic) ──────────
//
// Design (see docs/state — fas-0 i18n proof):
//   * English is the ONLY hand-edited catalog (`locales/en.json`). Every other
//     language is a generated artifact produced by `scripts/i18n-translate.mjs`.
//   * `fallbackLng: 'en'` — a missing/stale key renders English, never a raw key,
//     so the UI can never break because a translation is absent.
//   * Runs Tauri-independently and synchronously for `en`, so it works in the
//     plain Vite preview (unlike the Tauri-gated boot in main.ts).
//   * `keySeparator`/`nsSeparator` are disabled so flat dotted keys
//     ("header.minimalism") are literal — keeps the catalog + the regeneration
//     script trivially flat (no nested-tree flatten/unflatten).

import i18next from "i18next";
import en from "./locales/en.json";

const STORAGE_KEY = "libyx.uiLanguage";

/** Translate a key (with optional interpolation params) for use in imperative
 *  JS — the counterpart to `data-i18n` for dynamically-built strings.
 *  Returns the active-language string, or the English fallback, or the key. */
export function t(key: string, params?: Record<string, unknown>): string {
  return i18next.t(key, params ?? {});
}

// The languages Libyx's own interface is available in — English plus every
// language the target picker offers, so a reader can drive the app in the
// language they are translating INTO. `code` is the locale filename and the
// BCP-47 tag written to `<html lang>`; `name` is the switcher label, and it is
// always the ENDONYM (a picker you reach because you cannot read the current
// language cannot label its rows in that language).
//
// Order is English first, then alphabetical by ENGLISH name — the same order as
// TARGETS in scripts/i18n-translate.mjs, which this mirrors.
export const UI_LANGUAGES: ReadonlyArray<{ code: string; name: string }> = [
  { code: "en", name: "English" },
  { code: "sq", name: "Shqip" },
  { code: "ar", name: "العربية" },
  { code: "be", name: "Беларуская" },
  { code: "bn", name: "বাংলা" },
  { code: "bs", name: "Bosanski" },
  { code: "bg", name: "Български" },
  { code: "ca", name: "Català" },
  { code: "hr", name: "Hrvatski" },
  { code: "cs", name: "Čeština" },
  { code: "da", name: "Dansk" },
  { code: "nl", name: "Nederlands" },
  { code: "et", name: "Eesti" },
  { code: "fil", name: "Filipino" },
  { code: "fi", name: "Suomi" },
  { code: "fr", name: "Français" },
  { code: "gl", name: "Galego" },
  { code: "de", name: "Deutsch" },
  { code: "el", name: "Ελληνικά" },
  { code: "he", name: "עברית" },
  { code: "hi", name: "हिन्दी" },
  { code: "hu", name: "Magyar" },
  { code: "is", name: "Íslenska" },
  { code: "id", name: "Indonesia" },
  { code: "it", name: "Italiano" },
  { code: "ja", name: "日本語" },
  { code: "ko", name: "한국어" },
  { code: "lv", name: "Latviešu" },
  { code: "lt", name: "Lietuvių" },
  { code: "mk", name: "Македонски" },
  { code: "ms", name: "Melayu" },
  { code: "ml", name: "മലയാളം" },
  { code: "zh-Hans", name: "中文（简体）" },
  { code: "zh-Hant", name: "中文（繁體）" },
  { code: "mr", name: "मराठी" },
  // Neither written standard is the unmarked one — they hold equal official
  // status, which is why the target picker split them (D-525). "Norsk" alone
  // meant Bokmål here without ever saying so.
  { code: "nb", name: "Norsk (bokmål)" },
  { code: "nn", name: "Norsk (nynorsk)" },
  { code: "fa", name: "فارسی" },
  { code: "pl", name: "Polski" },
  { code: "pt", name: "Português" },
  { code: "ro", name: "Română" },
  { code: "ru", name: "Русский" },
  { code: "sr-Cyrl", name: "Српски (ћирилица)" },
  { code: "sr-Latn", name: "Srpski (latinica)" },
  { code: "sk", name: "Slovenčina" },
  { code: "sl", name: "Slovenščina" },
  { code: "es", name: "Español" },
  { code: "sw", name: "Kiswahili" },
  { code: "sv", name: "Svenska" },
  { code: "ta", name: "தமிழ்" },
  { code: "te", name: "తెలుగు" },
  { code: "th", name: "ไทย" },
  { code: "tr", name: "Türkçe" },
  { code: "uk", name: "Українська" },
  { code: "ur", name: "اردو" },
  { code: "vi", name: "Tiếng Việt" },
];

// Urdu joins the three that were already here: it is written in the
// Perso-Arabic script and reads right to left, so the whole document flips.
const RTL_CODES = new Set(["ar", "he", "fa", "ur"]);

// Every locale that exists on disk, as an emitted asset URL — a string per
// language, not a catalog. The catalogs are fetched one at a time, and only
// the one actually in use is ever parsed.
//
// This used to be `{ eager: true }`, which imported all 56 catalogs as object
// literals INTO the bundle. That was load-bearing for the right reason and
// expensive for a reason nobody had measured. Both halves, in order:
//
//   * The reason it must stay SYNCHRONOUS is D-216: module-level t() lookup
//     tables (PHASE_LABELS, VERDICT_META, the library chips, …) are evaluated
//     ONCE at import, before any async catalog load could resolve, so an async
//     load froze them to English however the app was configured. That has not
//     changed and this code does not change it — `_loadCatalog` is a
//     synchronous XHR precisely so `initI18n` can still finish before the
//     module body below it runs.
//
//   * What it cost: 22.3 MB of the 22.2 MB JS bundle was locale data, and in
//     JavaScriptCore — the engine the app actually ships, not the one a
//     browser harness measures — holding all 56 parsed catalogs cost 217 MB
//     resident against 12 MB for English plus one other, and 121 ms of
//     compile+eval on every launch against 4 ms. Measured three ways before
//     this was written: `?raw` strings instead of object literals still cost
//     164 MB, and dropping the raw map after parsing still cost 143 MB,
//     because JSC retains source-derived string constants for the lifetime of
//     the compiled script. There is no in-bundle shape that is cheap. The data
//     has to leave the bundle, which is what `?url` does.
//
// `?url` and not a hand-rolled `public/locales/` directory so Vite still owns
// emission, hashing and the dev-server route, and `src/i18n/locales/*.json`
// stays the single source of truth the i18n sweep writes.
const localeUrls = import.meta.glob<string>(
  "./locales/*.json",
  { eager: true, query: "?url", import: "default" },
);

function codeFromPath(path: string): string {
  return path.replace("./locales/", "").replace(".json", "");
}

/** Language code → the URL its catalog was emitted to. */
const LOCALE_URLS: Record<string, string> = (() => {
  const out: Record<string, string> = {};
  for (const [path, url] of Object.entries(localeUrls)) out[codeFromPath(path)] = url;
  return out;
})();

/** Every language we have a catalog for, without loading any of them. */
function haveCatalog(code: string): boolean {
  return code === "en" || code in LOCALE_URLS;
}

/** Catalogs parsed so far this session. `en` is bundled and always present —
 *  it is the fallback, so it may never depend on a file read succeeding. */
const LOADED: Record<string, Record<string, string>> = { en };

/** Fetch and parse one catalog, synchronously. Returns null on any failure.
 *
 *  Synchronous XHR, deliberately, and it is the only one in the app. The
 *  alternative is not "an async load that is a bit later" — it is the D-216
 *  bug: the module-level t() tables below `initI18n` evaluate in the same tick,
 *  so a catalog that arrives in a microtask arrives after they are already
 *  built, in English. One local read of ~400 KB off the app's own asset
 *  protocol buys the whole 56-language UI its correctness back, and it replaces
 *  117 ms of compile that used to happen on every launch in every language.
 *
 *  Fails soft in both directions: a language whose file cannot be read, or
 *  whose contents are not an object, leaves the UI in English rather than in
 *  raw keys. `fallbackLng: "en"` covers a catalog that loads but is
 *  incomplete; this covers one that does not load at all. */
function _loadCatalog(code: string): Record<string, string> | null {
  const cached = LOADED[code];
  if (cached) return cached;
  const url = LOCALE_URLS[code];
  if (!url) return null;
  // Says so out loud. The fallback is English, which is a perfectly usable app
  // — and that is exactly why a silent failure here would be the bad kind:
  // nothing looks broken, the interface is simply in the wrong language, and
  // nobody would think to file it as a load error. One line in the console is
  // the difference between "the translation is missing" and "the catalog did
  // not arrive", and the bug report carries it.
  const give_up = (why: string): null => {
    console.warn(`[i18n] catalog for "${code}" did not load (${why}) — falling back to English`);
    return null;
  };
  try {
    const xhr = new XMLHttpRequest();
    xhr.open("GET", url, false);
    xhr.send();
    if (xhr.status !== 0 && (xhr.status < 200 || xhr.status >= 300)) {
      return give_up(`HTTP ${xhr.status}`);
    }
    const parsed: unknown = JSON.parse(xhr.responseText);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return give_up("not a JSON object");
    }
    const catalog = parsed as Record<string, string>;
    LOADED[code] = catalog;
    return catalog;
  } catch (e) {
    return give_up(String(e));
  }
}

// Locale codes that were options once and are not any more, mapped to what
// replaced them. Without this the rename alone would reset every existing
// Simplified-Chinese user to English: a saved code with no catalog behind it
// resolves to "en" silently, in initI18n and in setLanguage alike.
const RETIRED_UI_LANGUAGES: Record<string, string> = { zh: "zh-Hans" };

/** A saved or requested code, mapped through the retired-alias table. */
function resolveUiCode(code: string): string {
  return RETIRED_UI_LANGUAGES[code] ?? code;
}

function savedLanguage(): string {
  try {
    return resolveUiCode(localStorage.getItem(STORAGE_KEY) || "en");
  } catch {
    return "en";
  }
}

/** Apply one `data-i18n`/`data-i18n-html` spec to an element.
 *  Segment syntax: "key" → the element's own content; "[attr]key" → an attribute;
 *  multiple segments separated by ";" (e.g. "[aria-label]a.b;[title]a.c").
 *  `asHtml` decides how the non-attribute (content) segment is written:
 *    - false → `textContent` (plain chrome; children would be wiped, so only for
 *              text-only elements — this is the default `data-i18n` behaviour);
 *    - true  → `innerHTML`   (prose that carries inline `<strong>/<em>/<a>/<code>/
 *              <br>` — the translated value keeps those tags verbatim).
 *  Attribute segments are ALWAYS written as plain text regardless of `asHtml`. */
function applySpec(el: HTMLElement, spec: string | null, asHtml: boolean): void {
  if (!spec) return;
  for (const seg of spec.split(";")) {
    const trimmed = seg.trim();
    if (!trimmed) continue;
    const m = trimmed.match(/^\[([^\]]+)\](.+)$/);
    if (m) el.setAttribute(m[1], i18next.t(m[2]));
    else if (asHtml) el.innerHTML = i18next.t(trimmed);
    else el.textContent = i18next.t(trimmed);
  }
}

/** Apply every `[data-i18n]` / `[data-i18n-html]` element under `root` for the
 *  active language. `data-i18n` writes text (safe for text-only nodes);
 *  `data-i18n-html` writes innerHTML (prose with inline formatting tags). The
 *  values come from our own generated catalogs (Gemini output of our English), so
 *  the innerHTML is first-party — but keep prose strings to plain formatting tags,
 *  never inject user/network data through this path. */
export function translateDOM(root: ParentNode = document): void {
  root.querySelectorAll<HTMLElement>("[data-i18n], [data-i18n-html]").forEach((el) => {
    applySpec(el, el.getAttribute("data-i18n"), false);
    applySpec(el, el.getAttribute("data-i18n-html"), true);
  });
}

/** Switch UI language: lazy-load its catalog (if not `en`/not yet loaded),
 *  re-render the DOM, set text direction, and persist the choice. */
export async function setLanguage(code: string): Promise<void> {
  code = resolveUiCode(code);
  // Only the boot language is registered (see LOCALE_URLS), so a switch to any
  // other one loads its catalog here — synchronously, the same way init does,
  // because the caller expects the DOM re-render below to be in the new
  // language and not one tick behind it. Unknown, ungenerated or unreadable
  // falls back to English.
  if (code !== "en" && !i18next.hasResourceBundle(code, "translation")) {
    const catalog = _loadCatalog(code);
    if (catalog) i18next.addResourceBundle(code, "translation", catalog);
    else code = "en";
  }
  await i18next.changeLanguage(code);
  document.documentElement.lang = code;
  document.documentElement.dir = RTL_CODES.has(code) ? "rtl" : "ltr";
  try {
    localStorage.setItem(STORAGE_KEY, code);
  } catch {
    /* private mode — non-fatal */
  }
  translateDOM();
}

/** The language the UI is rendering in right now (after fallbacks). */
export function activeUiLanguage(): string {
  return i18next.language || "en";
}

/** Fill any language <select> with the UI languages, `active` selected. Shared
 *  by the header switcher and the onboarding guide's first screen, so the two
 *  lists cannot drift. */
export function fillLanguageSelect(sel: HTMLSelectElement, active: string): void {
  sel.innerHTML = "";
  for (const { code, name } of UI_LANGUAGES) {
    const opt = document.createElement("option");
    opt.value = code;
    opt.textContent = name;
    if (code === active) opt.selected = true;
    sel.appendChild(opt);
  }
}

/** Persist a language choice, then hard-reload.
 *
 *  `data-i18n` chrome could be updated live via setLanguage(), but a lot of UI
 *  text is built in JS from module-level t() lookup tables (PHASE_LABELS,
 *  VOICE_LABELS, the library status chips, the reasoning badge, …) that are
 *  evaluated ONCE at boot and would keep the old language. Reloading rebuilds
 *  every one of them in the new language. A live translation keeps running in
 *  the sidecar and the UI reattaches on boot. */
export function switchLanguageTo(code: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, code);
  } catch {
    /* private mode — non-fatal; fall back to a live (chrome-only) switch */
    void setLanguage(code);
    return;
  }
  window.location.reload();
}

/** Fill the #ui-lang-select switcher and wire its change handler. */
function wireLangSwitcher(active: string): void {
  const sel = document.getElementById("ui-lang-select") as HTMLSelectElement | null;
  if (!sel) return;
  fillLanguageSelect(sel, active);
  sel.addEventListener("change", () => switchLanguageTo(sel.value));
}

/** Boot i18n. Synchronous for `en` (bundled); the saved non-English language,
 *  if any, is applied right after. Safe to call before the Tauri boot. */
export function initI18n(): void {
  const active = savedLanguage();
  // Resolve to a language we actually have a catalog for; unknown → English.
  let lng = active === "en" || haveCatalog(active) ? active : "en";
  // TWO catalogs, never 56: the active language and the English fallback. The
  // load is synchronous, so by the time init returns t() answers in `lng` —
  // including for the module-level tables evaluated right after this call
  // during import (D-216). A catalog that will not load demotes the whole
  // session to English rather than leaving the UI in raw keys.
  const resources: Record<string, { translation: Record<string, string> }> = {
    en: { translation: en },
  };
  if (lng !== "en") {
    const catalog = _loadCatalog(lng);
    if (catalog) resources[lng] = { translation: catalog };
    else lng = "en";
  }
  // Synchronous init. i18next.init runs synchronously when resources are inline
  // (no async backend), so t() returns `lng` strings immediately.
  void i18next.init({
    lng,
    fallbackLng: "en",
    resources,
    keySeparator: false,
    nsSeparator: false,
    interpolation: { escapeValue: false },
  });
  document.documentElement.lang = lng;
  document.documentElement.dir = RTL_CODES.has(lng) ? "rtl" : "ltr";
  wireLangSwitcher(active);
  translateDOM();
}
