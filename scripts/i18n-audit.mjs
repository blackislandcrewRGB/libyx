#!/usr/bin/env node
// i18n completeness audit: lists every user-visible English string not yet
// covered by data-i18n (HTML) or t() (JS). Prints a countdown to zero.
//   node scripts/i18n-audit.mjs            # summary counts
//   node scripts/i18n-audit.mjs --list     # + every finding with location
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parse } from "node-html-parser";

// fileURLToPath, not .pathname: on Windows the latter yields "/C:/Users/..."
// — a leading slash that no fs call accepts. This script had never run there.
const ROOT = fileURLToPath(new URL("..", import.meta.url));
const list = process.argv.includes("--list");
const hasWord = (s) => /[A-Za-z]{3,}/.test(s || "");
// Proper nouns / brand / model ids / universal tokens that must NOT be translated.
const DENY = /^(<!doctype.*|Libyx|Anthropic|OpenAI|Google|Mistral|OpenRouter|Beta|EPUB|API|o3|esc|GPT[-\s.].*|Claude .*|Gemini .*|Mistral .*|DeepSeek.*|Llama.*|Ko-fi)$/i;
const isProperNoun = (s) => DENY.test((s || "").trim());
// Bare URLs / domains / console paths (no spaces, dot-separated, optional path) are
// not translatable — e.g. "console.anthropic.com", "aistudio.google.com/billing".
const isUrl = (s) => /^(https?:\/\/)?[a-z0-9-]+(\.[a-z0-9-]+)+(\/\S*)?$/i.test((s || "").trim());
const SKIP_TAGS = new Set(["SCRIPT", "STYLE", "SVG", "PATH", "OPTGROUP", "CODE", "PRE"]);
const ATTRS = ["placeholder", "title", "aria-label"];

// ── HTML audit ───────────────────────────────────────────────────────────────
const html = readFileSync(ROOT + "index.html", "utf8");
const root = parse(html, { comment: false });
const htmlText = [], htmlAttr = [], htmlProse = [];

function coveredAttrs(spec) {
  const set = new Set();
  let text = false;
  for (const seg of (spec || "").split(";")) {
    const m = seg.trim().match(/^\[([^\]]+)\](.+)$/);
    if (m) set.add(m[1]);
    else if (seg.trim()) text = true;
  }
  return { set, text };
}

// Is this node inside a deferred-prose container (info-popover / onboarding /
// how-libyx / api-help)? Those are the data-i18n-html phase, tracked separately.
function inProse(node) {
  let n = node;
  while (n && n.nodeType === 1) {
    const cls = n.getAttribute("class") || "";
    const id = n.getAttribute("id") || "";
    if (/info-popover|onboarding|terms-gate|help-modal/.test(cls) ||
        /how-libyx-modal|api-help-modal|onboarding-dialog|terms-gate/.test(id)) return true;
    n = n.parentNode;
  }
  return false;
}

function walk(node) {
  if (node.nodeType !== 1) return;
  const tag = node.rawTagName ? node.rawTagName.toUpperCase() : "";
  if (SKIP_TAGS.has(tag)) return;
  const htmlSpec = node.getAttribute("data-i18n-html");
  const spec = node.getAttribute("data-i18n") || htmlSpec;
  const cov = coveredAttrs(spec);
  // own direct text (text-type children only)
  const ownText = node.childNodes
    .filter((c) => c.nodeType === 3)
    .map((c) => c.rawText)
    .join("")
    .replace(/&[a-z]+;/g, " ")
    .trim();
  if (hasWord(ownText) && tag !== "OPTION" && !isProperNoun(ownText) && !isUrl(ownText) && !(spec && cov.text)) {
    (inProse(node) ? htmlProse : htmlText).push({ tag, text: ownText.slice(0, 70) });
  }
  for (const a of ATTRS) {
    const v = node.getAttribute(a);
    if (hasWord(v) && !cov.set.has(a)) htmlAttr.push({ tag, attr: a, text: (v || "").slice(0, 60) });
  }
  // A data-i18n-html node's innerHTML is fully replaced at runtime, so its whole
  // subtree (inline <strong>/<em>/<a> text) is covered — don't flag descendants.
  if (htmlSpec && cov.text) return;
  node.childNodes.forEach(walk);
}
walk(root);

// ── JS audit (main.ts) ───────────────────────────────────────────────────────
const main = readFileSync(ROOT + "src/main.ts", "utf8").split("\n");
const js = [];
const SINK = /\.(textContent|innerHTML|placeholder|title)\s*(=|\+=)\s*(["'`])/;
const SETATTR = /\.setAttribute\(\s*["'](?:aria-label|title|placeholder)["']\s*,\s*(["'`])/;
main.forEach((ln, i) => {
  // a sink assigned a raw string/template literal (not t(...) and not a bare var)
  let m = ln.match(SINK) || ln.match(SETATTR);
  if (!m) return;
  // any t() call on the line → already localized (embedded literals are class
  // names / format glue inside an innerHTML template that also calls t()).
  if (/\bt\(/.test(ln)) return;
  // Extract just the assigned string literal: from the opening quote (last
  // capture group) to the next same quote — NOT the rest of the line (which may
  // hold trailing code like `; el.className = "x"`). Then drop `${…}`
  // interpolations so bare variable names don't count as translatable words.
  const q = m[m.length - 1];
  const rest = ln.slice(ln.indexOf(m[0]) + m[0].length);
  const end = rest.indexOf(q);
  const literal = (end >= 0 ? rest.slice(0, end) : rest)
    .replace(/\$\{[^}]*\}/g, "")
    // A nested template inside a ternary ends the slice mid-`${`, so the
    // expression's own identifiers survive as words — `. ${badge ? ` read as
    // the word "badge". An unterminated interpolation is not prose either.
    .replace(/\$\{[^}]*$/, "")
    // Markup, closed or not. `<b>Hello</b>` still yields "Hello"; a hand-built
    // `'<svg width="140" …'` yields nothing. Attribute and tag names are not
    // user-visible text — the HTML pass skips SVG for exactly this reason.
    .replace(/<[^>]*>?/g, "");
  if (hasWord(literal)) js.push({ line: i + 1, text: ln.trim().slice(0, 90) });
});

// ── report ───────────────────────────────────────────────────────────────────
console.log("── CHROME (actionable now) ──");
console.log(`  HTML element text (no data-i18n): ${htmlText.length}`);
console.log(`  HTML attributes (uncovered): ${htmlAttr.length}`);
console.log(`  JS literal/template sinks (not t()): ${js.length}`);
console.log(`  CHROME SUBTOTAL: ${htmlText.length + htmlAttr.length + js.length}`);
console.log("── PROSE (data-i18n-html phase) ──");
console.log(`  info-popover / onboarding / how-libyx / api-help fragments: ${htmlProse.length}`);
console.log(`══ TOTAL: ${htmlText.length + htmlAttr.length + js.length + htmlProse.length}`);
if (list) {
  console.log("\n=== HTML TEXT (chrome) ===");
  htmlText.forEach((f) => console.log(`  <${f.tag}> ${f.text}`));
  console.log("\n=== HTML ATTRS ===");
  htmlAttr.forEach((f) => console.log(`  <${f.tag}> [${f.attr}] ${f.text}`));
  console.log("\n=== JS ===");
  js.forEach((f) => console.log(`  ${f.line}: ${f.text}`));
  console.log("\n=== PROSE (data-i18n-html phase) ===");
  htmlProse.forEach((f) => console.log(`  <${f.tag}> ${f.text}`));
}
