// Apply i18n chunk files to a target source file (main.ts or index.html) + en.json.
// Idempotent-safe: only applies an edit whose old_string currently matches EXACTLY
// once (already-applied or stale edits are skipped and reported). This is the
// consolidation step for the subagent extraction pipeline — subagents return
// { edits:[{old_string,new_string}], keys:{k:v} } (or an array of
// {old_string,new_string,key,english}); this applies them safely.
//
// Usage:
//   node scripts/i18n-apply.mjs [--apply] [--target src/main.ts] chunk1.json chunk2.json ...
//   (default target: src/main.ts. Use --target index.html for HTML chrome.)
//   Dry-run without --apply to validate matches first.
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
// fileURLToPath, not .pathname: on Windows the latter yields "/C:/Users/..."
// — a leading slash that no fs call accepts. This script had never run there.
const ROOT = fileURLToPath(new URL("..", import.meta.url));
const EN = `${ROOT}src/i18n/locales/en.json`;

const args = process.argv.slice(2);
const apply = args.includes("--apply");
const all = args.includes("--all"); // replace EVERY occurrence (value-keyed chrome)
const ti = args.indexOf("--target");
const TARGET = `${ROOT}${ti >= 0 ? args[ti + 1] : "src/main.ts"}`;
const files = args.filter((a) => a.endsWith(".json"));

let src = readFileSync(TARGET, "utf8");
const en = JSON.parse(readFileSync(EN, "utf8"));
const count = (h, n) => h.split(n).length - 1;

function load(path) {
  const j = JSON.parse(readFileSync(path, "utf8"));
  if (Array.isArray(j)) {
    return {
      edits: j.map((c) => ({ old: c.old_string, new: c.new_string })),
      keys: Object.fromEntries(j.map((c) => [c.key, c.english])),
    };
  }
  return {
    edits: (j.edits || []).map((e) => ({ old: e.old_string, new: e.new_string })),
    keys: j.keys || {},
  };
}

let applied = 0, skipped = [], mergedKeys = 0, collisions = [];
for (const f of files) {
  const { edits, keys } = load(f);
  for (const e of edits) {
    if (!e.old || !e.new) { skipped.push(`${f}: empty`); continue; }
    const n = count(src, e.old);
    if (all) {
      // value-keyed chrome: same English → same key, replace every occurrence.
      // 0-match is harmless (already covered by a sibling region's edit).
      if (n === 0) { skipped.push(`${f}: 0-match ${JSON.stringify(e.old).slice(0, 60)}`); continue; }
      src = src.split(e.old).join(e.new);
      applied += n;
      continue;
    }
    if (n !== 1) { skipped.push(`${f}: ${n}-match ${JSON.stringify(e.old).slice(0, 60)}`); continue; }
    src = src.replace(e.old, e.new);
    applied++;
  }
  for (const [k, v] of Object.entries(keys)) {
    if (k in en && en[k] !== v) { collisions.push(`${k}: "${en[k]}" vs "${v}"`); continue; }
    if (!(k in en)) mergedKeys++;
    en[k] = v;
  }
}

console.log(`target ${TARGET.replace(ROOT, "")} | edits applied ${applied} | skipped ${skipped.length} | new keys ${mergedKeys} | collisions ${collisions.length}`);
if (skipped.length) console.log("SKIPPED:\n  " + skipped.slice(0, 30).join("\n  "));
if (collisions.length) console.log("COLLISIONS:\n  " + collisions.slice(0, 20).join("\n  "));

if (apply) {
  writeFileSync(TARGET, src);
  writeFileSync(EN, JSON.stringify(en, null, 2) + "\n");
  console.log(`WROTE ${TARGET.replace(ROOT, "")} + en.json`);
}
