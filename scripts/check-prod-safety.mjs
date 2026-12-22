#!/usr/bin/env node
// Fails if any browser-harness or fixture code reached the production bundle.
//
// The harness is dev-only by construction: the block in index.html is guarded
// on `import.meta.env.DEV`, which Vite replaces with `false`, and every import
// from the app into `dev/fixtures/` is `import type`, which the compiler
// erases. Both of those are ASSUMPTIONS until something checks them. This is
// the something.
//
// Run: npm run check:prod-safety   (also runs as part of npm run build)

import { readdirSync, readFileSync, statSync, existsSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

// fileURLToPath, not .pathname: on Windows the latter yields "/C:/Users/..."
// — a leading slash that no fs call accepts. This script had never run there.
const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DIST = join(ROOT, "dist");
const DEV = join(ROOT, "dev");

/** Strings that must not appear in a production build.
 *
 *  Each one is checked against the `dev/` sources first — see `assertLive`
 *  below. A marker that no longer exists in the source cannot catch a leak,
 *  and a check that silently stops checking is worse than no check. */
const MARKERS = [
  // The console API and the shim's own voice.
  "__libyxHarness",
  "[harness]",
  "libyx.harness.scenario",
  // Fixture content — distinctive enough that a match is not a coincidence.
  "The Quiet Hours",
  "Salt and Iron",
  "夜の図書館と失われた手紙",
  "fångstman",
  "A Complete and Unabridged Account",
  // Scenario plumbing.
  "0.3.6-harness",
  "no fixture for",
];

function walk(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) out.push(...walk(p));
    else out.push(p);
  }
  return out;
}

function fail(lines) {
  console.error("\n✗ production-safety check FAILED\n");
  for (const l of lines) console.error("  " + l);
  console.error("");
  process.exit(1);
}

// ── 1. The markers must still be real ──────────────────────────────────────
// Without this the check rots: rename `__libyxHarness` and every assertion
// below passes forever, on a bundle nobody is checking any more.
function assertLive() {
  const devText = walk(DEV)
    .filter(p => /\.(ts|mjs|js|html)$/.test(p))
    .map(p => readFileSync(p, "utf8"))
    .join("\n");
  const dead = MARKERS.filter(m => !devText.includes(m));
  if (dead.length) {
    fail([
      "These markers no longer appear anywhere in dev/, so they can no longer",
      "catch a leak. Update MARKERS in scripts/check-prod-safety.mjs:",
      ...dead.map(m => `  · ${JSON.stringify(m)}`),
    ]);
  }
  return MARKERS.length;
}

// ── 2. The bundle must not contain them ────────────────────────────────────
function assertClean() {
  if (!existsSync(DIST)) {
    fail(["dist/ does not exist — run `vite build` first."]);
  }
  const files = walk(DIST).filter(p => /\.(js|css|html|map)$/.test(p));
  if (files.length === 0) {
    fail(["dist/ holds no js/css/html — did the build produce anything?"]);
  }
  const hits = [];
  for (const f of files) {
    const text = readFileSync(f, "utf8");
    for (const m of MARKERS) {
      if (text.includes(m)) hits.push(`${relative(ROOT, f)}  ←  ${JSON.stringify(m)}`);
    }
  }
  if (hits.length) {
    fail([
      "Harness or fixture code reached the production bundle:",
      ...hits.map(h => "  · " + h),
      "",
      "The guard in index.html should have eliminated it. Check that the",
      "condition is still `import.meta.env.DEV && ...` — a runtime-only check",
      "(e.g. reading window at run time) cannot be statically removed.",
      "Check too that dev/fixtures/ still imports app types with `import type`.",
    ]);
  }
  return files.length;
}

// ── 3. No chunk may originate in dev/ ──────────────────────────────────────
function assertNoDevChunk() {
  const bad = walk(DIST).filter(p => /(^|[/\\])(harness|fixtures?)[-.]/i.test(p));
  if (bad.length) {
    fail([
      "The build emitted a chunk that looks like harness code:",
      ...bad.map(p => "  · " + relative(ROOT, p)),
    ]);
  }
}

const markers = assertLive();
const files = assertClean();
assertNoDevChunk();
console.log(
  `✓ production-safety: ${markers} markers, all live in dev/, none in ${files} built files`,
);
