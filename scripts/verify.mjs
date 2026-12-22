#!/usr/bin/env node
// The definition of "green" in one command.
//
// CLAUDE.md requires that `main` is "alltid i grönt skick lokalt" — but until
// this file, green was an oral tradition: four commands a session had to
// remember, in a repo whose package.json had no test script at all and whose
// CI never runs a test. This is the written-down version, and the only copy.
//
//   npm run verify              # tsc + i18n-audit + pytest + cargo test
//   npm run verify -- --fast    # the two that finish in seconds
//   npm run verify -- --no-rust # everything but cargo — what CI runs, because
//                               # building the Tauri crate on a Linux runner
//                               # means apt-installing webkit2gtk first
//
// Every step runs even when an earlier one fails: a run that stops at the
// first red tells you one thing, and you pay the same wall-clock either way.
//
// The i18n step is special. `i18n-audit.mjs` reports by printing and always
// exits 0, so an exit code cannot be the signal — this parses the TOTAL line
// and treats any finding as failure. If that line ever stops matching, the
// step fails loudly rather than passing silently (a check that quietly stops
// checking is worse than no check — see check-prod-safety.mjs).

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

// fileURLToPath, not .pathname: on Windows the latter yields "/C:/Users/..."
// — a leading slash that no fs call accepts.
const ROOT = fileURLToPath(new URL("..", import.meta.url));
const fast = process.argv.includes("--fast");
const noRust = fast || process.argv.includes("--no-rust");

/** The venv interpreter, which lives in a different place per platform.
 *  Bare `python` is not a substitute: it resolves to whatever is on PATH,
 *  which is how a machine ends up running the suite against dependencies
 *  that pyproject.toml does not pin. */
const PY = process.platform === "win32"
  ? join(ROOT, ".venv", "Scripts", "python.exe")
  : join(ROOT, ".venv", "bin", "python");

if (!existsSync(PY)) {
  console.error(`No venv interpreter at ${PY}\n` +
                `Create it, then: ${PY} -m pip install -e .`);
  process.exit(1);
}

const run = (cmd, args, opts = {}) =>
  spawnSync(cmd, args, { cwd: ROOT, encoding: "utf8", shell: false, ...opts });

const results = [];
const record = (name, ok, note) => {
  results.push({ name, ok, note });
  console.log(`${ok ? "  ok  " : " FAIL "} ${name}${note ? " — " + note : ""}`);
};

// ── 1. TypeScript ────────────────────────────────────────────────────────────
{
  // node against the package's own entry point, not `npx`: spawning a .cmd
  // shim without a shell is EINVAL on Windows, and a shell would be one more
  // thing that differs per machine.
  const r = run(process.execPath, [join(ROOT, "node_modules", "typescript", "bin", "tsc"),
                                   "--noEmit"]);
  const out = (r.stdout || "") + (r.stderr || "");
  record("tsc --noEmit", r.status === 0,
         r.status === 0 ? null : out.trim().split("\n").slice(0, 3).join(" · "));
}

// ── 2. i18n coverage ─────────────────────────────────────────────────────────
{
  const r = run("node", ["scripts/i18n-audit.mjs"]);
  const out = (r.stdout || "") + (r.stderr || "");
  const m = out.match(/TOTAL:\s*(\d+)/);
  if (!m) {
    record("i18n-audit", false, "TOTAL line not found — the audit's output shape changed");
  } else {
    const n = Number(m[1]);
    record("i18n-audit", n === 0, n === 0 ? null : `${n} untranslated string(s)`);
  }
}

if (!fast) {
  // ── 3. Python suite ────────────────────────────────────────────────────────
  {
    const r = run(PY, ["-m", "pytest", "-q"], { stdio: ["ignore", "pipe", "pipe"] });
    const out = (r.stdout || "") + (r.stderr || "");
    const lines = out.trim().split("\n").filter(Boolean);
    const tail = lines[lines.length - 1] || "";
    record("pytest", r.status === 0, tail.slice(0, 120));
    // The summary line alone says "9 failed" and not WHICH nine, which is
    // exactly the diagnosis you need and the only copy of it — the runner's
    // log holds nothing else, so a red gate on CI could not be read at all
    // (v0.4.0, 2026-09-04: nine failures on Windows, undiagnosable from the
    // log, and the tag had already been pushed). pytest's own
    // "short test summary info" block carries the names; print it on failure.
    if (r.status !== 0) {
      const i = lines.findIndex((l) => l.includes("short test summary info"));
      const failing = (i === -1 ? lines.filter((l) => l.startsWith("FAILED") || l.startsWith("ERROR"))
                                : lines.slice(i + 1)).filter((l) => /^(FAILED|ERROR)/.test(l));
      for (const line of failing) console.log(`         ${line}`);
    }
  }

}

if (!noRust) {
  // ── 4. Rust suite ──────────────────────────────────────────────────────────
  {
    const r = run("cargo", ["test", "--quiet"], { cwd: join(ROOT, "src-tauri") });
    const out = (r.stdout || "") + (r.stderr || "");
    // cargo prints one "test result:" per binary and the last one is the doc
    // tests, which are empty here — reporting that line alone says "0 passed"
    // after 212 of them did. Sum instead.
    let passed = 0, failed = 0, bins = 0;
    for (const m of out.matchAll(/test result: \w+\. (\d+) passed; (\d+) failed/g)) {
      passed += Number(m[1]); failed += Number(m[2]); bins++;
    }
    record("cargo test", r.status === 0,
           bins ? `${passed} passed, ${failed} failed (${bins} binaries)`
                : "no test result line — cargo's output shape changed");
  }
}

// ── verdict ──────────────────────────────────────────────────────────────────
const failed = results.filter((r) => !r.ok);
console.log(failed.length === 0
  ? `\nGREEN — ${results.length} step(s) passed` +
    (fast ? " (fast: pytest and cargo skipped)" : noRust ? " (cargo skipped)" : "")
  : `\nRED — ${failed.map((f) => f.name).join(", ")}`);
process.exit(failed.length === 0 ? 0 : 1);
