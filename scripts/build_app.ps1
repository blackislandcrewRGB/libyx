#Requires -Version 5.1
# scripts/build_app.ps1 — Windows build entry point for Libyx.
#
# NOTE: This is an untested draft prepared on macOS (2026-05-21).
# It mirrors scripts/build_app.sh steps 1-6 but cannot be verified until
# run on the Windows machine (Phase 1-2 in docs/WINDOWS_PORT_PLAN.md).
# Do not treat this as a validated build until a successful [PC] run.
#
# Build order (mirrors build_app.sh):
#   1. Clean transient artifacts + bake git SHA into app/_build_info.py
#   2. Build PyInstaller sidecar (libyx-sidecar.spec → dist/libyx-sidecar/)
#   3. Stage binary (.exe) + _internal/ into src-tauri/
#   4. Patch tauri.conf.json to add externalBin + resources (restored on exit)
#   5. npm run tauri build  →  NSIS installer under target/release/bundle/nsis/
#   6. Restore tauri.conf.json + remove app/_build_info.py (try/finally)
#   7. (SKIPPED) Frameworks symlink — macOS-only; PyInstaller on Windows
#      resolves _internal/ via PYTHONHOME, no symlink needed.
#   8. Code signing — placeholder; Authenticode is Fas 2 (see NOTE below).
#
# Usage: pwsh -File scripts\build_app.ps1
#        (or from a PS prompt in the repo root: & scripts\build_app.ps1)
#
# Prerequisites: Python with pyinstaller, Rust (MSVC toolchain), Node/npm
#   all on PATH.  rustup puts cargo in %USERPROFILE%\.cargo\bin automatically.

$ErrorActionPreference = 'Stop'

# Resolve repo root (the parent of the directory containing this script).
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = Split-Path -Parent $ScriptDir
Set-Location $RepoRoot

# Make sure cargo/rustc are on PATH (rustup installer usually does this;
# defensive prepend in case the env hasn't been refreshed yet).
$CargoEnvBin = Join-Path $env:USERPROFILE '.cargo\bin'
if (Test-Path $CargoEnvBin) {
    $env:PATH = "$CargoEnvBin;$env:PATH"
}

$SidecarName  = 'libyx-sidecar'
$ExeExt       = '.exe'           # hardcoded — this script is Windows-only
$HostTuple    = (& rustc --print host-tuple 2>&1).Trim()
if ($LASTEXITCODE -ne 0) { throw "rustc --print host-tuple failed (exit $LASTEXITCODE)" }

$BinaryDest   = "src-tauri\binaries\$SidecarName-$HostTuple$ExeExt"
$InternalDest = 'src-tauri\_internal'
$LogFile      = Join-Path $RepoRoot 'build.log'

# Transcript captures all console output to build.log (mirrors build_app.sh
# exec > >(tee -a "$LOG_FILE") 2>&1).  -Force overwrites any previous run.
Start-Transcript -Path $LogFile -Force | Out-Null

Write-Host "=== Libyx — production build (Windows) ==="
Write-Host "Date:       $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "Host tuple: $HostTuple"
Write-Host "Sidecar:    $SidecarName"
Write-Host "Log:        $LogFile"
Write-Host ""

try {
    # 1. Clean
    # Mirrors bash step [1/7].  Use -ErrorAction SilentlyContinue so the
    # Remove-Items are no-ops when the targets don't exist (idempotent run).
    Write-Host "--- [1/7] Cleaning transient artifacts ---"
    foreach ($dir in @('build', 'dist')) {
        if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    }
    if (Test-Path $BinaryDest)   { Remove-Item -Force $BinaryDest }
    if (Test-Path $InternalDest) { Remove-Item -Recurse -Force $InternalDest }

    # 1b. Bake git SHA into app/_build_info.py for calibration.py to read in
    #     the bundle.  Removed in the finally block (mirrors bash trap EXIT).
    $GitSha = (& git rev-parse HEAD 2>&1).Trim()
    if ($LASTEXITCODE -ne 0) { throw "git rev-parse HEAD failed" }
    Set-Content -Path 'app\_build_info.py' -Value "GIT_SHA = `"$GitSha`""
    Write-Host "  git_sha: $GitSha"

    # 2. PyInstaller sidecar
    Write-Host "--- [2/7] Building sidecar: $SidecarName.spec ---"
    & pyinstaller "$SidecarName.spec"
    if ($LASTEXITCODE -ne 0) { throw "pyinstaller failed (exit $LASTEXITCODE)" }
    Write-Host "  Built: dist\$SidecarName\"

    # 3. Stage into Tauri tree
    # Tauri 2 sidecar convention: tauri.conf.json references `binaries/<name>`,
    # and Tauri's CLI appends `-<target-triple>.exe` on Windows when locating
    # the on-disk binary.  BINARY_DEST must match that naming exactly.
    Write-Host "--- [3/7] Staging sidecar into src-tauri\ ---"
    New-Item -ItemType Directory -Force -Path 'src-tauri\binaries' | Out-Null
    Copy-Item "dist\$SidecarName\$SidecarName$ExeExt" $BinaryDest
    # _internal/ must not exist before the copy (clean step above ensures this);
    # otherwise Copy-Item -Recurse would nest it inside an existing directory.
    Copy-Item -Recurse "dist\$SidecarName\_internal" $InternalDest
    Write-Host "  Binary:    $BinaryDest"
    Write-Host "  _internal: $InternalDest"

    # 3a. Licence texts of everything just bundled (D-737); see build_app.sh.
    & python scripts\collect_licenses.py --bundle "dist\$SidecarName" `
        --target x86_64-pc-windows-msvc --out "$InternalDest\THIRD_PARTY_LICENSES.txt"
    if ($LASTEXITCODE -ne 0) { throw "collect_licenses failed (exit $LASTEXITCODE)" }

    # 4. Patch tauri.conf.json (Python preserves JSON structure; not sed/regex)
    # The Python snippet is identical to build_app.sh — forward-slash paths in
    # the JSON literals are intentional; Tauri reads them cross-platform.
    # Restored in the finally block via `git checkout`.
    Write-Host "--- [4/7] Patching src-tauri\tauri.conf.json ---"
    $PatchScript = @'
import json
from pathlib import Path

p = Path("src-tauri/tauri.conf.json")
conf = json.loads(p.read_text())
conf["bundle"]["externalBin"] = ["binaries/libyx-sidecar"]
conf["bundle"]["resources"]   = {"_internal/": "_internal/"}
p.write_text(json.dumps(conf, indent=2) + "\n")
print("  externalBin + resources injected")
'@
    $PatchScript | python -
    if ($LASTEXITCODE -ne 0) { throw "tauri.conf.json patch failed (exit $LASTEXITCODE)" }

    # 5. Tauri build
    # bundle.targets = "all" in tauri.conf.json would emit both an NSIS
    # installer and an MSI on Windows. Libyx ships only NSIS, so pin the
    # bundle at build time with `--bundles nsis`. tauri.conf.json is left
    # as "all" so the macOS build (build_app.sh) still gets .app + .dmg.
    Write-Host "--- [5/7] npm run tauri build (NSIS only) ---"
    & npm run tauri build -- --bundles nsis
    if ($LASTEXITCODE -ne 0) { throw "npm run tauri build failed (exit $LASTEXITCODE)" }

} finally {
    # 6. Always restore tauri.conf.json and remove app/_build_info.py so
    #    git stays clean and `cargo check` works on fresh clones.
    #    Mirrors the bash `trap _restore_conf EXIT` pattern.
    #    Use -ErrorAction SilentlyContinue / ignore errors — don't mask a
    #    build failure with a cleanup failure.
    Write-Host "--- [6/7] Restoring src-tauri\tauri.conf.json ---"
    & git checkout -- 'src-tauri/tauri.conf.json' 2>$null
    Remove-Item -Force -ErrorAction SilentlyContinue 'app\_build_info.py'
}

# 7. Post-bundle Frameworks symlink — macOS-only; SKIPPED on Windows.
#    PyInstaller's bootloader on Windows sets PYTHONHOME to point directly
#    at _internal/, so no Frameworks → Resources/_internal symlink is needed
#    (this is noted in build_app.sh step 7's comment too).

# 8. Code signing (placeholder — Fas 2)
#
# NOTE: Authenticode signing (signtool.exe) is deferred to Fas 2.
# Until then, the NSIS installer is unsigned and Windows SmartScreen will
# show an "unknown publisher" prompt.  See docs/WINDOWS_PORT_PLAN.md §4 for
# signing options (OV cert ~€200-400/yr vs EV cert ~€300-600/yr + hardware token).
#
# When Fas 2 is ready, replace this block with something like:
#   signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 `
#     /f signing.pfx /p $env:SIGN_PASSWORD `
#     (Get-ChildItem 'src-tauri\target\release\bundle\nsis\*.exe')
Write-Host "--- [8/7] Code signing ---"
Write-Host "  NOTE: Authenticode signing is Fas 2 work — installer is unsigned."
Write-Host "        See docs\WINDOWS_PORT_PLAN.md §4 for signing options."

Write-Host ""
Write-Host "=== Build complete ==="
$InstallerPath = Get-ChildItem -Path 'src-tauri\target\release\bundle\nsis\*.exe' `
    -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($InstallerPath) {
    Write-Host "  Installer: $($InstallerPath.FullName)"
    Write-Host "  Size:      $([math]::Round($InstallerPath.Length / 1MB, 1)) MB"
    Write-Host ""
    Write-Host "  Sanity check: installer should be tens of MB."
    Write-Host "  A ~6 MB result means the sidecar injection (step 4) was missed."
}

Stop-Transcript | Out-Null
