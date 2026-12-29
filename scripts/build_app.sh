#!/usr/bin/env bash
# scripts/build_app.sh — single entry point for Libyx production build.
#
# Build order (PYINSTALLER_NOTES.md §Session 4, "Session 5 build-ordering"):
#   1. Clean transient artifacts
#   2. Build PyInstaller sidecar (libyx-sidecar.spec → dist/libyx-sidecar/)
#   3. Stage binary + _internal/ into src-tauri/
#   4. Patch tauri.conf.json to add externalBin + resources (restored on exit)
#   5. npm run tauri build
#   6. Restore tauri.conf.json
#   7. Post-bundle Frameworks symlink (src-tauri/scripts/symlink_internal.sh)
#
# Usage:
#   bash scripts/build_app.sh                  # arm64 (default, Apple Silicon)
#   bash scripts/build_app.sh --target x86_64  # Intel — Rosetta sidecar + x86_64 Tauri
#   bash scripts/build_app.sh --target arm64   # explicit arm64 (identical to default)
#
# The arm64 code path is left byte-for-byte equivalent to the pre-Intel-support
# behaviour: same PyInstaller invocation, same `npm run tauri build` (no --target
# flag), same bundle output path. Intel is strictly opt-in via --target x86_64.
#
# Idempotent: safe to re-run without manual cleanup.

set -euo pipefail

# Source Cargo environment if rustc is not already on PATH.
if ! command -v rustc &>/dev/null && [ -f "$HOME/.cargo/env" ]; then
    # shellcheck source=/dev/null
    source "$HOME/.cargo/env"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

SIDECAR_NAME="libyx-sidecar"

# ---- Architecture selection -------------------------------------------------
# Default: arm64 — identical to pre-Intel-support behaviour.
# Pass --target x86_64 to opt into the Rosetta/Intel build.
TARGET_ARCH="arm64"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET_ARCH="${2:-arm64}"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--target arm64|x86_64]" >&2
            exit 1
            ;;
    esac
done

case "$TARGET_ARCH" in
    arm64)
        # Derive HOST_TUPLE from the running Rust toolchain — same as before.
        HOST_TUPLE="$(rustc --print host-tuple)"
        TAURI_TARGET_FLAG=""
        X86_VENV=""
        ;;
    x86_64)
        if [ ! -x "/usr/local/bin/python3.12-intel64" ]; then
            echo "ERROR: /usr/local/bin/python3.12-intel64 not found." >&2
            echo "       Install Python 3.12 via the python.org universal2 package." >&2
            exit 1
        fi
        if ! rustup target list --installed 2>/dev/null | grep -q "^x86_64-apple-darwin"; then
            echo "ERROR: Rust target x86_64-apple-darwin is not installed." >&2
            echo "       Run: rustup target add x86_64-apple-darwin" >&2
            exit 1
        fi
        HOST_TUPLE="x86_64-apple-darwin"
        TAURI_TARGET_FLAG="--target x86_64-apple-darwin"
        X86_VENV="/tmp/libyx-x86-sidecar-venv"
        ;;
    *)
        echo "Unknown target: '$TARGET_ARCH' (supported: arm64, x86_64)" >&2
        exit 1
        ;;
esac

# Tauri 2 sidecar convention: tauri.conf.json references `binaries/<name>`,
# and Tauri's CLI appends `-<target-triple>` + `.exe`-on-Windows when locating
# the on-disk binary. We have to match that naming exactly when staging.
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*|Windows_NT) EXE_EXT=".exe" ;;
    *)                               EXE_EXT="" ;;
esac
BINARY_DEST="src-tauri/binaries/${SIDECAR_NAME}-${HOST_TUPLE}${EXE_EXT}"
INTERNAL_DEST="src-tauri/_internal"
LOG_FILE="$REPO_ROOT/build.log"

# Truncate log from previous run
: > "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== Libyx — production build ==="
echo "Date:       $(date)"
echo "Host tuple: $HOST_TUPLE"
echo "Target:     $TARGET_ARCH"
echo "Sidecar:    $SIDECAR_NAME"
echo "Log:        $LOG_FILE"
_VERSION=$(python3 -c "import json; print(json.load(open('src-tauri/tauri.conf.json'))['version'])")
echo "Version:    $_VERSION"
echo ""

# Restore tauri.conf.json on exit (error or success) so git stays clean
# and cargo check works on fresh clones without the binary.
_restore_conf() {
    git checkout -- src-tauri/tauri.conf.json 2>/dev/null || true
    rm -f app/_build_info.py
}
trap _restore_conf EXIT

# 1. Clean
echo "--- [1/7] Cleaning transient artifacts ---"
rm -rf build/ dist/
# On macOS: remove ALL arch-specific sidecar binaries so a stale x86_64 binary
# is never picked up by an arm64 build and vice versa.
# The '*-apple-darwin' glob is macOS-specific and cannot match Windows binaries
# (which are named '*-pc-windows-gnu.exe').
if [ "$(uname -s)" = "Darwin" ]; then
    rm -f "src-tauri/binaries/${SIDECAR_NAME}"-*-apple-darwin
else
    # Windows: only clean the target binary (EXE_EXT already set above).
    rm -f "$BINARY_DEST"
fi
rm -rf "$INTERNAL_DEST"
# Note: src-tauri/target/ is intentionally NOT cleaned — Rust incremental cache.

# 1b. Bake git SHA into _build_info.py for calibration.py to read in the bundle.
GIT_SHA="$(git rev-parse HEAD)"
printf 'GIT_SHA = "%s"\n' "$GIT_SHA" > app/_build_info.py
echo "  git_sha:  ${GIT_SHA}"

# 2a. (x86_64 only) Ensure isolated x86_64 Python venv with all dependencies.
#     arm64 builds skip this block entirely — it has no effect on the arm64 path.
if [ "$TARGET_ARCH" = "x86_64" ]; then
    echo "--- [2a/7] x86_64 Python venv at ${X86_VENV} ---"
    if ! arch -x86_64 "${X86_VENV}/bin/pyinstaller" --version &>/dev/null; then
        echo "  Venv missing or incomplete — creating..."
        arch -x86_64 /usr/local/bin/python3.12-intel64 -m venv "$X86_VENV"
    fi
    # Resolve deps on EVERY build, not just when the venv is missing. X86_VENV is a
    # persistent /tmp path reused across builds, so gating the install on
    # pyinstaller's presence (as this did until 2026-07-17) meant a changed pin in
    # pyproject.toml was never picked up: the x64 DMG would ship the OLD dependency
    # while the arm64 DMG shipped the new one — same release, same version number,
    # no build-time signal. pip is a fast no-op when the venv already satisfies
    # pyproject, so the cost of being correct here is a few seconds.
    echo "  Resolving dependencies against pyproject.toml..."
    arch -x86_64 "${X86_VENV}/bin/pip" install --quiet ".[package]"
    _x86_machine="$(arch -x86_64 "${X86_VENV}/bin/python3" \
        -c 'import platform; print(platform.machine())')"
    echo "  venv arch: ${_x86_machine}"
    if [ "$_x86_machine" != "x86_64" ]; then
        echo "ERROR: x86_64 venv reports arch='${_x86_machine}', expected x86_64." >&2
        exit 1
    fi
fi

# 2b. Preflight: can the interpreter that will run PyInstaller actually import
#     every runtime dependency?
#
# The arm64 path uses whatever `pyinstaller` is on PATH — the SYSTEM python — and
# never runs `pip install`. So a dependency added to pyproject.toml and installed
# into .venv is present for tests, present in CI (which builds a fresh venv), and
# ABSENT from a local arm64 .app. PyInstaller does not fail on a missing import;
# it simply omits the module, and the sidecar dies at runtime on the first call
# that needs it. Every check here exists because that failure is otherwise
# invisible until a user hits the feature.
echo "--- [2b/7] Sidecar dependency preflight ---"
if [ "$TARGET_ARCH" = "x86_64" ]; then
    _PREFLIGHT_PY=(arch -x86_64 "${X86_VENV}/bin/python3")
else
    _PREFLIGHT_PY=(python3)
    # Ask the pyinstaller launcher which interpreter it runs under, rather than
    # assuming `python3` and `pyinstaller` agree — on a machine with several
    # Pythons they frequently do not.
    _PI_PY="$(head -1 "$(command -v pyinstaller)" | sed 's|^#!||')"
    [ -x "$_PI_PY" ] && _PREFLIGHT_PY=("$_PI_PY")
fi
"${_PREFLIGHT_PY[@]}" - <<'PREFLIGHT' || exit 1
import importlib
import sys

# Import names, not distribution names — what PyInstaller has to find.
REQUIRED = [
    "lxml", "litellm", "dotenv", "mistralai", "anthropic",
    "google.genai", "openai", "httpx", "pydantic", "platformdirs", "aiosqlite",
    "py3langid", "pdfminer", "markdown_it",
]
missing = []
for name in REQUIRED:
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f"{name} ({type(exc).__name__})")
if missing:
    print(f"  Interpreter: {sys.executable}", file=sys.stderr)
    print("  MISSING runtime dependencies — the .app would be built without", file=sys.stderr)
    print("  them and fail at runtime, silently:", file=sys.stderr)
    for name in missing:
        print(f"    - {name}", file=sys.stderr)
    print(f"  Fix: {sys.executable} -m pip install -e .", file=sys.stderr)
    raise SystemExit(1)
print(f"  OK — {len(REQUIRED)} runtime imports resolve under {sys.executable}")
PREFLIGHT

# 2. PyInstaller sidecar
echo "--- [2/7] Building sidecar: ${SIDECAR_NAME}.spec ---"
if [ "$TARGET_ARCH" = "x86_64" ]; then
    arch -x86_64 "${X86_VENV}/bin/pyinstaller" "${SIDECAR_NAME}.spec"
else
    pyinstaller "${SIDECAR_NAME}.spec"
fi
echo "  Built: dist/${SIDECAR_NAME}/ ($(du -sh "dist/${SIDECAR_NAME}" | cut -f1))"

# 3. Stage into Tauri tree
echo "--- [3/7] Staging sidecar into src-tauri/ ---"
mkdir -p src-tauri/binaries
cp "dist/${SIDECAR_NAME}/${SIDECAR_NAME}${EXE_EXT}" "$BINARY_DEST"
cp -R "dist/${SIDECAR_NAME}/_internal" "$INTERNAL_DEST"
echo "  Binary:    $BINARY_DEST ($(du -sh "$BINARY_DEST" | cut -f1))"
echo "  _internal: $INTERNAL_DEST ($(du -sh "$INTERNAL_DEST" | cut -f1))"

# 3a. Licence texts of everything just bundled (D-737). Run by the interpreter
#     that ran PyInstaller, because that is whose packages are inside. Fails the
#     build if a component has no licence text.
if [ "$TARGET_ARCH" = "x86_64" ]; then
    arch -x86_64 "${X86_VENV}/bin/python" scripts/collect_licenses.py \
        --bundle "dist/${SIDECAR_NAME}" --target x86_64-apple-darwin \
        --out "$INTERNAL_DEST/THIRD_PARTY_LICENSES.txt"
else
    "$(head -1 "$(command -v pyinstaller)" | sed 's|^#!||')" scripts/collect_licenses.py \
        --bundle "dist/${SIDECAR_NAME}" --target aarch64-apple-darwin \
        --out "$INTERNAL_DEST/THIRD_PARTY_LICENSES.txt"
fi

# 3b. Deep-sign Mach-O binaries in _internal/ with Developer ID (CI only).
#
# Why here: PyInstaller ad-hoc-signs .so/.dylib files; Apple's notarytool
# rejects them because they lack a Developer ID signature and secure timestamp.
# We must sign before `npm run tauri build` (step 5) bundles them into the .app.
#
# Why Mach-O check: _internal/ contains exec-flagged non-binaries (Python source,
# data files). Filtering by file extension (.so/.dylib) or permissions (-perm -u+x)
# would miss or misidentify files. `file` output is authoritative.
#
# Error handling: a while-read loop lets us abort on the exact failing file.
# xargs would swallow per-file exit codes.
#
# Python.framework: it is a bundle, not a flat dylib. Signing the inner binary
# directly breaks the framework's CodeResources seal. The flat sweep excludes
# everything under Python.framework/ via -prune; the framework is then signed
# as a unit in a dedicated block below.
#
# Signing order: flat .so/.dylib first, Python.framework as bundle second,
# sidecar main binary third. Step 8 re-signs Python.framework inside the
# finished .app and signs the outer .app bundle with Developer ID.
echo "--- [3b/7] Deep-sign Mach-O binaries in _internal/ ---"
if [ -n "${APPLE_SIGNING_IDENTITY:-}" ]; then
    _sign_count=0
    _first_signed=""
    while IFS= read -r -d '' _f; do
        if file "$_f" | grep -q "Mach-O"; then
            if ! codesign --force --sign "$APPLE_SIGNING_IDENTITY" \
                    --timestamp --options runtime "$_f"; then
                echo "ERROR: codesign failed for: $_f" >&2
                exit 1
            fi
            _sign_count=$(( _sign_count + 1 ))
            [ -z "$_first_signed" ] && _first_signed="$_f"
        fi
    done < <(find "$INTERNAL_DEST" \
        -path "*/Python.framework/*" -prune \
        -o -type f -print0)

    # Spot-check: verify the first signed flat binary to catch cert/keychain issues early.
    if [ -n "$_first_signed" ]; then
        echo "  Verifying: $_first_signed"
        if ! codesign --verify --strict "$_first_signed"; then
            echo "ERROR: codesign --verify failed for: $_first_signed" >&2
            exit 1
        fi
        echo "  OK"
    fi

    # Sign Python.framework as a bundle (not by pointing at the inner binary).
    # Signing the versioned binary directly would break the CodeResources seal.
    if [ -d "$INTERNAL_DEST/Python.framework" ]; then
        if ! codesign --force --sign "$APPLE_SIGNING_IDENTITY" \
                --timestamp --options runtime \
                "$INTERNAL_DEST/Python.framework"; then
            echo "ERROR: codesign failed for Python.framework" >&2
            exit 1
        fi
        if ! codesign --verify --strict "$INTERNAL_DEST/Python.framework"; then
            echo "ERROR: codesign --verify failed for Python.framework" >&2
            exit 1
        fi
        echo "  Python.framework: signed and verified"
    fi

    # Sign the sidecar main binary.
    if ! codesign --force --sign "$APPLE_SIGNING_IDENTITY" \
            --timestamp --options runtime "$BINARY_DEST"; then
        echo "ERROR: codesign failed for sidecar binary: $BINARY_DEST" >&2
        exit 1
    fi

    echo "  Signed: ${_sign_count} Mach-O file(s) in _internal/ + Python.framework + sidecar binary"
else
    echo "  (skipped — APPLE_SIGNING_IDENTITY not set)"
fi

# 4. Patch tauri.conf.json (Python preserves JSON structure; not sed)
echo "--- [4/7] Patching src-tauri/tauri.conf.json ---"
python3 - <<'PYEOF'
import json
from pathlib import Path

p = Path("src-tauri/tauri.conf.json")
conf = json.loads(p.read_text())
conf["bundle"]["externalBin"] = ["binaries/libyx-sidecar"]
conf["bundle"]["resources"]   = {"_internal/": "_internal/"}
conf["bundle"]["targets"]     = ["app"]   # skip Tauri's DMG — step 8 builds a signed+notarized one
p.write_text(json.dumps(conf, indent=2) + "\n")
print("  externalBin + resources + targets=[app] injected")
PYEOF

# 5. Tauri build
# --no-sign: prevents tauri-cli from signing or notarizing the .app.
# tauri-cli/src/interface/rust.rs reads APPLE_SIGNING_IDENTITY from env and
# injects it into MacOsSettings regardless of tauri.conf.json — so the env var
# alone would trigger Tauri signing if --no-sign is absent. Step 8 handles the
# full signing + notarization chain with our own codesign/notarytool calls.
echo "--- [5/7] npm run tauri build ---"
if [ -n "$TAURI_TARGET_FLAG" ]; then
    # x86_64: pass target flag — word-splits intentionally into two args.
    # shellcheck disable=SC2086
    npm run tauri build -- --no-sign $TAURI_TARGET_FLAG
else
    # arm64 (default).
    npm run tauri build -- --no-sign
fi

# 6. Restore tauri.conf.json (trap covers error path; explicit here for success path)
echo "--- [6/7] Restoring src-tauri/tauri.conf.json ---"
git checkout -- src-tauri/tauri.conf.json

# Determine bundle output directory — differs by target arch.
#   arm64 (default): target/release/bundle/macos/   (Tauri default, no --target flag)
#   x86_64:          target/x86_64-apple-darwin/release/bundle/macos/
if [ "$TARGET_ARCH" = "x86_64" ]; then
    _BUNDLE_DIR="src-tauri/target/x86_64-apple-darwin/release/bundle/macos"
else
    _BUNDLE_DIR="src-tauri/target/release/bundle/macos"
fi
APP_PATH="$(ls -dt "${_BUNDLE_DIR}"/*.app 2>/dev/null | head -1 || true)"

# DMG output paths — filenames must match what release.yml's "Sign DMG" step expects.
if [ "$TARGET_ARCH" = "x86_64" ]; then
    _DMG_DIR="src-tauri/target/x86_64-apple-darwin/release/bundle/dmg"
    _DMG_NAME="Libyx_${_VERSION}_x64.dmg"
else
    _DMG_DIR="src-tauri/target/release/bundle/dmg"
    _DMG_NAME="Libyx_${_VERSION}_aarch64.dmg"
fi
_DMG_PATH="${_DMG_DIR}/${_DMG_NAME}"

# 7. Post-bundle symlink (Frameworks → Resources/_internal)
# macOS-only: PyInstaller's onedir layout needs a Frameworks → Resources/_internal
# symlink inside the .app bundle so the Python bootloader resolves its own
# directory correctly. On Windows PyInstaller's bootloader points PYTHONHOME
# directly at _internal/, so no symlink is needed.
echo "--- [7/7] Post-bundle symlink ---"
if [ "$(uname -s)" = "Darwin" ]; then
    if [ "$TARGET_ARCH" = "x86_64" ]; then
        # Pass APP_PATH explicitly — symlink_internal.sh defaults to
        # target/release/bundle/macos/*.app which is the arm64 path.
        bash src-tauri/scripts/symlink_internal.sh "$APP_PATH"
    else
        # arm64 (default): identical to pre-Intel-support invocation.
        bash src-tauri/scripts/symlink_internal.sh
    fi
else
    echo "  (skipped — symlink layout is macOS-only)"
fi

# 8. Codesign, notarize, and create DMG
#
# CI (APPLE_SIGNING_IDENTITY set):
#   Full chain — re-sign Python.framework + outer .app, notarize .app,
#   staple .app, create DMG, sign DMG, notarize DMG, staple DMG.
#   Tauri signing suppressed via --no-sign (step 5). Without it, tauri-cli
#   reads APPLE_SIGNING_IDENTITY from env (rust.rs) and triggers signing+
#   notarization before our step 8 chain can run.
#
# Local dev build (APPLE_SIGNING_IDENTITY unset):
#   Use "Libyx Dev Codesign" local cert or fall back to ad-hoc. No DMG created.
# Submit an artifact to Apple's notary service, robustly. The naive
# `notarytool submit ... > json 2>&1` trips `set -e` on any non-zero exit
# (auth error, network blip, notary-service hiccup) BEFORE the result is printed,
# which swallows the cause and makes CI failures undiagnosable. This wrapper:
#   - runs submit under `set +e` so the result JSON is ALWAYS printed,
#   - retries transient failures (submit rc!=0, or a non-terminal status) up to
#     3× with backoff — most notary failures are transient,
#   - fails fast with the issue log on a true Invalid/Rejected (bad bundle).
# Returns 0 only on "Accepted". Args: <artifact> <result_json> <label>
# Staple a notarized artifact, retrying transient network failures.
# The ticket was already Accepted; stapling only downloads it from Apple's
# CloudKit endpoint, and on GitHub's macos-15 runners that request dropped
# ("The network connection was lost", stapler error 68) on two runs in a row
# of the 0.4.6 x64 job — once on the .app, once on the DMG. A retry after a
# pause costs nothing; a failed job costs a 30-minute rebuild.
# Args: <artifact> <label>
_staple() {
    local artifact="$1" label="$2" attempt
    for attempt in 1 2 3 4 5; do
        if xcrun stapler staple "$artifact"; then
            return 0
        fi
        echo "  stapler failed ($label), attempt ${attempt}/5 — retrying in $((attempt * 15))s" >&2
        sleep $((attempt * 15))
    done
    echo "ERROR: could not staple $label after 5 attempts" >&2
    return 1
}

_notarize() {
    local artifact="$1" result_json="$2" label="$3"
    local attempt status rc id
    for attempt in 1 2 3; do
        echo "  notarytool submit ($label), attempt ${attempt}/3..."
        set +e
        xcrun notarytool submit "$artifact" \
            --apple-id "$APPLE_ID" \
            --password "$APPLE_PASSWORD" \
            --team-id "$APPLE_TEAM_ID" \
            --wait \
            --output-format json \
            > "$result_json" 2>&1
        rc=$?
        set -e
        echo "  notarytool result ($label):"
        cat "$result_json" || true
        status=$(python3 - "$result_json" <<'PYEOF'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("status", "UNKNOWN"))
except Exception:
    print("PARSE_ERROR")
PYEOF
)
        if [ "$status" = "Accepted" ]; then
            echo "  $label notarization: Accepted"
            return 0
        fi
        # Invalid/Rejected = the bundle itself was refused; retrying won't help.
        if [ "$status" = "Invalid" ] || [ "$status" = "Rejected" ]; then
            echo "ERROR: $label notarization rejected — status: $status" >&2
            id=$(python3 - "$result_json" <<'PYEOF'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("id", ""))
except Exception:
    print("")
PYEOF
)
            if [ -n "$id" ]; then
                echo "  Fetching notarytool issue log for $id:"
                xcrun notarytool log "$id" \
                    --apple-id "$APPLE_ID" --password "$APPLE_PASSWORD" \
                    --team-id "$APPLE_TEAM_ID" 2>&1 || true
            fi
            return 1
        fi
        # Transient: submit failed (rc!=0) or a non-terminal/unknown status.
        echo "  $label notarization not accepted (rc=$rc, status=$status)" >&2
        if [ "$attempt" -lt 3 ]; then echo "  retrying in 30s..."; sleep 30; fi
    done
    echo "ERROR: $label notarization failed after 3 attempts" >&2
    return 1
}

echo "--- [8/8] Codesign, notarize, and create DMG ---"
if [ -n "${APPLE_SIGNING_IDENTITY:-}" ]; then
    if [ -z "$APP_PATH" ]; then
        echo "ERROR: no .app found in ${_BUNDLE_DIR} — build may have failed" >&2
        exit 1
    fi

    # ---- 8a. Re-sign Python.framework inside the finished .app ---------------
    # Tauri copied _internal/ (with our step-3b signatures) into
    # .app/Contents/Resources/. Re-signing here ensures the Developer ID chain
    # is intact inside the .app before the outer bundle sealing pass.
    echo "  [8a] Re-signing Python.framework inside .app..."
    _FW_INSIDE="$APP_PATH/Contents/Resources/_internal/Python.framework"
    if [ -d "$_FW_INSIDE" ]; then
        # 8a.0: Reconstruct Python.framework symlinks stripped by Tauri's bundler.
        #
        # Tauri drops directory symlinks (Versions/Current →, Resources →) and
        # resolves file symlinks to regular file copies. Without Versions/Current,
        # codesign cannot locate Info.plist and falls back to Identifier=Python
        # (wrong — must be org.python.python per Info.plist CFBundleIdentifier).
        # Python.framework/Python at the root ends up as a stale regular-file copy
        # of a pre-signing binary (32 B smaller than Versions/3.12/Python). If left
        # as a regular file, codesign uses it as the framework's main binary instead
        # of the canonical Versions/3.12/Python, producing a wrong identifier and
        # a broken CodeResources seal. Replace it with the correct symlink so
        # codesign follows the canonical framework layout via Versions/Current.
        echo "  [8a.0] Reconstructing Python.framework symlinks..."
        ln -sfn "3.12"                        "$_FW_INSIDE/Versions/Current"
        rm -f                                 "$_FW_INSIDE/Resources"
        ln -sfn "Versions/Current/Resources"  "$_FW_INSIDE/Resources"
        rm -f                                 "$_FW_INSIDE/Python"
        ln -sfn "Versions/Current/Python"     "$_FW_INSIDE/Python"
        codesign --force --sign "$APPLE_SIGNING_IDENTITY" \
            --timestamp --options runtime \
            "$_FW_INSIDE"
        codesign --verify --strict "$_FW_INSIDE" || {
            echo "ERROR: codesign --verify failed for Python.framework inside .app" >&2; exit 1
        }
        echo "  OK: Python.framework"
    else
        echo "  WARNING: Python.framework not found at: $_FW_INSIDE"
    fi

    # ---- 8a.5. Re-sign _internal/Python as a flat binary ---------------------
    # Tauri resolved the _internal/Python symlink (→ Python.framework/Versions/
    # 3.12/Python) to a regular file copy. That copy carries a bundle-style
    # signature (Sealed Resources v2) inherited from the bundle-signed
    # Versions/3.12/Python. Apple notarization rejects a bundle-style signature
    # on a flat Mach-O binary that is not inside a framework bundle. Re-sign as
    # flat with --identifier so notarization accepts it.
    # Runtime safety: dlopen() loads the binary by content; re-signing only
    # rewrites the __LINKEDIT signature section, code and data are unchanged.
    echo "  [8a.5] Re-signing _internal/Python as flat binary..."
    _INNER_PY="$APP_PATH/Contents/Resources/_internal/Python"
    if [ -f "$_INNER_PY" ] && [ ! -L "$_INNER_PY" ]; then
        codesign --force --sign "$APPLE_SIGNING_IDENTITY" \
            --timestamp --options runtime \
            --identifier "org.python.python" \
            "$_INNER_PY"
        codesign --verify --strict "$_INNER_PY" || {
            echo "ERROR: codesign --verify failed for _internal/Python" >&2; exit 1
        }
        echo "  OK: _internal/Python"
    elif [ -L "$_INNER_PY" ]; then
        echo "  NOTE: _internal/Python is a symlink — no flat re-signing needed"
    else
        echo "  WARNING: _internal/Python not found at: $_INNER_PY"
    fi

    # ---- 8b. Re-sign outer .app (no --deep — nested bundle sigs preserved) ---
    # Entitlements enable JIT + unsigned memory for the PyInstaller sidecar.
    echo "  [8b] Re-signing outer .app (no --deep)..."
    codesign --force \
        --sign "$APPLE_SIGNING_IDENTITY" \
        --timestamp \
        --options runtime \
        --entitlements "src-tauri/entitlements.plist" \
        "$APP_PATH"
    codesign --verify --strict "$APP_PATH" || {
        echo "ERROR: codesign --verify failed for .app" >&2; exit 1
    }
    echo "  OK: outer .app"

    # ---- 8c. Notarize .app ---------------------------------------------------
    echo "  [8c] Notarizing .app (zip submit --wait)..."
    _APP_ZIP="/tmp/libyx_app_notary.zip"
    rm -f "$_APP_ZIP"
    ditto -c -k --keepParent "$APP_PATH" "$_APP_ZIP"
    _notarize "$_APP_ZIP" "/tmp/notary_app_result.json" ".app" || exit 1

    # ---- 8d. Staple .app -----------------------------------------------------
    echo "  [8d] Stapling .app..."
    _staple "$APP_PATH" ".app" || exit 1
    echo "  OK: .app stapled"

    # ---- 8d.5. Create .app.tar.gz for the Tauri auto-updater -----------------
    # The updater downloads this (not the DMG). Built from the stapled .app so
    # the embedded notarization ticket is preserved inside the archive.
    echo "  [8d.5] Creating .app.tar.gz for updater..."
    _APP_BASENAME="$(basename "$APP_PATH")"
    _APP_PARENT="$(dirname "$APP_PATH")"
    if [ "$TARGET_ARCH" = "x86_64" ]; then
        _TARBALL_NAME="Libyx_${_VERSION}_x64.app.tar.gz"
    else
        _TARBALL_NAME="Libyx_${_VERSION}_aarch64.app.tar.gz"
    fi
    _TARBALL_PATH="${_APP_PARENT}/${_TARBALL_NAME}"
    tar -czf "$_TARBALL_PATH" -C "$_APP_PARENT" "$_APP_BASENAME"
    echo "  Updater tarball: $_TARBALL_PATH ($(du -sh "$_TARBALL_PATH" | cut -f1))"

    # ---- 8e. Create DMG from stapled .app (staging dir + /Applications link) -
    echo "  [8e] Creating DMG..."
    _DMG_STAGING="$(mktemp -d)"
    cp -R "$APP_PATH" "$_DMG_STAGING/"
    ln -s /Applications "$_DMG_STAGING/Applications"
    mkdir -p "$_DMG_DIR"
    # hdiutil can intermittently fail with "Resource busy" on CI runners.
    # Retry up to 3 times with a short sleep between attempts.
    for _attempt in 1 2 3; do
        if hdiutil create \
            -volname "Libyx" \
            -srcfolder "$_DMG_STAGING" \
            -ov \
            -format UDBZ \
            "$_DMG_PATH"; then
            break
        fi
        if [[ $_attempt -eq 3 ]]; then
            echo "ERROR: hdiutil create failed after 3 attempts" >&2
            rm -rf "$_DMG_STAGING"
            exit 1
        fi
        echo "  hdiutil attempt $_attempt failed — retrying in 15s..."
        sleep 15
    done
    rm -rf "$_DMG_STAGING"
    echo "  DMG: $_DMG_PATH ($(du -sh "$_DMG_PATH" | cut -f1))"

    # ---- 8f. Codesign DMG ----------------------------------------------------
    echo "  [8f] Signing DMG..."
    codesign --force \
        --sign "$APPLE_SIGNING_IDENTITY" \
        --timestamp \
        "$_DMG_PATH"
    codesign --verify --strict "$_DMG_PATH" || {
        echo "ERROR: codesign --verify failed for DMG" >&2; exit 1
    }
    echo "  OK: DMG"

    # ---- 8g. Notarize DMG ----------------------------------------------------
    echo "  [8g] Notarizing DMG (--wait)..."
    _notarize "$_DMG_PATH" "/tmp/notary_dmg_result.json" "DMG" || exit 1

    # ---- 8h. Staple DMG ------------------------------------------------------
    echo "  [8h] Stapling DMG..."
    _staple "$_DMG_PATH" "DMG" || exit 1
    echo "  OK: DMG stapled"

    # ---- Gatekeeper verification (permanent safety check) -------------------
    # Runs after stapling; catches signing/notarization regressions in CI.
    spctl -a -t install "$APP_PATH" || {
        echo "ERROR: Gatekeeper rejected .app — check signing/notarization" >&2; exit 1
    }
    spctl -a -t open --context context:primary-signature "$_DMG_PATH" || {
        echo "ERROR: Gatekeeper rejected DMG — check signing/notarization" >&2; exit 1
    }

else
    # Local dev build: no Developer ID cert available.
    # Using the SHA1 hash avoids "ambiguous" errors when the keychain
    # contains a stale/invalid duplicate with the same common name.
    SIGN_NAME="Libyx Dev Codesign"
    SIGN_IDENTITY=$(security find-identity -v -p codesigning \
        | grep "\"${SIGN_NAME}\"" | head -1 | awk '{print $2}' || true)
    if [ -z "$SIGN_IDENTITY" ]; then
        echo "  NOTE: '$SIGN_NAME' not found — falling back to ad-hoc (-)"
        echo "  To fix persistent Keychain prompts: create the cert in Keychain Access"
        echo "  (Certificate Assistant → Create a Certificate → Code Signing)."
        SIGN_IDENTITY="-"
    fi
    echo "  Identity: $SIGN_IDENTITY"
    if [ -n "$APP_PATH" ]; then
        codesign --force --deep --sign "$SIGN_IDENTITY" "$APP_PATH"
        echo ""
        echo "  Verify (outer):"
        codesign --verify --strict --verbose=2 "$APP_PATH" 2>&1 | sed 's/^/    /' || true
        echo ""
        echo "  Verify (recursive --deep):"
        # --deep traverses into Frameworks/ (our _internal symlink) where PyInstaller's
        # Python libs may be unsigned; verification is informational only → || true.
        codesign --verify --deep --strict --verbose=2 "$APP_PATH" 2>&1 | sed 's/^/    /' || true
    else
        echo "  WARNING: no .app found — skipping codesign"
    fi
fi

echo ""
echo "=== Build complete ==="
if [ -n "$APP_PATH" ]; then
    echo "  App:  $APP_PATH ($(du -sh "$APP_PATH" | cut -f1))"
fi
if [ -n "${APPLE_SIGNING_IDENTITY:-}" ] && [ -f "${_DMG_PATH:-}" ]; then
    echo "  DMG:     $_DMG_PATH ($(du -sh "$_DMG_PATH" | cut -f1))"
    echo "  Updater: $_TARBALL_PATH ($(du -sh "$_TARBALL_PATH" | cut -f1))"
fi
