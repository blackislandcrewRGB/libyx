#!/usr/bin/env bash
# gen_update_manifest.sh — generates latest.json for the Tauri auto-updater.
#
# Usage:
#   bash scripts/gen_update_manifest.sh [version] [release-notes]
#
# Requirements:
#   - .env must exist in the repo root with TAURI_SIGNING_PRIVATE_KEY set,
#     OR the variable must already be exported in the shell.
#   - Built artifacts must exist (run build_app.sh first for each arch).
#   - For Windows signature: run scripts/sign_windows_artifact.ps1 on the PC
#     and paste the output into the "windows-x86_64" signature field manually.
#
# Output: latest.json in the repo root. Upload to:
#   https://libyx.app/updates/latest.json
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# ── Load .env if present ──────────────────────────────────────────────────
if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# ── Check signing key ─────────────────────────────────────────────────────
if [[ -z "${TAURI_SIGNING_PRIVATE_KEY:-}" ]]; then
  echo "ERROR: TAURI_SIGNING_PRIVATE_KEY is not set."
  echo "  Set it in .env or export it before running this script."
  exit 1
fi

# ── Version ───────────────────────────────────────────────────────────────
VERSION="${1:-$(grep '"version"' src-tauri/tauri.conf.json | head -1 | sed 's/.*"version": "\(.*\)".*/\1/')}"
NOTES="${2:-Release $VERSION}"
PUB_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BASE_URL="https://downloads.libyx.app"

echo "Generating update manifest for version: $VERSION"

# ── Artifact paths ────────────────────────────────────────────────────────
# Updater artifacts: .app.tar.gz (not the DMG — the updater can't decompress DMGs).
# arm64: native build lands under target/release/bundle/macos/
ARM64_TARBALL="src-tauri/target/release/bundle/macos/Libyx_${VERSION}_aarch64.app.tar.gz"
# x86_64: cross-build always uses the full triple path
X64_TARBALL="src-tauri/target/x86_64-apple-darwin/release/bundle/macos/Libyx_${VERSION}_x64.app.tar.gz"

# ── Sign function ─────────────────────────────────────────────────────────
sign_artifact() {
  local file="$1"
  if [[ ! -f "$file" ]]; then
    echo "MISSING" # caller will warn
    return
  fi
  # tauri signer sign writes a <file>.sig alongside the artifact; read that.
  TAURI_SIGNING_PRIVATE_KEY="$TAURI_SIGNING_PRIVATE_KEY" \
  TAURI_SIGNING_PRIVATE_KEY_PASSWORD="${TAURI_SIGNING_PRIVATE_KEY_PASSWORD:-}" \
  npx tauri signer sign "$file" >/dev/null 2>&1
  cat "${file}.sig"
}

# ── Sign macOS updater tarballs ───────────────────────────────────────────
echo "Signing arm64 updater tarball…"
ARM64_SIG=$(sign_artifact "$ARM64_TARBALL")
[[ "$ARM64_SIG" == "MISSING" ]] && echo "  WARNING: $ARM64_TARBALL not found — run build_app.sh first"

echo "Signing x86_64 updater tarball…"
X64_SIG=$(sign_artifact "$X64_TARBALL")
[[ "$X64_SIG" == "MISSING" ]] && echo "  WARNING: $X64_TARBALL not found — run build_app.sh --target x86_64 first"

echo "  Note: Windows signature must be generated on the Windows build machine."
echo "  Run: scripts/sign_windows_artifact.ps1 Libyx_${VERSION}_x64-setup.exe"
echo "  Then paste the output into the 'windows-x86_64' signature field in latest.json."

# ── Write manifest ────────────────────────────────────────────────────────
cat > latest.json << EOF
{
  "version": "$VERSION",
  "notes": "$NOTES",
  "pub_date": "$PUB_DATE",
  "platforms": {
    "darwin-aarch64": {
      "signature": "$ARM64_SIG",
      "url": "$BASE_URL/Libyx_${VERSION}_aarch64.app.tar.gz"
    },
    "darwin-x86_64": {
      "signature": "$X64_SIG",
      "url": "$BASE_URL/Libyx_${VERSION}_x64.app.tar.gz"
    },
    "windows-x86_64": {
      "signature": "REPLACE_WITH_WINDOWS_SIGNATURE",
      "url": "$BASE_URL/Libyx_${VERSION}_x64-setup.exe"
    }
  }
}
EOF

echo ""
echo "Generated latest.json"
echo ""
echo "Next steps:"
echo "  1. Fill in the windows-x86_64 signature (see note above)."
echo "  2. Upload .app.tar.gz files + DMGs + EXE to: $BASE_URL/"
echo "  3. Upload latest.json to: https://libyx.app/updates/latest.json"
echo "  4. Verify: curl https://libyx.app/updates/latest.json | python3 -m json.tool"
