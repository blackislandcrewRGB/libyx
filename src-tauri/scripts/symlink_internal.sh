#!/usr/bin/env bash
# Post-bundle hook: create symlink so PyInstaller's onedir layout works
# inside a Tauri .app bundle.
#
# Tauri's externalBin copies the sidecar binary to Contents/MacOS/<name>.
# Tauri's bundle.resources copies _internal/ to
# Contents/Resources/_internal/ (empirically — not _resources/_internal/
# as some Tauri docs suggest; verified Tauri 2.11.1 macOS).
# PyInstaller's bootloader, when launched from .app/Contents/MacOS/,
# switches to bundle-mode and sets PYTHONHOME = Contents/Frameworks/.
# Symlinking Frameworks → Resources/_internal bridges the two.
#
# Run AFTER `npm run tauri build` (Tauri 2 has no postBundleCommand
# hook in tauri.conf.json — manual two-step is the spike approach).
#
# Usage: bash src-tauri/scripts/symlink_internal.sh [APP_PATH]
# Defaults to scanning src-tauri/target/release/bundle/macos/*.app.

set -euo pipefail

APP_PATH="${1:-}"
if [ -z "$APP_PATH" ]; then
  APP_PATH=$(ls -dt src-tauri/target/release/bundle/macos/*.app 2>/dev/null | head -1 || true)
fi

if [ -z "$APP_PATH" ] || [ ! -d "$APP_PATH" ]; then
  echo "error: no .app bundle found. Run 'npm run tauri build' first." >&2
  exit 1
fi

RESOURCES_INTERNAL="$APP_PATH/Contents/Resources/_internal"
if [ ! -d "$RESOURCES_INTERNAL" ]; then
  echo "error: $RESOURCES_INTERNAL missing — bundle.resources didn't copy _internal/." >&2
  exit 1
fi

FRAMEWORKS="$APP_PATH/Contents/Frameworks"
rm -rf "$FRAMEWORKS"
ln -sf "Resources/_internal" "$FRAMEWORKS"
echo "symlinked: $FRAMEWORKS -> Resources/_internal"
ls -la "$FRAMEWORKS" && echo "  contents:" && ls "$FRAMEWORKS/" | head -8 || true
# Note: '|| true' suppresses the SIGPIPE that 'ls' receives when 'head -8'
# closes the pipe after 8 lines. With set -o pipefail, that SIGPIPE (exit 141)
# would otherwise kill the script. The listing is informational only.
