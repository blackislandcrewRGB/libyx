# sign_windows_artifact.ps1 — signs a Windows build artifact for the Tauri updater.
#
# Usage (on the Windows build machine):
#   .\scripts\sign_windows_artifact.ps1 Libyx_0.2.0_x64-setup.exe
#
# Prerequisites:
#   - TAURI_SIGNING_PRIVATE_KEY must be set in the environment, or .env must exist.
#   - npm + @tauri-apps/cli must be installed (npm install in the repo root).
#
# Output: prints the base64 Ed25519 signature to stdout.
# Copy that value into the "windows-x86_64" -> "signature" field in latest.json.

param(
    [Parameter(Mandatory=$true)]
    [string]$Artifact
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

# Load .env if present
$EnvFile = Join-Path $RepoRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
            $name  = $Matches[1].Trim()
            $value = $Matches[2].Trim()
            [System.Environment]::SetEnvironmentVariable($name, $value, "Process")
        }
    }
}

if (-not $env:TAURI_SIGNING_PRIVATE_KEY) {
    Write-Error "TAURI_SIGNING_PRIVATE_KEY is not set. Add it to .env or export it."
    exit 1
}

if (-not (Test-Path $Artifact)) {
    Write-Error "Artifact not found: $Artifact"
    exit 1
}

Write-Host "Signing $Artifact ..."
$sig = npm exec -- tauri signer sign $Artifact 2>$null
Write-Host ""
Write-Host "Signature:"
Write-Host $sig
Write-Host ""
Write-Host "Paste the line above into latest.json under platforms.windows-x86_64.signature"
