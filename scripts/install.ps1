# Kvark Cocoon (Apache-2.0) — Windows PowerShell Installer
# Requires an NVIDIA GPU driver.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/install.ps1
#   $env:COCOON_RELEASE_URL="https://.../cocoon-serve-windows-x86_64.exe"; .\scripts\install.ps1

$ErrorActionPreference = "Stop"

$InstallDir = if ($env:COCOON_INSTALL_DIR) { $env:COCOON_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "KvarkCocoon\bin" }
$TargetBin = Join-Path $InstallDir "cocoon-serve.exe"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Write-Host "==> Kvark Cocoon Installer (Windows $env:PROCESSOR_ARCHITECTURE)"

if ($env:COCOON_RELEASE_URL) {
    Write-Host "==> Downloading release binary from: $env:COCOON_RELEASE_URL"
    $TmpBin = Join-Path $env:TEMP ("cocoon-serve-" + [guid]::NewGuid().ToString("N") + ".exe")
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $env:COCOON_RELEASE_URL -OutFile $TmpBin
        if ($env:COCOON_RELEASE_SHA256) {
            $ActualSha = (Get-FileHash -Algorithm SHA256 -Path $TmpBin).Hash.ToLowerInvariant()
            if ($ActualSha -ne $env:COCOON_RELEASE_SHA256.ToLowerInvariant()) {
                throw "SHA-256 mismatch! expected=$($env:COCOON_RELEASE_SHA256) actual=$ActualSha"
            }
            Write-Host "==> SHA-256 verified: $ActualSha"
        }
        Move-Item -Force -Path $TmpBin -Destination $TargetBin
    } finally {
        if (Test-Path $TmpBin) { Remove-Item -Force $TmpBin -ErrorAction SilentlyContinue }
    }
} else {
    $RepoRoot = Split-Path -Parent $PSScriptRoot
    if (-not (Test-Path (Join-Path $RepoRoot "Cargo.toml"))) {
        throw "Run from a cloned repository or set `$env:COCOON_RELEASE_URL."
    }
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Rust toolchain (cargo) not found. Install from https://rustup.rs or set `$env:COCOON_RELEASE_URL."
    }
    Write-Host "==> Building Kvark Cocoon (Apache-2.0) from $RepoRoot ..."
    Push-Location $RepoRoot
    try {
        & cargo build --release -p cocoon-serve
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
    Copy-Item -Force -Path (Join-Path $RepoRoot "target\release\cocoon-serve.exe") -Destination $TargetBin
}

$SizeMb = [math]::Round((Get-Item $TargetBin).Length / 1MB, 2)
Write-Host "==> Installed: $TargetBin ($SizeMb MiB)"
if ($env:PATH -notlike "*$InstallDir*") {
    Write-Host "NOTE: Add to your User PATH:"
    Write-Host "  [Environment]::SetEnvironmentVariable('Path', `$env:Path + ';$InstallDir', 'User')"
}
Write-Host ""
Write-Host "==> Running hardware readiness check (cocoon-serve doctor)..."
& $TargetBin doctor
