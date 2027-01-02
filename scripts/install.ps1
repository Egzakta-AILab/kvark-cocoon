# Kvark Cocoon (Apache-2.0) — 1-Click Windows PowerShell Installer
# Downloads the latest prebuilt GitHub Release archive (.zip) with mandatory
# SHA-256 verification (no Rust toolchain or MSVC required). Pass -FromSource to compile locally.
#
# Usage:
#   # Default 1-click prebuilt binary install (recommended; verifies SHA256SUMS.txt):
#   powershell -ExecutionPolicy Bypass -File scripts/install.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -Version v1.1.0
#
#   # Build from cloned repository (requires cargo + MSVC Build Tools):
#   powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -FromSource

param(
    [switch]$FromSource,
    [string]$Version = "",
    [string]$InstallDir = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$PublicRepo = "Egzakta-AILab/kvark-cocoon"
$ArchivePrefix = "kvark-cocoon"
$BrandTitle = "Kvark Cocoon"
$DefaultSubDir = "KvarkCocoon\bin"
$BinName = "cocoon-serve.exe"
$ShippedBins = @("cocoon-serve.exe", "cocoon-rashomon.exe", "cocoon-verify.exe", "cocoon-horizon-calib.exe")

if (-not $InstallDir) {
    $InstallDir = if ($env:COCOON_INSTALL_DIR) { $env:COCOON_INSTALL_DIR } elseif ($env:COCOON_INSTALL_DIR) { $env:COCOON_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA $DefaultSubDir }
}
if (-not $Version) {
    $Version = if ($env:COCOON_VERSION) { $env:COCOON_VERSION } elseif ($env:COCOON_VERSION) { $env:COCOON_VERSION } else { "latest" }
}
$ReleaseUrl = if ($env:COCOON_RELEASE_URL) { $env:COCOON_RELEASE_URL } else { $env:COCOON_RELEASE_URL }
$ReleaseSha = if ($env:COCOON_RELEASE_SHA256) { $env:COCOON_RELEASE_SHA256 } else { $env:COCOON_RELEASE_SHA256 }
$ReleaseSumsUrl = if ($env:COCOON_RELEASE_SHA256SUMS_URL) { $env:COCOON_RELEASE_SHA256SUMS_URL } else { $env:COCOON_RELEASE_SHA256SUMS_URL }
$AllowUnverified = if ($env:COCOON_ALLOW_UNVERIFIED_DOWNLOAD) { $env:COCOON_ALLOW_UNVERIFIED_DOWNLOAD } else { $env:COCOON_ALLOW_UNVERIFIED_DOWNLOAD }

$TargetBin = Join-Path $InstallDir $BinName

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Write-Host "==> $BrandTitle Installer (Windows $env:PROCESSOR_ARCHITECTURE)"

if ($FromSource) {
    $RepoRoot = Split-Path -Parent $PSScriptRoot
    if (-not (Test-Path (Join-Path $RepoRoot "Cargo.toml"))) {
        throw "-FromSource must be run inside a cloned repository."
    }
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Rust toolchain (cargo) not found. Install from https://rustup.rs or omit -FromSource for prebuilt binaries."
    }
    Write-Host "==> Building $BrandTitle (Apache-2.0) from $RepoRoot ..."
    Push-Location $RepoRoot
    try {
        & cargo build --release --locked -p cocoon-serve -p cocoon-rashomon -p cocoon-verify -p cocoon-horizon-calib
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
    foreach ($bin in $ShippedBins) {
        $Src = Join-Path $RepoRoot ("target\release\" + $bin)
        if (Test-Path $Src) {
            $Dst = Join-Path $InstallDir $bin
            Copy-Item -Force -Path $Src -Destination $Dst
            Write-Host "==> Installed: $Dst"
        }
    }
} else {
    if (-not $ReleaseUrl) {
        if ($Version -eq "latest") {
            $BaseDl = "https://github.com/$PublicRepo/releases/latest/download"
        } else {
            $BaseDl = "https://github.com/$PublicRepo/releases/download/$Version"
        }
        $ReleaseUrl = "$BaseDl/$ArchivePrefix-windows-x86_64.zip"
        if (-not $ReleaseSumsUrl) {
            $ReleaseSumsUrl = "$BaseDl/SHA256SUMS.txt"
        }
    }

    $UrlNoQuery = ($ReleaseUrl -split '\?')[0]
    $AssetName = [System.IO.Path]::GetFileName($UrlNoQuery)
    $TmpDir = Join-Path $env:TEMP ("$ArchivePrefix-install-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
    $DlPath = Join-Path $TmpDir $AssetName

    try {
        Write-Host "==> Downloading prebuilt release archive: $ReleaseUrl"
        Invoke-WebRequest -UseBasicParsing -Uri $ReleaseUrl -OutFile $DlPath

        $ActualSha = (Get-FileHash -Algorithm SHA256 -Path $DlPath).Hash.ToLowerInvariant()
        $ExpectedSha = ""

        if ($ReleaseSha) {
            $ExpectedSha = $ReleaseSha.Trim().ToLowerInvariant()
        } elseif ($AllowUnverified -ne "1") {
            $BaseUrl = $UrlNoQuery.Substring(0, $UrlNoQuery.LastIndexOf('/'))
            $SumsUrl = if ($ReleaseSumsUrl) { $ReleaseSumsUrl } else { "$BaseUrl/SHA256SUMS.txt" }
            $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
            Write-Host "==> Fetching checksum manifest: $SumsUrl"
            try {
                Invoke-WebRequest -UseBasicParsing -Uri $SumsUrl -OutFile $SumsPath
            } catch {
                throw "Failed to fetch SHA256SUMS.txt from $SumsUrl. Refusing unverified download (use -FromSource or set `$env:COCOON_RELEASE_SHA256)."
            }
            foreach ($line in Get-Content -Path $SumsPath) {
                $t = $line.Trim()
                if (-not $t) { continue }
                $parts = $t -split '\s+', 2
                if ($parts.Count -eq 2) {
                    $fname = $parts[1].TrimStart('*')
                    if ($fname -eq $AssetName -or $fname -eq "./$AssetName") {
                        $ExpectedSha = $parts[0].ToLowerInvariant()
                        break
                    }
                }
            }
            if (-not $ExpectedSha) {
                throw "Asset '$AssetName' not found in $SumsUrl. Refusing to install unverified binary."
            }
        }

        if ($ExpectedSha) {
            if ($ExpectedSha -notmatch '^[0-9a-f]{64}$') {
                throw "Invalid expected SHA-256 digest: '$ExpectedSha'"
            }
            if ($ActualSha -ne $ExpectedSha) {
                throw "SHA-256 mismatch for $AssetName! expected=$ExpectedSha actual=$ActualSha"
            }
            Write-Host "==> SHA-256 verified: $ActualSha"
        } else {
            Write-Warning "Installing WITHOUT SHA-256 verification because ALLOW_UNVERIFIED_DOWNLOAD=1 was set."
        }

        if ($AssetName -like "*.zip") {
            $ExtractDir = Join-Path $TmpDir "extracted"
            Expand-Archive -Path $DlPath -DestinationPath $ExtractDir -Force
            $InstalledCount = 0
            foreach ($bin in $ShippedBins) {
                $Found = Get-ChildItem -Path $ExtractDir -Recurse -File -Filter $bin | Select-Object -First 1
                if ($Found) {
                    $Dst = Join-Path $InstallDir $bin
                    Copy-Item -Force -Path $Found.FullName -Destination $Dst
                    Write-Host "==> Installed: $Dst"
                    $InstalledCount++
                }
            }
            if ($InstalledCount -eq 0) {
                throw "No $BrandTitle binaries found inside archive $AssetName."
            }
        } else {
            Copy-Item -Force -Path $DlPath -Destination $TargetBin
            Write-Host "==> Installed: $TargetBin"
        }
    } finally {
        if (Test-Path $TmpDir) { Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue }
    }
}

if (Test-Path $TargetBin) {
    $SizeMb = [math]::Round((Get-Item $TargetBin).Length / 1MB, 2)
    Write-Host "==> Primary binary: $TargetBin ($SizeMb MiB)"
}
if ($env:PATH -notlike "*$InstallDir*") {
    Write-Host "NOTE: Add to your User PATH:"
    Write-Host "  [Environment]::SetEnvironmentVariable('Path', `$env:Path + ';$InstallDir', 'User')"
}
if (Test-Path $TargetBin) {
    Write-Host ""
    Write-Host "==> Running hardware readiness check ($BinName doctor)..."
    & $TargetBin doctor
}
