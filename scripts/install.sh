#!/usr/bin/env bash
# Kvark Cocoon (Apache-2.0) — 1-Click Linux & macOS Installer
# Downloads the latest prebuilt GitHub Release archive with mandatory SHA-256
# verification (no Rust toolchain required). Pass --from-source to compile locally.
#
# Usage:
#   # Default 1-click prebuilt binary install (recommended; verifies SHA256SUMS.txt):
#   bash scripts/install.sh
#   bash scripts/install.sh --version v1.1.1
#   COCOON_INSTALL_DIR=$HOME/.local/bin bash scripts/install.sh
#
#   # Build from cloned repository (requires cargo / Rust stable):
#   bash scripts/install.sh --from-source
#
#   # Install from an explicit archive URL with mandatory SHA-256 verification:
#   COCOON_RELEASE_URL=https://github.com/Egzakta-AILab/kvark-cocoon/releases/download/v1.1.1/kvark-cocoon-linux-x86_64.tar.gz \
#     bash scripts/install.sh

set -euo pipefail

PUBLIC_REPO="Egzakta-AILab/kvark-cocoon"
ARCHIVE_PREFIX="kvark-cocoon"
BRAND_TITLE="Kvark Cocoon"
BIN_NAME="cocoon-serve"
SHIPPED_BINS=("cocoon-serve" "cocoon-rashomon" "cocoon-verify" "cocoon-horizon-calib")

INSTALL_DIR="${COCOON_INSTALL_DIR:-${COCOON_INSTALL_DIR:-$HOME/.local/bin}}"
RELEASE_URL="${COCOON_RELEASE_URL:-${COCOON_RELEASE_URL:-}}"
RELEASE_SHA256="${COCOON_RELEASE_SHA256:-${COCOON_RELEASE_SHA256:-}}"
RELEASE_SHA256SUMS_URL="${COCOON_RELEASE_SHA256SUMS_URL:-${COCOON_RELEASE_SHA256SUMS_URL:-}}"
ALLOW_UNVERIFIED="${COCOON_ALLOW_UNVERIFIED_DOWNLOAD:-${COCOON_ALLOW_UNVERIFIED_DOWNLOAD:-0}}"
RELEASE_VERSION="${COCOON_VERSION:-${COCOON_VERSION:-latest}}"
FROM_SOURCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-source)
            FROM_SOURCE=1
            shift
            ;;
        --version)
            RELEASE_VERSION="${2:?--version requires a tag such as v1.1.1}"
            shift 2
            ;;
        --install-dir)
            INSTALL_DIR="${2:?--install-dir requires a path}"
            shift 2
            ;;
        -h|--help)
            echo "Usage: bash scripts/install.sh [--version vX.Y.Z] [--install-dir DIR] [--from-source]"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            echo "Usage: bash scripts/install.sh [--version vX.Y.Z] [--install-dir DIR] [--from-source]" >&2
            exit 1
            ;;
    esac
done

TARGET_BIN="$INSTALL_DIR/$BIN_NAME"
mkdir -p "$INSTALL_DIR"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
echo "==> $BRAND_TITLE Installer ($OS_NAME $ARCH_NAME)"

detect_target_label() {
    case "$OS_NAME:$ARCH_NAME" in
        Linux:x86_64|Linux:amd64) echo "linux-x86_64" ;;
        Linux:aarch64|Linux:arm64) echo "linux-aarch64" ;;
        Darwin:arm64|Darwin:aarch64) echo "macos-arm64-clis" ;;
        *)
            echo "ERROR: No prebuilt release archive for $OS_NAME/$ARCH_NAME. Re-run with --from-source." >&2
            exit 1
            ;;
    esac
}

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "ERROR: neither sha256sum nor shasum found; cannot verify SHA-256." >&2
        exit 1
    fi
}

if [[ "$FROM_SOURCE" == "1" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    if [[ ! -f "$REPO_ROOT/Cargo.toml" ]]; then
        echo "ERROR: --from-source must be run inside a cloned repository." >&2
        exit 1
    fi
    if ! command -v cargo >/dev/null 2>&1; then
        echo "ERROR: Rust toolchain (cargo) not found. Install from https://rustup.rs or omit --from-source for prebuilt binaries." >&2
        exit 1
    fi
    echo "==> Building $BRAND_TITLE (Apache-2.0) from $REPO_ROOT ..."
    (cd "$REPO_ROOT" && cargo build --release --locked -p cocoon-serve -p cocoon-rashomon -p cocoon-verify -p cocoon-horizon-calib)
    for bin in "${SHIPPED_BINS[@]}"; do
        if [[ -f "$REPO_ROOT/target/release/$bin" ]]; then
            cp "$REPO_ROOT/target/release/$bin" "$INSTALL_DIR/$bin"
            chmod +x "$INSTALL_DIR/$bin"
            echo "==> Installed: $INSTALL_DIR/$bin"
        fi
    done
else
    if [[ -z "$RELEASE_URL" ]]; then
        TARGET_LABEL="$(detect_target_label)"
        if [[ "$RELEASE_VERSION" == "latest" ]]; then
            BASE_DL="https://github.com/$PUBLIC_REPO/releases/latest/download"
        else
            BASE_DL="https://github.com/$PUBLIC_REPO/releases/download/$RELEASE_VERSION"
        fi
        RELEASE_URL="$BASE_DL/${ARCHIVE_PREFIX}-${TARGET_LABEL}.tar.gz"
        if [[ -z "$RELEASE_SHA256SUMS_URL" ]]; then
            RELEASE_SHA256SUMS_URL="$BASE_DL/SHA256SUMS.txt"
        fi
    fi

    URL_NO_QUERY="${RELEASE_URL%%\?*}"
    ASSET_NAME="$(basename "$URL_NO_QUERY")"
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${ARCHIVE_PREFIX}-install.XXXXXX")"
    trap 'rm -rf "$TMP_DIR"' EXIT
    DL_PATH="$TMP_DIR/$ASSET_NAME"

    echo "==> Downloading prebuilt release archive: $RELEASE_URL"
    curl -fsSL "$RELEASE_URL" -o "$DL_PATH"

    ACTUAL_SHA="$(sha256_file "$DL_PATH" | tr 'A-F' 'a-f')"
    EXPECTED_SHA=""

    if [[ -n "$RELEASE_SHA256" ]]; then
        EXPECTED_SHA="$(printf '%s' "$RELEASE_SHA256" | tr 'A-F' 'a-f' | tr -d '[:space:]')"
    elif [[ "$ALLOW_UNVERIFIED" != "1" ]]; then
        SUMS_URL="${RELEASE_SHA256SUMS_URL:-${URL_NO_QUERY%/*}/SHA256SUMS.txt}"
        SUMS_PATH="$TMP_DIR/SHA256SUMS.txt"
        echo "==> Fetching checksum manifest: $SUMS_URL"
        if ! curl -fsSL "$SUMS_URL" -o "$SUMS_PATH"; then
            echo "ERROR: Failed to fetch SHA256SUMS.txt from $SUMS_URL." >&2
            echo "       Refusing to install unverified binary (use --from-source or set COCOON_RELEASE_SHA256)." >&2
            exit 1
        fi
        EXPECTED_SHA="$(awk -v target="$ASSET_NAME" '{
            f=$2; sub(/^\*/, "", f);
            if (f == target || f == ("./" target)) { print tolower($1); exit }
        }' "$SUMS_PATH")"
        if [[ -z "$EXPECTED_SHA" ]]; then
            echo "ERROR: Asset '$ASSET_NAME' not found in $SUMS_URL. Refusing to install unverified binary." >&2
            exit 1
        fi
    fi

    if [[ -n "$EXPECTED_SHA" ]]; then
        if [[ ! "$EXPECTED_SHA" =~ ^[0-9a-f]{64}$ ]]; then
            echo "ERROR: Invalid expected SHA-256 digest: '$EXPECTED_SHA'" >&2
            exit 1
        fi
        if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
            echo "ERROR: SHA-256 mismatch for $ASSET_NAME!" >&2
            echo "  expected: $EXPECTED_SHA" >&2
            echo "  actual:   $ACTUAL_SHA" >&2
            exit 1
        fi
        echo "==> SHA-256 verified: $ACTUAL_SHA"
    else
        echo "WARNING: Installing WITHOUT SHA-256 verification because ALLOW_UNVERIFIED_DOWNLOAD=1 was set." >&2
    fi

    case "$ASSET_NAME" in
        *.tar.gz|*.tgz)
            EXTRACT_DIR="$TMP_DIR/extracted"
            mkdir -p "$EXTRACT_DIR"
            tar -xzf "$DL_PATH" -C "$EXTRACT_DIR"
            INSTALLED_COUNT=0
            for bin in "${SHIPPED_BINS[@]}"; do
                FOUND_BIN="$(find "$EXTRACT_DIR" -maxdepth 3 -type f -name "$bin" | head -n 1 || true)"
                if [[ -n "$FOUND_BIN" ]]; then
                    chmod +x "$FOUND_BIN"
                    cp "$FOUND_BIN" "$INSTALL_DIR/$bin"
                    echo "==> Installed: $INSTALL_DIR/$bin"
                    INSTALLED_COUNT=$((INSTALLED_COUNT + 1))
                fi
            done
            if [[ "$INSTALLED_COUNT" -eq 0 ]]; then
                echo "ERROR: No $BRAND_TITLE binaries found inside archive $ASSET_NAME." >&2
                exit 1
            fi
            ;;
        *)
            chmod +x "$DL_PATH"
            cp "$DL_PATH" "$TARGET_BIN"
            echo "==> Installed: $TARGET_BIN"
            ;;
    esac
fi

if [[ -f "$TARGET_BIN" ]]; then
    echo "==> Primary binary: $TARGET_BIN ($(du -h "$TARGET_BIN" | awk '{print $1}'))"
fi
if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
    echo "NOTE: Add $INSTALL_DIR to your PATH:"
    echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
fi
if [[ -x "$TARGET_BIN" ]]; then
    echo ""
    echo "==> Running hardware readiness check ($BIN_NAME doctor)..."
    "$TARGET_BIN" doctor || true
fi
