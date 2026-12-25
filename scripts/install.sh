#!/usr/bin/env bash
# Kvark Cocoon (Apache-2.0) — Linux Installer
# Requires an NVIDIA GPU driver.
#
# Usage:
#   bash scripts/install.sh
#   COCOON_INSTALL_DIR=$HOME/.local/bin bash scripts/install.sh
#   COCOON_RELEASE_URL=https://.../cocoon-serve-linux-x86_64 \
#     COCOON_RELEASE_SHA256=<hex> bash scripts/install.sh

set -euo pipefail

INSTALL_DIR="${COCOON_INSTALL_DIR:-$HOME/.local/bin}"
BIN_NAME="cocoon-serve"
TARGET_BIN="$INSTALL_DIR/$BIN_NAME"

mkdir -p "$INSTALL_DIR"

echo "==> Kvark Cocoon Installer (Linux $(uname -m))"

if [[ -n "${COCOON_RELEASE_URL:-}" ]]; then
    echo "==> Downloading release binary from: $COCOON_RELEASE_URL"
    TMP_BIN="$(mktemp "${TMPDIR:-/tmp}/cocoon-serve.XXXXXX")"
    trap 'rm -f "$TMP_BIN"' EXIT
    curl -fsSL "$COCOON_RELEASE_URL" -o "$TMP_BIN"
    if [[ -n "${COCOON_RELEASE_SHA256:-}" ]]; then
        ACTUAL_SHA="$(sha256sum "$TMP_BIN" | awk '{print $1}')"
        if [[ "$ACTUAL_SHA" != "$COCOON_RELEASE_SHA256" ]]; then
            echo "ERROR: SHA-256 mismatch! expected=$COCOON_RELEASE_SHA256 actual=$ACTUAL_SHA" >&2
            exit 1
        fi
        echo "==> SHA-256 verified: $ACTUAL_SHA"
    fi
    chmod +x "$TMP_BIN"
    mv "$TMP_BIN" "$TARGET_BIN"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    if [[ ! -f "$REPO_ROOT/Cargo.toml" ]]; then
        echo "ERROR: Run from a cloned repository or set COCOON_RELEASE_URL." >&2
        exit 1
    fi
    if ! command -v cargo >/dev/null 2>&1; then
        echo "ERROR: Rust toolchain (cargo) not found. Install from https://rustup.rs or set COCOON_RELEASE_URL." >&2
        exit 1
    fi
    echo "==> Building Kvark Cocoon (Apache-2.0) from $REPO_ROOT ..."
    (cd "$REPO_ROOT" && cargo build --release -p cocoon-serve)
    cp "$REPO_ROOT/target/release/$BIN_NAME" "$TARGET_BIN"
    chmod +x "$TARGET_BIN"
fi

echo "==> Installed: $TARGET_BIN ($(du -h "$TARGET_BIN" | awk '{print $1}'))"
if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
    echo "NOTE: Add $INSTALL_DIR to your PATH:"
    echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
fi
echo ""
echo "==> Running hardware readiness check (cocoon-serve doctor)..."
"$TARGET_BIN" doctor || true
