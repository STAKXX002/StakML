#!/usr/bin/env bash
set -euo pipefail

# Resolve repo root regardless of caller's working directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$REPO_ROOT/data/tiny_shakespeare"
OUT_FILE="$DATA_DIR/input.txt"
URL="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if [[ -f "$OUT_FILE" ]]; then
    echo "Tiny Shakespeare already present at $OUT_FILE"
    exit 0
fi

mkdir -p "$DATA_DIR"
echo "Downloading Tiny Shakespeare to $OUT_FILE..."
curl -fsSL "$URL" -o "$OUT_FILE.tmp"
mv "$OUT_FILE.tmp" "$OUT_FILE"
echo "Done ($(wc -c < "$OUT_FILE") bytes)."
