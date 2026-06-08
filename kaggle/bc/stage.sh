#!/usr/bin/env bash
# Stage the minimal BC training code into kaggle/bc_build/.
#
# This is separate from kaggle/stage.sh and the league runner. The BC kernel
# uses yigitkayali/orbitwars-bc-code plus the uploaded yigitkayali/orbit-wars-bc
# cache dataset.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="$ROOT/kaggle/bc_build"

rm -rf "$BUILD"
mkdir -p "$BUILD"

rsync -a \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='offline/cache/' \
  --exclude='checkpoints/' \
  "$ROOT/rl" "$BUILD/"

cp "$ROOT/kaggle/bc/dataset-metadata.json" "$BUILD/"

echo "staged BC code -> $BUILD ($(du -sh "$BUILD" | cut -f1))"
