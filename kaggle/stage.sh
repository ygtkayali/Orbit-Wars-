#!/usr/bin/env bash
# Stage the minimal code + artifacts the league needs into kaggle/build/, mirroring
# the repo layout. "Static League" is copied as space-free `static_league` (the
# runner sets ORBITWARS_STATIC_DIR to match). The 12G offline/cache/bc_train BC
# dataset and the non-essential checkpoints are excluded -> ~2.6MB upload.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/kaggle/build"

rm -rf "$BUILD"
mkdir -p "$BUILD"

# rl/ code + the two needed artifacts (shaped ckpt + pwin model), minus the bloat.
rsync -a \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='offline/cache/bc_train/' \
  --exclude='checkpoints/league*.pt' \
  --exclude='checkpoints/actor_critic.pt' \
  "$ROOT/rl" "$BUILD/"

# sibling packages the league imports + the held-out eval opponent.
rsync -a --exclude='__pycache__/' --exclude='*.pyc' \
  "$ROOT/main_agent" "$BUILD/"
cp "$ROOT/new_agent.py" "$BUILD/"

# Static League -> space-free name.
rsync -a --exclude='__pycache__/' --exclude='*.pyc' \
  "$ROOT/Static League/" "$BUILD/static_league/"

# dataset metadata must sit in the upload root.
cp "$ROOT/kaggle/dataset-metadata.json" "$BUILD/"

echo "staged -> $BUILD ($(du -sh "$BUILD" | cut -f1))"
