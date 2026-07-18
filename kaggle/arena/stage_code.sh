#!/usr/bin/env bash
# Stage the arena BC code into kaggle/arena/code_build/, mirroring the repo
# layout the kernels expect (prod_bc/ and prod_rl/ as siblings). The strength
# cache is shipped so the featurize kernel never scans replays (no archive/, no
# replay JSONs on Kaggle). Local data/ and checkpoints/ are excluded.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="$ROOT/kaggle/arena/code_build"

rm -rf "$BUILD"
mkdir -p "$BUILD"

# prod_bc/ (the BC pipeline) minus the heavy local data/ + checkpoints/.
rsync -a \
  --exclude='__pycache__/' --exclude='*.pyc' \
  --exclude='data/' --exclude='checkpoints/' \
  "$ROOT/prod_bc" "$BUILD/"

# prod_rl/ (the arena engine + featurizer base the BC imports) minus bloat.
rsync -a \
  --exclude='__pycache__/' --exclude='*.pyc' \
  --exclude='data/' --exclude='checkpoints/' --exclude='arena/reference.pt' \
  "$ROOT/prod_rl" "$BUILD/"

# strength cache: featurize reads prod_bc/data/agent_strength_counts.pt (cache
# hit => no agent_stats scan => no archive/ dependency on Kaggle).
mkdir -p "$BUILD/prod_bc/data"
cp "$ROOT/prod_bc/data/agent_strength_counts.pt" "$BUILD/prod_bc/data/"

# Optional extra checkpoints to ship inside the code dataset (the PPO kernel's BC
# + critic inputs; checkpoints/ is otherwise excluded). The caller passes
# repo-relative paths in $ORBIT_SHIP_CKPTS (space-separated) — names are NOT
# hardcoded here, so renaming a checkpoint only changes the caller. Empty (the
# featurize/train workflow) = code-only.
for CK in ${ORBIT_SHIP_CKPTS:-}; do
  if [[ -f "$ROOT/$CK" ]]; then
    mkdir -p "$BUILD/$(dirname "$CK")"; cp "$ROOT/$CK" "$BUILD/$CK"; echo "  shipped $CK"
  else echo "  WARN: ORBIT_SHIP_CKPTS entry not found: $CK" >&2; fi
done

# Optional rule-based opponent agents (route A) for the PPO kernel's --scripted-opponents.
# Caller passes repo-relative .py paths in $ORBIT_SHIP_AGENTS (space-separated); copied flat
# into scripted_agents/<family__file>.py so the kernel globs them with no path collisions.
for AG in ${ORBIT_SHIP_AGENTS:-}; do
  if [[ -f "$ROOT/$AG" ]]; then
    mkdir -p "$BUILD/scripted_agents"
    base="$(echo "$AG" | sed 's#^Agents/agents/##; s#/#__#g')"
    cp "$ROOT/$AG" "$BUILD/scripted_agents/$base"; echo "  shipped agent $base"
  else echo "  WARN: ORBIT_SHIP_AGENTS entry not found: $AG" >&2; fi
done

cp "$ROOT/kaggle/arena/code-metadata.json" "$BUILD/dataset-metadata.json"

echo "staged arena code -> $BUILD ($(du -sh "$BUILD" | cut -f1))"
