#!/usr/bin/env bash
# Refresh the code dataset, then push + run a featurize kernel (GPU).
# Assumes the shards dataset already exists (./push_shards.sh).
#
#   ./push_featurize.sh                       # ALL days  -> kernel arena-featurize
#   ./push_featurize.sh 06-13                 # one day   -> kernel arena-featurize-06-13
#   ./push_featurize.sh 06-14 arena-feat-0614 # one day, custom slug (dodge a wedged slug)
#
# Per-day mode stages a copy of featurize/ with DAY rewritten and a fresh
# kernel-metadata.json. The kernel slug defaults to arena-featurize-<day>; pass a
# 2nd arg to override it (e.g. when Kaggle leaves a half-created slug stuck and
# refuses to recreate it). The title is derived from the slug so Kaggle's
# id-slug/title check always passes. The train kernel then sources these (see
# push_train.sh) and combines them.
#   ORBIT_SHARDS_DS=yigitkayali/orbitwars-bc-shards-curated4 \
#     ./push_featurize.sh "" arena-featurize-curated4   # featurize the curated set
# The shards dataset is env-overridable (default = the day-shards dataset); the
# kernel's _find_shards reads whichever single shards dataset is attached.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DAY="${1:-}"
SLUG="${2:-}"
SHARDS_DS="${ORBIT_SHARDS_DS:-yigitkayali/orbitwars-bc-shards}"

bash "$ROOT/kaggle/arena/push_code.sh"

SRC="$ROOT/kaggle/arena/featurize"
if [[ -n "$DAY" ]]; then
  KID="${SLUG:-arena-featurize-$DAY}"
else
  KID="${SLUG:-arena-featurize}"
fi
# Always stage so the shards dataset can be swapped via metadata (both branches).
STAGE="$ROOT/kaggle/arena/.featurize_$KID"
rm -rf "$STAGE"; mkdir -p "$STAGE"
if [[ -n "$DAY" ]]; then
  sed "s/^DAY = .*/DAY = \"$DAY\"/" "$SRC/kaggle_run.py" > "$STAGE/kaggle_run.py"
else
  cp "$SRC/kaggle_run.py" "$STAGE/kaggle_run.py"           # DAY = None (all shards in the dataset)
fi
python3 - "$STAGE/kernel-metadata.json" "$KID" "$SHARDS_DS" <<'PY'
import json, sys
out, slug, shards_ds = sys.argv[1], sys.argv[2], sys.argv[3]
json.dump({
    "id": f"yigitkayali/{slug}",
    "title": " ".join(w.capitalize() for w in slug.split("-")),  # slugifies back to slug
    "code_file": "kaggle_run.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
    "dataset_sources": ["yigitkayali/orbitwars-arena-code", shards_ds],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}, open(out, "w"), indent=2)
PY
PUSHDIR="$STAGE"
echo "[featurize] kernel $KID (DAY=${DAY:-ALL}, shards=$SHARDS_DS)"

# Force T4 if this CLI supports --accelerator (current pytorch image needs T4,
# not the default P100). Older CLIs lack the flag -> set "GPU T4 x2" in the
# kernel UI once (it persists across pushes). Override via ORBIT_ACCEL.
ACCEL="${ORBIT_ACCEL:-NvidiaTeslaT4}"
PUSH=(-p "$PUSHDIR")
if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
  PUSH+=(--accelerator "$ACCEL")
  echo "[featurize] accelerator=$ACCEL"
else
  echo "[featurize] NOTE: kaggle CLI lacks --accelerator -> set 'GPU T4 x2' in the kernel UI"
  echo "[featurize]       (persists across pushes). To get the flag: pip install -U kaggle"
fi
echo "[featurize] pushing kernel (starts a GPU run)"
kaggle kernels push "${PUSH[@]}"
echo "[featurize] watch: kaggle kernels status yigitkayali/$KID"
echo "[featurize] when ALL per-day featurize kernels are DONE, run:"
echo "[featurize]   ./kaggle/arena/push_train.sh <day-or-slug> [<day-or-slug> ...]"
