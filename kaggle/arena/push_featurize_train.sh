#!/usr/bin/env bash
# Design A: refresh code, then push+run the single featurize+train kernel.
# Features live in /kaggle/working scratch and are deleted before the run ends,
# so the persisted output is only the checkpoint (the 20GB output limit never
# applies to the feature shards). Assumes the shards dataset already exists.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

bash "$ROOT/kaggle/arena/push_code.sh" "${1:-}"

# Force T4 if the CLI supports it (pytorch image needs T4, not the default P100).
ACCEL="${ORBIT_ACCEL:-NvidiaTeslaT4}"
PUSH=(-p "$ROOT/kaggle/arena/featurize_train")
if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
  PUSH+=(--accelerator "$ACCEL")
  echo "[ft] accelerator=$ACCEL"
else
  echo "[ft] NOTE: kaggle CLI lacks --accelerator -> set 'GPU T4 x2' in the kernel UI once"
fi
echo "[ft] pushing kernel (starts a GPU run: featurize -> train -> checkpoint)"
kaggle kernels push "${PUSH[@]}"
echo "[ft] watch:  kaggle kernels status yigitkayali/arena-featurize-train"
echo "[ft] output: kaggle kernels output yigitkayali/arena-featurize-train -p kaggle/arena/out"
