#!/usr/bin/env bash
# Push + run the train kernel (GPU). It pulls the columnar feature stores from
# the featurize kernels via kernel_sources, so run this only AFTER those have
# finished. Re-run push_code.sh first if code changed.
#
#   ./push_train.sh                              # source the single all-days arena-featurize
#   ./push_train.sh 06-12 06-13 06-14            # source per-day kernels + train combined
#   ./push_train.sh 06-12 06-13 arena-feat-0614  # mix days + explicit slugs (custom-slug days)
#
# Each token is a day (NN-NN -> kernel arena-featurize-<day>) or a bare kernel
# slug used as-is (for days featurized under a custom slug). The kernel finds
# every columnar store and arena_bc_train combines them (MultiColumnarDataset).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DAYS=("$@")

SRC="$ROOT/kaggle/arena/train"
if [[ ${#DAYS[@]} -gt 0 ]]; then
  STAGE="$ROOT/kaggle/arena/.train_multi"
  rm -rf "$STAGE"; mkdir -p "$STAGE"
  cp "$SRC/kaggle_run.py" "$STAGE/"
  python3 - "$STAGE/kernel-metadata.json" "${DAYS[@]}" <<'PY'
import json, re, sys
out, toks = sys.argv[1], sys.argv[2:]
# NN-NN -> arena-featurize-<day>; anything else is used as a bare kernel slug.
kern = lambda t: f"arena-featurize-{t}" if re.fullmatch(r"\d{2}-\d{2}", t) else t
json.dump({
    "id": "yigitkayali/arena-bc-train",
    "title": "Arena BC Train",
    "code_file": "kaggle_run.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
    "dataset_sources": ["yigitkayali/orbitwars-arena-code"],
    "competition_sources": [],
    "kernel_sources": [f"yigitkayali/{kern(t)}" for t in toks],
    "model_sources": [],
}, open(out, "w"), indent=2)
PY
  PUSHDIR="$STAGE"
  echo "[train] combining days: ${DAYS[*]}"
else
  PUSHDIR="$SRC"
  echo "[train] single source: arena-featurize"
fi

# Force T4 if the CLI supports it (see push_featurize.sh). Override via ORBIT_ACCEL.
ACCEL="${ORBIT_ACCEL:-NvidiaTeslaT4}"
PUSH=(-p "$PUSHDIR")
if kaggle kernels push --help 2>&1 | grep -q -- '--accelerator'; then
  PUSH+=(--accelerator "$ACCEL")
  echo "[train] accelerator=$ACCEL"
else
  echo "[train] NOTE: kaggle CLI lacks --accelerator -> set 'GPU T4 x2' in the kernel UI once"
fi
echo "[train] pushing kernel (starts a GPU run)"
kaggle kernels push "${PUSH[@]}"
echo "[train] watch:  kaggle kernels status yigitkayali/arena-bc-train"
echo "[train] output: kaggle kernels output yigitkayali/arena-bc-train -p kaggle/arena/out"
