#!/usr/bin/env bash
# One-command BC Kaggle sync+run:
#   1. stage the BC code dataset,
#   2. create/version yigitkayali/orbitwars-bc-code,
#   3. push yigitkayali/bc-runner, which starts a run.
#
# Usage:
#   ./kaggle/bc/push.sh ["commit message"]
#
# Pull results when it finishes:
#   kaggle kernels status yigitkayali/bc-runner
#   kaggle kernels output yigitkayali/bc-runner -p kaggle/bc/out
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DS="yigitkayali/orbitwars-bc-code"
MSG="${1:-bc update $(date -u +%Y-%m-%dT%H:%MZ)}"

bash "$ROOT/kaggle/bc/stage.sh"

if kaggle datasets status "$DS" >/dev/null 2>&1; then
  echo "[bc-push] dataset exists -> new version"
  kaggle datasets version -p "$ROOT/kaggle/bc_build" -m "$MSG" --dir-mode tar
else
  echo "[bc-push] creating private dataset $DS"
  kaggle datasets create -p "$ROOT/kaggle/bc_build" --dir-mode tar
fi

echo "[bc-push] waiting for code dataset to become ready"
for i in {1..60}; do
  status="$(kaggle datasets status "$DS" 2>/dev/null || true)"
  if [[ "$status" == "ready" ]]; then
    echo "[bc-push] dataset ready"
    break
  fi
  if [[ "$i" == "60" ]]; then
    echo "[bc-push] dataset not ready after waiting; last status: ${status:-<empty>}" >&2
    exit 1
  fi
  echo "[bc-push] dataset status: ${status:-<empty>} (waiting)"
  sleep 5
done

echo "[bc-push] pushing BC runner kernel (this starts a run)"
kaggle kernels push -p "$ROOT/kaggle/bc"

echo "[bc-push] done. watch: kaggle kernels status yigitkayali/bc-runner"
