#!/usr/bin/env bash
# One-command Kaggle sync+run: stage the code, version the private code dataset,
# then push the runner kernel (which triggers a fresh headless run on Kaggle).
#
#   ./kaggle/push.sh ["commit message"]
#
# First invocation CREATES the dataset; later ones add a new VERSION. The kernel
# push always updates + runs. Pull results when it finishes:
#   kaggle kernels status  yigitkayali/league-runner
#   kaggle kernels output  yigitkayali/league-runner -p kaggle/out
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DS="yigitkayali/orbitwars-rl-code"
MSG="${1:-update $(date -u +%Y-%m-%dT%H:%MZ)}"

bash "$ROOT/kaggle/stage.sh"

if kaggle datasets status "$DS" >/dev/null 2>&1; then
  echo "[push] dataset exists -> new version"
  kaggle datasets version -p "$ROOT/kaggle/build" -m "$MSG" --dir-mode tar
else
  echo "[push] creating private dataset $DS"
  kaggle datasets create -p "$ROOT/kaggle/build" --dir-mode tar   # private by default
fi

echo "[push] waiting for code dataset to become ready"
for i in {1..60}; do
  status="$(kaggle datasets status "$DS" 2>/dev/null || true)"
  if [[ "$status" == "ready" ]]; then
    echo "[push] dataset ready"
    break
  fi
  if [[ "$i" == "60" ]]; then
    echo "[push] dataset not ready after waiting; last status: ${status:-<empty>}" >&2
    exit 1
  fi
  echo "[push] dataset status: ${status:-<empty>} (waiting)"
  sleep 5
done

echo "[push] pushing runner kernel (this starts a run)"
kaggle kernels push -p "$ROOT/kaggle/runner"

echo "[push] done. watch:  kaggle kernels status yigitkayali/league-runner"
