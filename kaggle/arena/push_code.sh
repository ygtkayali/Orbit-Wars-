#!/usr/bin/env bash
# Stage + create/version the shared arena code dataset (yigitkayali/orbitwars-arena-code).
# Used by BOTH the featurize and train kernels.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DS="yigitkayali/orbitwars-arena-code"
BUILD="$ROOT/kaggle/arena/code_build"
MSG="${1:-arena code $(date -u +%Y-%m-%dT%H:%MZ)}"

bash "$ROOT/kaggle/arena/stage_code.sh"

if kaggle datasets status "$DS" >/dev/null 2>&1; then
  echo "[code] dataset exists -> new version"
  kaggle datasets version -p "$BUILD" -m "$MSG" --dir-mode tar
else
  echo "[code] creating private dataset $DS"
  kaggle datasets create -p "$BUILD" --dir-mode tar
fi

echo "[code] waiting for dataset to become ready"
for i in {1..60}; do
  # the CLI may prepend an "outdated API Version" warning -> take the last line.
  status="$(kaggle datasets status "$DS" 2>/dev/null | tail -1 | tr -d '[:space:]' || true)"
  [[ "$status" == "ready" ]] && { echo "[code] dataset ready"; exit 0; }
  [[ "$i" == "60" ]] && { echo "[code] not ready; last: ${status:-<empty>}" >&2; exit 1; }
  echo "[code] status: ${status:-<empty>} (waiting)"; sleep 5
done
