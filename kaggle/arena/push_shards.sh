#!/usr/bin/env bash
# Upload the COMPACT arena shards as a SINGLE zip (fast — one archive instead of
# ~1500 separate file uploads). The featurize kernel unzips it. Run once, then
# re-run only when the shards change (e.g. after re-extracting more games).
#
#   ./push_shards.sh                                  # default day-shards -> orbitwars-bc-shards
#   ORBIT_SHARDS_DIR=prod_bc/data/arena_shards_curated4 \
#   ORBIT_SHARDS_DS=yigitkayali/orbitwars-bc-shards-curated4 ./push_shards.sh
# The DS slug MUST contain "orbitwars-bc-shards" so the featurize kernel's
# _find_shards picks it up. Source dir + slug are env-overridable; defaults
# reproduce the original behavior exactly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DS="${ORBIT_SHARDS_DS:-yigitkayali/orbitwars-bc-shards}"
SHARDS="${ORBIT_SHARDS_DIR:+$ROOT/$ORBIT_SHARDS_DIR}"; SHARDS="${SHARDS:-$ROOT/prod_bc/data/arena_shards}"
BUILD="$ROOT/kaggle/arena/shards_build"
MSG="${1:-shards $(date -u +%Y-%m-%dT%H:%MZ)}"

[[ -d "$SHARDS" ]] || { echo "missing $SHARDS" >&2; exit 1; }
rm -rf "$BUILD"; mkdir -p "$BUILD"
# shards may live in per-day subdirs (arena_shards/<MM-DD>/*.pt) or flat (curated).
# Keep whatever structure exists in the zip so the featurize kernel can pick a day
# (DAY arg) when present; arena_columnar globs *.pt recursively either way.
n=$(find "$SHARDS" -name '*.pt' | wc -l)
echo "[shards] zipping $n shards from $SHARDS -> arena_shards.zip (DS=$DS)"
( cd "$SHARDS" && zip -q -r -0 "$BUILD/arena_shards.zip" . -i '*.pt' )   # -0: store (.pt are torch blobs, already dense); -r: keep subfolder paths
# dataset-metadata.json is generated from the slug so a curated DS gets the right id/title.
python3 - "$BUILD/dataset-metadata.json" "$DS" <<'PY'
import json, sys
out, ds = sys.argv[1], sys.argv[2]
json.dump({"title": ds.split("/")[-1], "id": ds, "licenses": [{"name": "CC0-1.0"}]},
          open(out, "w"), indent=2)
PY
echo "[shards] zip size: $(du -sh "$BUILD/arena_shards.zip" | cut -f1)"

if kaggle datasets status "$DS" >/dev/null 2>&1; then
  echo "[shards] dataset exists -> new version"
  kaggle datasets version -p "$BUILD" -m "$MSG"
else
  echo "[shards] creating private dataset $DS"
  kaggle datasets create -p "$BUILD"
fi
echo "[shards] done. watch: kaggle datasets status $DS"
