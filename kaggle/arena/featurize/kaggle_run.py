#!/usr/bin/env python
"""Kaggle kernel: batched GPU featurization of the compact arena shards.

Inputs (attached datasets):
  - yigitkayali/orbitwars-arena-code : staged code (prod_bc/, prod_rl/) + the
    prod_bc/data/agent_strength_counts.pt cache (so no replay scan is needed).
  - yigitkayali/orbitwars-bc-shards  : arena_shards.zip (compact shards).

Runs prod_bc.arena_batch_featurize on the GPU -> /kaggle/working/arena_feat/,
which the train kernel reads via kernel_sources.
"""
import os
import sys
import tarfile
import traceback
import zipfile
from pathlib import Path

# Day to featurize, e.g. "06-13" -> only arena_shards/06-13/. None = all days.
# push_featurize.sh <day> rewrites THIS line (anchored at start) per per-day kernel.
DAY = None

# ----------------------------- RUN ARGS --------------------------------------
ARGS = {
    "batch": 1024,
    "horizon": 12,
    "min_strength": 0.4,
    "min_games": 5,
    "shrink_k": 10.0,
    "max_p": 40,          # pad planets to this (columnar); rare states with more are skipped
    "max_f": 64,
    "limit": None,        # int for a quick smoke run; None = all
}
# ------------------------------------------------------------------------------

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/arena_col")


def _find_code():
    """Code root containing prod_bc/ (tar-mode datasets mount as <dir>.tar)."""
    for root in [INPUT / "orbitwars-arena-code", *INPUT.rglob("*")]:
        if root.is_dir() and (root / "prod_bc").is_dir():
            return root
    dest = Path("/kaggle/working/code")
    dest.mkdir(parents=True, exist_ok=True)
    for tar in INPUT.rglob("*.tar"):
        with tarfile.open(tar) as tf:
            tf.extractall(dest)
    if (dest / "prod_bc").is_dir():
        return dest
    raise SystemExit("could not find prod_bc/ in the code dataset")


def _find_shards(day=None):
    """Resolve the shard dir from the SHARDS dataset only (never the code
    dataset's prod_bc/data/agent_strength_counts.pt). Handles the zip and the
    already-extracted case (Kaggle auto-expands dataset zips).

    With `day`, returns that day's subfolder (`arena_shards/<day>/`); otherwise
    the dataset root (which holds the per-day subfolders). NB: the root is the
    dataset mount dir, NOT a `.pt` parent — when the dataset mounts with day
    subfolders the parent of a shard is itself a day folder."""
    in_shards = lambda p: "orbitwars-bc-shards" in str(p)
    roots = []
    # If Kaggle left our upload zipped, extract it (preserves <day>/ paths).
    for z in INPUT.rglob("*.zip"):
        if in_shards(z):
            dest = Path("/kaggle/working/arena_shards")
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
            roots.append(dest)
            break
    # Auto-extracted case: the dataset mount dir (named after the dataset slug).
    # Glob-match so a sibling shards dataset (e.g. orbitwars-bc-shards-curated4) is
    # also found; attach only ONE shards dataset per kernel to stay unambiguous.
    roots += [p for p in INPUT.rglob("*orbitwars-bc-shards*") if p.is_dir()]
    roots = [r for r in roots if any(r.rglob("*.pt"))]
    if not roots:
        raise SystemExit("could not find arena shard *.pt in the orbitwars-bc-shards dataset")
    if day:
        for r in roots:                       # depth-robust: <root>/.../<day>/*.pt
            for d in sorted(r.rglob(day)):
                if d.is_dir() and any(d.glob("*.pt")):
                    return d
        raise SystemExit(f"no shards for day {day!r} under {[str(r) for r in roots]}")
    return roots[0]


def main():
    code = _find_code()
    shards = _find_shards(DAY)
    sys.path.insert(0, str(code))
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    print(f"[featurize] torch {torch.__version__} "
          f"device={'cuda' if torch.cuda.is_available() else 'cpu'} "
          f"code={code} day={DAY or 'ALL'} shards={shards}", flush=True)

    argv = ["arena_columnar",
            "--shards", str(shards), "--out", str(OUT), "--folder", str(shards),
            "--batch", str(ARGS["batch"]), "--horizon", str(ARGS["horizon"]),
            "--max-p", str(ARGS["max_p"]), "--max-f", str(ARGS["max_f"]),
            "--min-strength", str(ARGS["min_strength"]),
            "--min-games", str(ARGS["min_games"]),
            "--shrink-k", str(ARGS["shrink_k"])]
    if ARGS["limit"] is not None:
        argv += ["--limit", str(ARGS["limit"])]
    sys.argv = argv
    from prod_bc.arena_columnar import main as feat_main
    feat_main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
