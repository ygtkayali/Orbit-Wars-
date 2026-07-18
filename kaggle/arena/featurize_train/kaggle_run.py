#!/usr/bin/env python
"""Kaggle kernel: featurize + train in ONE run (Design A).

Featurizes the compact shards to /kaggle/working/arena_feat (SCRATCH, GPU),
stream-trains the folded-head BC from it, saves only the checkpoint, then
DELETES the feature dir. So the persisted kernel output is just
arena_bc_folded.pt — the (20 GB) output limit never applies to the ~12 GB of
feature shards, which live and die inside the run.

Inputs (attached datasets):
  - yigitkayali/orbitwars-arena-code  : staged code (prod_bc/, prod_rl/) + cache.
  - yigitkayali/orbitwars-bc-shards   : arena_shards.zip (compact shards).
"""
import os
import shutil
import sys
import tarfile
import traceback
import zipfile
from pathlib import Path

# ----------------------------- FEATURIZE ARGS (columnar memmap) ---------------
FEAT = {
    "batch": 1024,
    "horizon": 12,
    "min_strength": 0.4,
    "min_games": 5,
    "shrink_k": 10.0,
    "max_p": 40,          # pad planets to this; rare states with more are skipped
    "max_f": 64,
    "limit": None,        # int for a smoke run; None = all
}
# ----------------------------- TRAIN ARGS ------------------------------------
TRAIN = {
    "epochs": 8,
    "batch_size": 1024,
    "lr": 1e-3,
    "hold_keep": 1.0,
    "hold_weight": 0.5,   # down-weight HOLD/no-op rows so launches aren't drowned out (sweep best ~0.5)
    "holdout_frac": 0.15,
    "hidden": 128,        # bump (256) when scaling
    "arch": "deepset",    # "deepset" | "attn"
    "n_layers": 2,
    "n_heads": 4,
    "seed": 0,
    "stream": True,       # reload shards per epoch — fits the ~13GB GPU-instance RAM
}
# ------------------------------------------------------------------------------

INPUT = Path("/kaggle/input")
CODE_SLUG = "orbitwars-arena-code"
SHARDS_SLUG = "orbitwars-bc-shards"
EXTRACTED = Path("/kaggle/working/orbitwars-arena-code")
COL_DIR = Path("/kaggle/working/arena_col")     # columnar memmap scratch
OUT = Path("/kaggle/working/arena_bc_folded.pt")
MARKER = "prod_bc"


def _find_code():
    if (EXTRACTED / MARKER).is_dir():
        return EXTRACTED
    roots = [INPUT / CODE_SLUG] if (INPUT / CODE_SLUG).exists() else []
    roots += [p for p in INPUT.rglob("*") if p.is_dir()]
    for root in sorted(dict.fromkeys(roots)):
        if (root / MARKER).is_dir():
            return root
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    for archive in sorted({a for root in roots for a in root.rglob("*.tar")}):
        with tarfile.open(archive) as tf:
            top = archive.stem
            has_top = any(n.split("/", 1)[0] == top for n in tf.getnames())
            target = EXTRACTED if has_top else EXTRACTED / top
            target.mkdir(parents=True, exist_ok=True)
            tf.extractall(target)
    if (EXTRACTED / MARKER).is_dir():
        return EXTRACTED
    raise SystemExit(f"could not locate {MARKER}/ in the code dataset")


def _find_shards():
    """Shard dir from the SHARDS dataset only — unzip arena_shards.zip, else use
    already-extracted *.pt (never the code dataset's strength cache)."""
    in_shards = lambda p: SHARDS_SLUG in str(p)
    for z in INPUT.rglob("*.zip"):
        if in_shards(z):
            dest = Path("/kaggle/working/arena_shards"); dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
            break
    cands = [Path("/kaggle/working/arena_shards")]
    cands += sorted({p.parent for p in INPUT.rglob("*.pt") if in_shards(p)})
    for d in cands:
        # rglob: arena_columnar globs recursively, so a dir whose *.pt sit in
        # per-day subfolders is still a valid shard root.
        if d.is_dir() and any(d.rglob("*.pt")):
            return d
    raise SystemExit("could not find arena shard *.pt in the orbitwars-bc-shards dataset")


def _run(module_main, argv):
    old = sys.argv
    try:
        sys.argv = argv
        module_main()
    finally:
        sys.argv = old


def main():
    code = _find_code()
    shards = _find_shards()
    sys.path.insert(0, str(code))
    COL_DIR.mkdir(parents=True, exist_ok=True)

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ft] torch {torch.__version__} device={dev} code={code} shards={shards}", flush=True)

    # Phase 1: featurize -> COLUMNAR memmap scratch
    fargv = ["arena_columnar",
             "--shards", str(shards), "--out", str(COL_DIR), "--folder", str(shards),
             "--batch", str(FEAT["batch"]), "--horizon", str(FEAT["horizon"]),
             "--max-p", str(FEAT["max_p"]), "--max-f", str(FEAT["max_f"]),
             "--min-strength", str(FEAT["min_strength"]), "--min-games", str(FEAT["min_games"]),
             "--shrink-k", str(FEAT["shrink_k"])]
    if FEAT["limit"] is not None:
        fargv += ["--limit", str(FEAT["limit"])]
    print("[ft] phase 1: columnar featurize", flush=True)
    from prod_bc.arena_columnar import main as col_main
    _run(col_main, fargv)
    if dev == "cuda":
        torch.cuda.empty_cache()

    # Phase 2: memmap-train from the columnar store (loads in seconds, low RAM)
    targv = ["arena_bc_train", "--columnar-dir", str(COL_DIR),
             "--epochs", str(TRAIN["epochs"]), "--batch-size", str(TRAIN["batch_size"]),
             "--lr", str(TRAIN["lr"]), "--hold-keep", str(TRAIN["hold_keep"]),
             "--hold-weight", str(TRAIN["hold_weight"]),
             "--holdout-frac", str(TRAIN["holdout_frac"]), "--hidden", str(TRAIN["hidden"]),
             "--arch", str(TRAIN["arch"]), "--n-layers", str(TRAIN["n_layers"]),
             "--n-heads", str(TRAIN["n_heads"]), "--seed", str(TRAIN["seed"]),
             "--out", str(OUT)]
    print("[ft] phase 2: train", flush=True)
    from prod_bc.arena_bc_train import main as train_main
    _run(train_main, targv)

    # drop the scratch features so the persisted output is only the checkpoint
    shutil.rmtree(COL_DIR, ignore_errors=True)
    shutil.rmtree("/kaggle/working/arena_shards", ignore_errors=True)
    print(f"[ft] done -> {OUT} (columnar scratch deleted; output = checkpoint only)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
