#!/usr/bin/env python
"""Kaggle kernel: train the folded-head arena BC on the GPU.

Inputs:
  - yigitkayali/orbitwars-arena-code : staged code (prod_bc/, prod_rl/).
  - kernel_sources arena-featurize    : the feat_*.pt feature shards.

Runs prod_bc.arena_bc_train --feat-dir -> /kaggle/working/arena_bc_folded.pt.
"""
import sys
import tarfile
import traceback
from pathlib import Path

# ----------------------------- RUN ARGS --------------------------------------
ARGS = {
    "epochs": 5,            # 5-day corpus: ~5x states/epoch vs 1-day -> fewer passes (watch holdout top1 plateau)
    "batch_size": 1024,     # ~6-7GB relational activations at hidden=256/hm=96 on a 16GB T4; drop to 512 if OOM
    "lr": 1e-3,             # deepset/relational: 1e-3. attn wants 3e-4 (1e-3 overshoots -> launch-rate oscillation)
    "weight_decay": 2e-4,   # AdamW decay; bumped 1e-4->2e-4 for the larger (1.3M-param) net
    "grad_clip": 1.0,       # clip_grad_norm_ — stabilizes attn; harmless for deepset
    "hold_keep": 1.0,       # keep all owned rows (cheap on GPU)
    "hold_weight": 0.5,     # down-weight HOLD/no-op rows so launches aren't drowned out (sweep best ~0.5)
    "holdout_frac": 0.15,
    "hidden": 384,          # 256 for the 5-day corpus (millions of states) -> ~1.3M params; tested sweet spot
    "arch": "relational",   # "deepset" | "attn" | "relational" (deepset + edge-conditioned message pass)
    "n_layers": 2,          # attn only
    "n_heads": 4,           # attn only
    "hm": 96,               # relational only: edge-message width (compute/memory knob; lower if OOM)
    "seed": 0,
    "stream": True,         # reload shards per epoch — fits the ~13GB GPU-instance RAM
    "separated": False,     # FOLDED {HOLD|target} head (production). Writes arena_bc_folded.pt.
                            #   (separated head was closed-loop WORSE: 0.35 vs folded 0.50 vs prod_high.)
}
# ------------------------------------------------------------------------------

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/arena_bc_separated.pt" if ARGS.get("separated")
           else "/kaggle/working/arena_bc_folded.pt")


def _find_code():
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


def _find_col_dirs():
    """All columnar store dirs (each contains meta.json + edges.npy) across the
    attached per-day featurize kernels. Training combines them."""
    hits = sorted({p.parent for p in INPUT.rglob("meta.json")
                   if (p.parent / "edges.npy").exists()})
    if not hits:
        raise SystemExit("could not find a columnar store (are the featurize kernels attached?)")
    return hits


def main():
    code = _find_code()
    col_dirs = _find_col_dirs()
    sys.path.insert(0, str(code))
    import torch
    print(f"[train] torch {torch.__version__} "
          f"device={'cuda' if torch.cuda.is_available() else 'cpu'} "
          f"code={code} columnar_dirs={col_dirs}", flush=True)

    sys.argv = ["arena_bc_train",
                "--columnar-dir", *[str(d) for d in col_dirs],
                "--epochs", str(ARGS["epochs"]),
                "--batch-size", str(ARGS["batch_size"]),
                "--lr", str(ARGS["lr"]),
                "--weight-decay", str(ARGS["weight_decay"]),
                "--grad-clip", str(ARGS["grad_clip"]),
                "--hold-keep", str(ARGS["hold_keep"]),
                "--hold-weight", str(ARGS["hold_weight"]),
                "--holdout-frac", str(ARGS["holdout_frac"]),
                "--hidden", str(ARGS["hidden"]),
                "--arch", str(ARGS["arch"]),
                "--n-layers", str(ARGS["n_layers"]),
                "--n-heads", str(ARGS["n_heads"]),
                "--hm", str(ARGS["hm"]),
                "--seed", str(ARGS["seed"]),
                "--out", str(OUT)]
    if ARGS.get("stream"):
        sys.argv.append("--stream")
    if ARGS.get("separated"):
        sys.argv.append("--separated")
    from prod_bc.arena_bc_train import main as train_main
    train_main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
