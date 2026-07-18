# Arena BC pipeline — command reference

End-to-end commands for the per-planet behavior-cloning pipeline, **local** and
their **Kaggle GPU** counterparts. Kaggle-specific details (datasets, kernels,
accelerator) live in [`kaggle/arena/README.md`](../kaggle/arena/README.md).

## Stages & data flow

```
episodes JSON ──(extract)──> shards ──(featurize)──> columnar store ──(train)──> checkpoint
                  strength tables feed both extract (weights) and featurize (filter)
```

| stage | reads | writes | local script | Kaggle |
|---|---|---|---|---|
| strength | episodes | `agent_strength*.pt` | `build_strength.py` | shipped via `push_code.sh` |
| shards | episodes | `arena_shards/<day>/` | `arena_extract.py` | `push_shards.sh` (upload) |
| featurize | shards | `arena_col/` store | `arena_columnar.py` | `push_featurize.sh <day>` |
| train | store(s) | `arena_bc_*.pt` | `arena_bc_train.py` | `push_train.sh <days>` |

> **Per-day strength matters**: competitors resubmit daily, so each day's rankings
> differ. Rebuild strength per day before extracting/featurizing that day. The
> per-day weight is baked into shards at extract time; the featurize *filter* uses
> the **active** `agent_strength_counts.pt` (one file — see caveat at bottom).

All commands run from the repo root. Use **4 workers** (4 physical cores).

---

## 1. Strength tables (per day)

```bash
python prod_bc/build_strength.py --folder orbit-wars-episodes-06-14
```
Writes `agent_strength_06-14.pt` + `agent_strength_counts_06-14.pt` (dated) and
overwrites the active `agent_strength.pt` / `agent_strength_counts.pt`. Run this
**before** extracting/featurizing a day.

## 2. Shards (extract) — per day

```bash
python prod_bc/arena_extract.py \
  --folder orbit-wars-episodes-06-14 \
  --out prod_bc/data/arena_shards/06-14 \
  --workers 4
```
Idempotent (skips already-written `.pt`). Baked per-example weight = the active
`agent_strength.pt`, so build strength for that day first.

**Kaggle:** shards are extracted **locally**, then uploaded as one zip:
```bash
./kaggle/arena/push_shards.sh          # zips all arena_shards/<day>/ -> orbitwars-bc-shards dataset
```

## 3. Featurize (columnar store)

**Local** (per day → its own store; needs the active `agent_strength_counts.pt`):
```bash
python -m prod_bc.arena_columnar \
  --shards prod_bc/data/arena_shards/06-14 \
  --out   prod_bc/data/arena_col/06-14 \
  --folder prod_bc/data/arena_shards/06-14 \
  --max-p 40 --max-f 64 --horizon 12 \
  --min-strength 0.4 --min-games 5 --shrink-k 10 --batch 1024
```
Produces a uint8-edge memmap store (`meta.json` + `*.npy`). ~7 GB local RAM is
fine (memmap), but featurizing the full day runs the engine and is slow on CPU.

**Kaggle** (one GPU kernel per day; ships code first, picks the day's subfolder):
```bash
./kaggle/arena/push_featurize.sh 06-14                    # -> kernel arena-featurize-06-14
./kaggle/arena/push_featurize.sh 06-14 arena-featurize-0614   # custom slug if the default is wedged
```
Verify a kernel produced a real store before training on it:
```bash
kaggle kernels status yigitkayali/arena-featurize-0614
kaggle kernels output yigitkayali/arena-featurize-0614 -p /tmp/chk && cat /tmp/chk/arena_col/meta.json
# expect "n": ~0.8-1.0M and "edge_dtype": "uint8"
```

## 4. Train

**Local** (combine days with multiple `--columnar-dir`; on this box only small/
deepset runs are feasible — no GPU, 7 GB RAM):
```bash
python -m prod_bc.arena_bc_train \
  --columnar-dir prod_bc/data/arena_col/06-12 prod_bc/data/arena_col/06-13 prod_bc/data/arena_col/06-14 \
  --arch relational --hidden 256 --hm 96 \
  --epochs 8 --batch-size 1024 --lr 1e-3 --weight-decay 2e-4 --grad-clip 1.0 \
  --hold-weight 0.5 --holdout-frac 0.05 --max-eval 40000 \
  --out prod_bc/checkpoints/arena_bc.pt
```
- Prints `loaded N columnar store(s):` with each path + `n` at the start — **check
  this** to confirm the right days loaded (stores are auto-discovered, not verified).
- `--max-eval 40000`: caps per-epoch holdout eval (full 15% holdout = ~400k = minutes/epoch for no gain).
- **Warm-start / fine-tune**: `--init-from prod_bc/checkpoints/arena_bc.pt`
  (e.g. a few epochs at a lower `--hold-weight` to raise launch rate; `hidden/arch/hm` must match).

**Kaggle** (sources the per-day featurize kernels, trains combined). Tune via
`ARGS` in `kaggle/arena/train/kaggle_run.py`:
```bash
bash kaggle/arena/push_code.sh                             # ship prod_bc/ code + strength cache
./kaggle/arena/push_train.sh 06-12 06-13 arena-featurize-0614   # each token: day (NN-NN) or bare kernel slug
kaggle kernels status  yigitkayali/arena-bc-train
kaggle kernels output  yigitkayali/arena-bc-train -p kaggle/arena/out   # -> arena_bc_folded.pt
```
After it finishes, **verify what it trained on** — the checkpoint records it:
```python
import torch; print(torch.load("kaggle/arena/out/arena_bc_folded.pt", weights_only=False)["args"]["columnar_dir"])
```

---

## Typical flows

**Add a new day, retrain combined (Kaggle):**
```bash
python prod_bc/build_strength.py --folder orbit-wars-episodes-06-15
python prod_bc/arena_extract.py --folder orbit-wars-episodes-06-15 --out prod_bc/data/arena_shards/06-15 --workers 4
./kaggle/arena/push_shards.sh
./kaggle/arena/push_featurize.sh 06-15
# wait for COMPLETE + valid meta.json, then:
./kaggle/arena/push_train.sh 06-12 06-13 06-14 06-15
```

**Re-run train after a code change:** always `bash kaggle/arena/push_code.sh` first
— `push_train.sh` does **not** refresh the code dataset.

## Gotchas

- **`push_train.sh` / `push_featurize.sh` don't deploy code edits by themselves** —
  `push_featurize.sh` runs `push_code.sh`, but `push_train.sh` does not. After editing
  `prod_bc/*.py`, run `push_code.sh` before `push_train.sh`. (`code_build/` is
  regenerated from `prod_bc/` by `stage_code.sh`; never hand-edit it.)
- **Train auto-discovers stores** (`_find_col_dirs` globs every mounted `arena_col`).
  An empty/missing day store is silently dropped and a stray one silently used — so
  read the `loaded N store(s)` lines and the checkpoint's `args.columnar_dir`.
- **Featurize filter uses ONE active `agent_strength_counts.pt`** for whatever day it
  runs (the per-day counts aren't selected per-kernel). To filter day X by X's own
  rankings: `build_strength.py --folder <X>` → `push_code.sh` → featurize X. Otherwise
  all days are filtered by whichever counts file is currently active.
- **uint8 edges**: stores are uint8 (half size/IO). Old fp16 stores still load
  (backward-compatible); re-featurize to get the smaller ones.
