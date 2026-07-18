# Arena BC — Kaggle GPU pipeline

Featurize + train the folded-head per-planet arena BC on Kaggle GPUs (local CPU
featurize/train is the bottleneck). Two kernels chained by `kernel_sources`.

## Datasets
- `yigitkayali/orbitwars-bc-shards` — the compact `prod_bc/data/arena_shards`
  (seed + per-turn moves + per-planet labels) uploaded as a **single
  `arena_shards.zip`** (one fast upload, not thousands of file uploads); the
  featurize kernel unzips it. Shards live in **per-day subfolders**
  (`arena_shards/<MM-DD>/`) and the zip preserves that structure, so one dataset
  serves every per-day featurize run. **Data; you upload it.**
- `yigitkayali/orbitwars-arena-code` — staged `prod_bc/` + `prod_rl/` + the
  `agent_strength_counts.pt` cache. **Code; staged by `push_code.sh`.** The PPO
  kernel also rides this dataset for its two checkpoint inputs: `push_ppo.sh`
  ships the BC + critic into it via `$ORBIT_SHIP_CKPTS` (no separate dataset).

## Kernels (GPU, internet off)
- `yigitkayali/arena-featurize-<day>` — one kernel per day; `arena_columnar` over
  that day's shards (`arena_shards/<day>/`) → a columnar memmap store in
  `/kaggle/working/arena_col/`, saved as the kernel output. (`arena-featurize`
  with no day suffix featurizes ALL days into one store.)
- `yigitkayali/arena-bc-train` — sources the per-day featurize kernels via
  `kernel_sources`, finds every columnar store, and trains on them **combined**
  (`MultiColumnarDataset`) → `/kaggle/working/arena_bc_folded.pt`.

## Workflow

### Recommended: per-day featurize, combined train
Featurize each day separately (its rankings are baked into that day's shard
weights), then train across all days at once. Add a new day by featurizing it and
re-running train with the expanded day list.
```bash
./kaggle/arena/push_shards.sh                       # once per shard change (all days, one zip)
./kaggle/arena/push_featurize.sh 06-12              # one GPU run per day...
./kaggle/arena/push_featurize.sh 06-13
./kaggle/arena/push_featurize.sh 06-14
# wait for all: kaggle kernels status yigitkayali/arena-featurize-06-14
./kaggle/arena/push_train.sh 06-12 06-13 06-14      # combine the per-day stores
kaggle kernels output yigitkayali/arena-bc-train -p kaggle/arena/out
```

### Alternative: one merged kernel (Design A — featurize + train)
`arena-featurize-train` featurizes to `/kaggle/working` scratch, stream-trains,
saves only the checkpoint, then **deletes the feature shards** — so the ~12 GB of
features never count against the 20 GB output limit (only the checkpoint
persists). Edit `featurize_train/kaggle_run.py` `FEAT`/`TRAIN` (e.g. `arch:"attn"`,
`hidden:256`).
```bash
./kaggle/arena/push_shards.sh            # once (re-run only when shards change)
./kaggle/arena/push_featurize_train.sh   # featurize -> train -> checkpoint, one GPU run
kaggle kernels status yigitkayali/arena-featurize-train
kaggle kernels output yigitkayali/arena-featurize-train -p kaggle/arena/out
```

### Alternative: two separate kernels
Featurize SAVES its shards as a dataset (counts against the 20 GB output limit),
train sources them via `kernel_sources`. Useful to inspect/reuse the features.
```bash
./kaggle/arena/push_shards.sh
./kaggle/arena/push_featurize.sh
kaggle kernels status yigitkayali/arena-featurize          # wait for complete
./kaggle/arena/push_train.sh
kaggle kernels output yigitkayali/arena-bc-train -p kaggle/arena/out
```

## PPO (RL) kernel — `yigitkayali/arena-ppo`

Per-planet full-NN **PPO** (self-play: mirror + snapshot league, KL-to-frozen-BC₀
anchor), warm-started from the BC clone + the shaped critic. Pure code+checkpoint
kernel — no featurize/shards, no `kernel_sources`; it only mounts the code
dataset. Output: `/kaggle/working/{pp_ppo_latest,pp_ppo_best}.pt` + `pp_ppo_log.jsonl`.

```bash
# defaults: bc=arena_bc_final_boss.pt, critic=pp_critic.pt (override as args)
./kaggle/arena/push_ppo.sh
./kaggle/arena/push_ppo.sh prod_bc/checkpoints/<bc>.pt prod_rl/checkpoints/<critic>.pt
kaggle kernels status yigitkayali/arena-ppo
kaggle kernels output yigitkayali/arena-ppo -p kaggle/arena/out
```

- `push_ppo.sh` ships the two checkpoints into the code dataset (via
  `$ORBIT_SHIP_CKPTS`) and re-versions it, then pushes the kernel. The kernel
  **discovers** BC vs critic by inspecting checkpoint keys, so renaming a
  checkpoint never breaks it (set `BC_NAME`/`CRITIC_NAME` in `ppo/kaggle_run.py`
  only if you ship several).
- Run hyperparams (players 2/4, iters, episodes, tau, KL anneal, ...): `ARGS` in
  `ppo/kaggle_run.py`. Use a critic warm-started at the **same** player count
  (2P and 4P value functions differ — opponent-collapsed critic features).
- OOM on a 16GB T4 → lower `episodes` (per-turn on-device feature tensors scale
  with games × seats × turns; PPO collection is capped at 200 turns, eval/warm
  start skip records). `hold_keep`-style memory knobs don't apply here.

## Tuning
- Featurize args (batch size, strong-seat filter, limit for a smoke run):
  `ARGS` in `featurize/kaggle_run.py`.
- Train args (epochs, batch, hold-keep, holdout): `ARGS` in `train/kaggle_run.py`.
  On GPU `hold_keep=1.0` (keep all owned rows; the local 0.3 was a CPU-speed
  workaround).
- Code change in `prod_bc/`/`prod_rl/` → re-run `push_code.sh` (or `push_featurize.sh`).

## GPU type (T4 vs P100)
The current pytorch image needs **T4**, but `enable_gpu` defaults to P100. The
push scripts pass `--accelerator NvidiaTeslaT4` automatically **if** your kaggle
CLI supports it (newer versions; `pip install -U kaggle`). If your CLI lacks the
flag (e.g. 1.7.4.5), set the accelerator to **GPU T4 x2** once in each kernel's
UI session options — it persists across pushes (the API never changes it). The
first push runs on P100; switch to T4 in the UI and re-run. Override the type via
`ORBIT_ACCEL=...`.

## Notes
- The featurize kernel needs no replay JSONs or `archive/` — the shipped strength
  cache makes `strength_counts` a cache hit.
- `arena_bc_train --feat-dir` loads all feature shards into RAM; if it OOMs on the
  full corpus, set a `--limit` in featurize or chunk the train load.
