# Orbit Wars — Kaggle Simulation Competition Agent

Agents for the **Orbit Wars** Kaggle simulation competition (planets orbit a star, produce ships, and you win by capturing the map — played 1v1 and as a 4-player FFA).

**Final result: rank 165 / top 4%.**

The final leaderboard submissions were pure-ML agents produced by this pipeline:

- **`submission_curated124`** — a single per-planet PPO policy (`models/pp_ppo_curated124_slim.pt`).
- **`submission_dual_64_4p`** — a dual bundle that routes by player count: a 1v1 model (`models/curated64_submit.pt`) and a 4-player FFA model (`models/curated4p_submit.pt`).

Both are behavior-cloning (BC) clones of top competition players, refined by self-play PPO.

---

## The three generations of the agent

The project went through three distinct agent generations, all of which are preserved here:

### 1. Hand-built heuristic planners (`main_agent/`, `production_high/`)

- **`main_agent/`** — the main heuristic agent: a flow-simulation planner (`flow_sim.py` forward-simulates fleets/production and scores competitive net flow) with posture regimes, relay/funnel logistics, exposure-aware drains, and synchronized strike waves. Entry point `main.py`; bundled into a single-file Kaggle submission by `tools/create_submission.py` (output: `submission.py`).
- **`production_high/`** — a stronger, independently-designed flow/ROI planner ported from a top public agent lineage; later reused as the *scaffold* for RL (its planner is the thing the batched arena reimplements exactly).
- **`static_league/`** — frozen heuristic opponents of graded strength (400 → 1100 Elo-ish tiers) used as a benchmark ladder.
- **`new_agent.py` / `old_top_agent.py`** — reference opponents; `new_agent.py` is the honest benchmark the heuristics were tuned against (final `main_agent` ≈ 82% win rate vs it).

### 2. Behavior cloning of top players (`prod_bc/`)

Daily scrapes of top-player episodes (via `tools/download_episodes.py`) are distilled into a **per-planet policy**: for every owned planet the network outputs a folded `{HOLD | target}` categorical plus a conditional send-amount head, over engine-legal candidate edges. Key design points, each the result of a measured failure:

- **Folded launch head + sampling decode** — a separate launch/no-launch gate either froze closed-loop (covariate shift: P(hold) → 1 on off-distribution states) or flooded; folding HOLD into the target categorical and *sampling* (not argmax) at decode temperature ~0.7 fixed both.
- **Strength weighting** — per-day leaderboard strength tables (`build_strength.py`) weight examples toward strong players; daily rebuilds matter because competitors resubmit daily.
- **The 0.64 top-1 ceiling is aleatoric** — players *agree on the kind of move, disagree on the exact target* (top-3 = 0.88). Training on one coherent player beats an equal-size mixture by +0.32 top-1; "curated" checkpoints come from curating who is cloned.
- **Columnar streaming data** — uint8-edge memmap stores (`arena_columnar.py`) so multi-day corpora train on Kaggle GPUs without RAM blowups.

Pipeline commands: [`prod_bc/README.md`](prod_bc/README.md). The best pure-BC checkpoint is kept as `models/arena_bc_final_boss.pt`.

### 3. Self-play PPO on top of BC (`prod_rl/`)

The BC clone is warm-started into PPO and refined by **self-play only** (mirror games + a snapshot league), with:

- **A batched, tensorized game engine** (`prod_rl/arena/engine.py`) — a ground-truth reimplementation of the competition interpreter that advances hundreds of games as one tensor program. Verified 40/40 state-exact vs recorded games; the batched planner is 99.97% decision-exact vs `production_high`. This is what made GPU-scale rollouts possible.
- **Shaped credit assignment** — potential-based reward shaping (Φ = ship-share potential) with a matched shaped-value critic and GAE, anchored by the real ±1 terminal.
- **KL-to-frozen-BC anchor** — the covariate-shift guard: the policy may drift from the clone only as fast as the annealed KL budget allows.
- **Maximin model selection** — checkpoints are selected on the *minimum* of win rates against a panel (frozen BC, strong heuristic, snapshots), after single-opponent selection was shown to reward exploiting the eval opponent rather than getting stronger.
- **Exploiter training** (`train_pp_exploiter.py`) — best-response agents against a frozen main policy measure (and then patch) its robustness.

Training commands and gates: [`prod_rl/README.md`](prod_rl/README.md). GPU training runs on Kaggle kernels: [`kaggle/arena/README.md`](kaggle/arena/README.md).

---

## Repository map

| Path | What it is |
| --- | --- |
| `main.py` | Kaggle entry point for the heuristic `main_agent` |
| `main_agent/` | Heuristic flow-sim planner (generation 1) |
| `production_high/` | Strong reference heuristic planner (RL scaffold) |
| `new_agent.py`, `old_top_agent.py`, `league_agent.py`, `bc_test_agent.py` | Benchmark / opponent agent files for the harness |
| `static_league/` | Graded frozen heuristic opponents |
| `prod_bc/` | Behavior-cloning pipeline: extract → featurize → train → submission runtime |
| `prod_rl/` | Self-play PPO stack + batched arena engine + verification suite |
| `rl/` | Shared base library (game state, geometry, episode parsing, featurization) used by `prod_bc`/`prod_rl`; also holds the first-generation RL experiments |
| `models/` | Final kept model weights (the two leaderboard submissions + BC base) |
| `kaggle/` | Kaggle GPU pipeline: dataset push + featurize/train/PPO/exploiter kernels |
| `tools/` | Submission builders, episode downloader, tuning/plotting utilities |
| `test_agent.py` | Local benchmark harness (paired-seed suites, 2p and 4p) |
| `analyze_agent.py`, `analyze_replay.py`, `view_game.py`, `episode_parser.py` | Replay forensics and visualization |
| `submission.py` | Generated single-file bundle of `main_agent` (heuristic submission) |

---

## How to use

### Setup

Python ≥ 3.10 with `torch`, `numpy`, and `kaggle_environments` (the competition runtime). The Kaggle CLI (`pip install kaggle`) is needed only for the GPU-training pipeline. Optional: compile the native geometry kernel with `cc -O2 -shared -fPIC -o main_agent/_geomkernel_native.so main_agent/_geomkernel.c` (pure-Python fallback is automatic).

### Run a benchmark locally

```bash
# heuristic main_agent vs the default baseline, 25 paired seeds x both sides
python test_agent.py

# any agent file vs any baseline
python test_agent.py --agent bc_test_agent.py --baseline new_agent.py --n 25

# 4-player FFA suite (MAIN is rotated through all seats)
python test_agent.py --players 4
```

Never run two benchmarks concurrently — contention corrupts the timing-sensitive results.

### Watch / analyze games

```bash
python view_game.py            # render a game
python analyze_replay.py       # replay forensics
python tools/watch_bc_game.py  # watch the BC/PPO agent play
```

### Build a Kaggle submission

```bash
# heuristic: single-file bundle of main_agent -> submission.py
python tools/create_submission.py

# single ML model (BC or PPO checkpoint) -> zip
python tools/create_bc_submission.py models/pp_ppo_curated124_slim.pt -o submission_124.zip

# dual bundle routing 1v1 / FFA by player count -> zip
python tools/create_dual_submission.py \
    --p2 models/curated64_submit.pt --p4 models/curated4p_submit.pt \
    -o submission_dual.zip
```

### Retrain

1. **Data**: `python tools/download_episodes.py` to scrape episodes, then follow [`prod_bc/README.md`](prod_bc/README.md) (strength → extract → featurize → train). Featurize/train run on Kaggle GPUs via the push scripts in `kaggle/arena/`.
2. **BC**: `prod_bc/arena_bc_train.py` locally (small runs) or `./kaggle/arena/push_train.sh <days>` on GPU.
3. **PPO**: warm-start the critic (`prod_rl/pp_critic_warmstart.py`), then `prod_rl/train_pp_ppo.py`; on GPU `./kaggle/arena/push_ppo.sh`. Verification gates (engine exactness, log-prob recompute, parity-at-init) live in `prod_rl/arena/verify_*.py` and `prod_rl/tests/`.

---

## Lessons learned (measured, not vibes)

1. **Opponent diversity is the one thing you can't proxy.** Every clever substitute — value-function compasses, BC-likelihood scoring, z-conditioned style rewards, a BC opponent in the pool — failed for the same root reason: without genuinely different opponents, self-play converges to something that beats itself. Fixed-reference evals inherit the reference's exploitability.
2. **Model selection is where RL runs are won or lost.** A checkpoint that looked best against one eval opponent lost 100 Elo on the ladder. Maximin selection over a panel fixed the compass.
3. **Behavior cloning fails at decode time, not train time.** Closed-loop freeze came from gate conservatism + covariate shift, not model capacity; sampling decode with temperature and a folded launch head mattered more than any architecture change.
4. **Imitation targets are mixtures.** The top-1 accuracy ceiling was aleatoric (players disagree on targets, not move types). Curating *who* you clone beats scaling data.
5. **An exact batched engine pays for everything downstream.** Reimplementing the interpreter as a verified tensor program (40/40 state-exact) turned CPU-bound rollouts into GPU-scale self-play, and its verification suite caught every regression.
6. **Change one thing at a time and benchmark it.** The repo's history is a graveyard of plausible ideas that measured negative; the ones that shipped all went through paired-seed A/B against a fixed baseline.
