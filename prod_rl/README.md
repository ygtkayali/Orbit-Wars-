# prod_rl — per-planet full-NN PPO (self-play), warm-started from BC

The policy is a **full engine-legal per-planet network** (`ArenaPerPlanetBC`,
from `prod_bc`): each owned planet emits its own move from a folded
`{HOLD | targets}` categorical + a conditional amount head. No reranking, no
production_high in the loop. It is warm-started from the BC clone of top
competition players (`prod_bc/checkpoints/arena_bc_final_boss.pt`) and refined by
**self-play PPO only** — mirror + a snapshot league, no static benchmarks.

At init, sampling the policy IS the validated BC clone, so the warm-started
policy *is* the parity baseline (no zero-init trick needed). The covariate-shift
guard is an annealed **KL to the frozen BC₀** (the warm-start analog of the
residual stack's KL-to-script). Reward/critic/GAE are the validated shaped
recipe unchanged: Φ0 PBRS shaped reward ⇔ shaped-value critic (`pp_critic.pt`)
⇔ shaped GAE, real engine ±1 terminal anchor, truncation bootstrapped.

Why the switch: re-ranking production_high is a measured dead end (~28% imitation
ceiling — its validity screen caps pickable moves; see memory
`bc-rerank-coverage-ceiling`), which is why the residual PPO stalled at parity.
A full engine-legal policy is required. The residual reranking stack was removed
in the final cleanup (recoverable from git history); its Φ0 potential,
shaped-critic trainer, GAE, and `_pad_critic_rows`/`episode_gae` live on in the
per-planet stack.

## Per-planet stack (current)

| File | Role | Gate |
| --- | --- | --- |
| `pp_driver.py` | batched per-planet decode → engine launch tensors (kaggle-free twin of `prod_bc.arena_bc_harness.decode`; aims via the planner's `_aim`) | `tests/test_pp_driver.py`: choice/amount parity vs per-planet reference, log-prob recompute exact, move legality, greedy determinism |
| `pp_rollout.py` | self-play (`collect_pp_selfplay`) + mirror/snapshot league (`collect_pp_league`) → per-lane `PPEpisode` (Φ0 shaped reward + terminal ±1 + bootstrap) | smoke: rewards finite, truncation bootstraps |
| `pp_critic_warmstart.py` | BC self-play to terminal → MC shaped returns (telescope to the validated level target) → fit `ShapedCritic` | held-out EV ≥ 0.6 (smoke 0.836) |
| `train_pp_ppo.py` | per-planet PPO: clip + annealed KL(π‖BC₀) + entropy; shaped GAE; mirror+snapshot `SnapshotPool` | recompute exact (2.9e-6), KL=0 at init, init eval vs BC₀ = 0.500 (parity) |
| `pp_eval.py` | paired greedy win-rate vs frozen BC₀ + best snapshot (no static opponents) | — |

```bash
# 1. warm-start the critic on BC self-play (Kaggle GPU for the real run)
python -m prod_rl.pp_critic_warmstart --games 256 --players 2 \
    --out prod_rl/checkpoints/pp_critic.pt
# 2. self-play PPO from the BC clone
python -m prod_rl.train_pp_ppo --bc prod_bc/checkpoints/arena_bc_final_boss.pt \
    --critic prod_rl/checkpoints/pp_critic.pt --players 2 --tau 0.7
# driver gates
python -m prod_rl.tests.test_pp_driver
```

Load the BC checkpoint by its metadata (`final_boss` is `relational/256/hm96`, not
the model defaults): `ArenaPerPlanetBC(ck["hidden"], arch=ck["arch"], hm=ck["hm"],
n_layers=ck["n_layers"], n_heads=ck["n_heads"])`. The user runs the long
collection/PPO/eval jobs (CPU is too slow for greedy games-to-terminal; scale on
Kaggle GPU at large batch); never run benchmarks concurrently.

## Push-past-the-BC-plateau validation (2p, one change at a time)

Three RL-methodology changes, each **independent and default-OFF**, validated
ONE AT A TIME against a fresh baseline run on the same eval seeds. `--eval-seeds 25`
== the required **50-game** eval vs prod_high (2p eval plays both seats). Always
`push_code` before the Kaggle run; require the critic's held-out `ev_test ≥ 0.6`.

```bash
# STEP 0 — re-warmstart the critic (current pp_critic.pt is stale at ev 0.14)
python -m prod_rl.pp_critic_warmstart --games 256 --players 2 \
    --out prod_rl/checkpoints/pp_critic.pt          # require ev_test >= 0.6

# RUN B — baseline, all three OFF (the reference curve every change is read against)
python -m prod_rl.train_pp_ppo --bc prod_bc/checkpoints/arena_bc_final_boss.pt \
    --critic prod_rl/checkpoints/pp_critic.pt --players 2 --tau 0.7 \
    --iters 80 --eval-seeds 25 --out prod_rl/checkpoints/runB

# RUN 1 — rolling-teacher KL anchor only
python -m prod_rl.train_pp_ppo --bc prod_bc/checkpoints/arena_bc_final_boss.pt \
    --critic prod_rl/checkpoints/pp_critic.pt --players 2 --tau 0.7 \
    --iters 80 --eval-seeds 25 --out prod_rl/checkpoints/run1 \
    --teacher-update-every 5 --teacher-warmup 10

# RUN 2 — GAMMA 0.999 only. NB: the critic's MC targets are gamma-dependent, so the
#         critic MUST be re-warmstarted at the same gamma (PP_GAMMA on BOTH commands).
PP_GAMMA=0.999 python -m prod_rl.pp_critic_warmstart --games 256 --players 2 \
    --out prod_rl/checkpoints/pp_critic_g999.pt     # require ev_test >= 0.6
PP_GAMMA=0.999 python -m prod_rl.train_pp_ppo --bc prod_bc/checkpoints/arena_bc_final_boss.pt \
    --critic prod_rl/checkpoints/pp_critic_g999.pt --players 2 --tau 0.7 \
    --iters 80 --eval-seeds 25 --out prod_rl/checkpoints/run2

# RUN 3 — non-PBRS capture/production shaping only (annealed to 0 by iter 20).
#         The shaping reward is NOT in the critic's target, so EV looks worse during
#         the shaped phase (expected: the under-prediction IS the exploration push);
#         it recovers as shape_coef -> 0. Uses the gamma=0.997 critic.
python -m prod_rl.train_pp_ppo --bc prod_bc/checkpoints/arena_bc_final_boss.pt \
    --critic prod_rl/checkpoints/pp_critic.pt --players 2 --tau 0.7 \
    --iters 80 --eval-seeds 25 --out prod_rl/checkpoints/run3 \
    --shape-coef 0.3 --shape-anneal-iters 20
```

Read each run's `EVAL vs prod_high wr` against RUN B; keep a change only if it lifts
the best-vs-prod_high above baseline. Order 1 → 2 → 3 (1+2 nearly free, 3 the real
build). 4p is a separate track (zero-shot `--players 4` eval on the winner first).

---

# ARCHIVED — residual-reranking RL on production_high (removed; see git history)

The sections below describe the prior **residual reranking** design, since removed.
The `arena/` batched substrate (engine, view, planner, features, rewards, critic)
described under *Arena* remains live and is shared by the per-planet stack.

## Phases and gates

- **Phase 0 — wiring + parity (this skeleton).** `score_adjust` hook in
  `production_high/main.py` (`plan_lite_waves` → `run_turn` →
  `ProducerLiteRuntime`). Gate: with a zero-residual callback, full-game
  replays are byte-identical to the unhooked agent (`tests/test_parity.py`).
- **Phase 1 — env integration. DONE.** `select_fn` hook in
  `_greedy_select` (policy picks the wave or stops; its stop logit owns
  `roi_threshold`), `driver.py` (sampling + per-turn TurnRecords +
  differentiable `turn_log_prob` recompute), `env.py` `play_episode`.
  Gates passed (`tests/test_phase1.py`): zero-init greedy decode ≡ plain
  agent move-for-move (2 seeds × 60 turns), log-prob recompute exact on
  sampled rollouts, gradient flows, greedy decode deterministic;
  ~24 turns/s single-threaded. Moves are engine-legal by construction
  (policy only re-ranks pre-screened candidates).
- **Phase 2 — critic warm start. DONE.** Φ0 potential (`potential.py`),
  DeepSets `ShapedCritic` (`critic.py`), self-play collection
  (`collect_value.py`, spawn workers; Kaggle GPU pipeline in
  `kaggle/prodrl/`), warm-start trainer (`train_critic.py`, archived recipe:
  game-grouped split, AdamW wd 1e-2, early-stop on held-out EV).
  Gate PASSED on 384 games / 60,602 rows: **test_EV 0.871** (target ≥ 0.6),
  residual bins flat (|mean resid| ≤ 0.047, mild symmetric tail shrinkage).
  Checkpoint: `checkpoints/critic_shaped.pt` (+ dataset
  `checkpoints/selfplay.pt`).
- **Phase 3 — PPO. BUILT, training in progress.** `train_ppo.py`: clip 0.2 +
  annealed KL(π‖π_script) (covariate-shift guard) + entropy bonus at
  τ=PPO_TEMPERATURE; shaped GAE consistent with the shaped critic; composite
  turn-actions (iteration log-probs sum, one advantage per turn).
  Opponents (`opponents.py`): frozen π₀ + learner-snapshot FIFO ONLY —
  main_agent dropped (fork of prod_high, too correlated), new_agent is an
  eval-only canary. Eval (`eval_heldout.py`): paired-seed argmax vs frozen
  π₀ (gate ≥55%) + new_agent no-regression canary + held-out seed range
  900k+. Checkpoints: `ppo_latest.pt` / `ppo_best.pt`, log `ppo_log.jsonl`.
- **Phase 4 — optional heads, one at a time.** Fleet-size fraction
  ({0.5, 0.75, 1.0}×safe_drain), regroup accept/reject, per-turn config knobs.
  Each behind its own parity-at-zero init and its own benchmark.

## Layout

- `constants.py` — tuning knobs per phase.
- `features.py` — hook tensors → per-candidate feature matrix `[C, F]`.
- `policy.py` — `zero_adjust` (Phase-0 parity callback) and `ResidualScorer`
  (zero-init residual MLP + masked-pool stop head, bias-init = roi_threshold).
- `driver.py` — `ResidualPolicyDriver` (hook bridge, sampling, TurnRecords)
  and `turn_log_prob` (differentiable recompute for PPO).
- `loader.py` — production_high by-path loader + guarded kaggle import.
- `env.py` — `play_episode` rollout (controlled seat hooked, raw-agent opponent).
- `tests/test_parity.py` — Phase-0 gate; `tests/test_phase1.py` — Phase-1 gates.

## Phase-0 gate

```
python -m prod_rl.tests.test_parity        # or: pytest prod_rl/tests/test_parity.py
```

Steps a real `orbit_wars` game; each turn both a plain and a zero-hooked
runtime plan from the same observation and the moves must match exactly.

## Arena — batched engine + planner for fast rollouts (`prod_rl/arena/`)

A tensorized, ground-truth reimplementation of the interpreter + production_high
planner that advances B games as one program — the fast, kaggle-free,
deterministic replacement for the worker-pool rollout. Full spec/log in
`arena/V3_NOTES.md`. Status (2026-06-13):

- **V1 engine** (`engine.py`) — batched interpreter; 40/40 state-exact vs
  recorded games (`verify_engine.py`).
- **V2 view** (`movement_view.py`) — fresh-from-obs movement/garrison; exact vs
  single-game (`verify_movement.py`).
- **V3 planner** (`planner_batch.py`, `_planner_helpers.py`) — batched
  `plan_lite_waves`. CANONICAL gate `verify_planner.py --mode fresh`:
  **26930/26938 = 99.97% decision-exact** over 40 games (8 residual diffs are f32
  flow-recurrence knife-edges; `--mode recorded` reflects production_high's
  rolling-cache drift, not a planner bug — see V3_NOTES).
- **V4 rollout** — `rollout_batched.py` (self-play + league collectors →
  per-lane `Episode`s reusing the single-game dataclasses), `features_batched.py`
  (== `features.py`, `verify_features.py`), `driver_batched.py` (batched
  hooks + per-lane model/tau/greedy routing, parity-at-zero `verify_driver.py`),
  `rewards_batched.py` (Φ0/critic feats, `verify_critic.py`). PPO recompute exact
  (`verify_arena_ppo.py`). Train with `python -m prod_rl.train_ppo --arena`
  (single-process batched collection; eval still uses the kaggle canary).
  Speed: ~88–95 game-turns/s on 4 CPU threads (planner-bound; GPU-scalable).
