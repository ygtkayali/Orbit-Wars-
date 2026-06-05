# Implementation Report — Static-League Adaptive Curriculum (RL league Step 2 "restore contrast")

Status: implemented + verified · Scope: `rl/` · potential.py untouched · ent_coef untouched

## Summary of change
Replaced the single hardcoded `scripted=main_agent` opponent slot with a graded
**Static League** of frozen heuristics `{400, 600, 800}`, driven by an **adaptive
win-rate-gated curriculum**. The league starts concentrated on `heuristic_400`
(weakest, ~barely attacks) and unlocks the next tier only once the learner's
windowed win-rate vs the current frontier clears a gate — holding the learner in the
~0.3–0.7 contrast band that the contrast-free pool (symmetric mirror + co-moving
anchors + 1 uniformly-lost scripted game) failed to provide. mirror/anchor are kept
at reduced weight. `main_agent`(=1000) and 1100 are held out for now; `new_agent`
stays the untouched eval benchmark.

This targets the *contrast* failure the reviewer analysis identified (the policy
gradient was outcome-noise rescaled to unit magnitude), **not** the shaping —
`test_shaped_invariance` proves shaping injects zero policy-gradient signal, so the
fix had to be opponent-side.

## Files touched
- **`rl/opponents.py`** — added `static_opponent(tier)` (re-execs `Static League/
  heuristic_<tier>.py` into a fresh namespace per game → no module-global leak);
  added `StaticCurriculum` (tier unlock state, frontier-heavy decaying weight split,
  windowed promotion gate); generalized `OpponentPool` to flat `label→weight` with
  `sample()` returning `(mechanism, handle, bucket)`. Dropped `scripted_names`.
  Rewrote the module docstring to the contrast framing.
- **`rl/rollout.py`** — `collect_league` unpacks the new 3-tuple and buckets diags
  dynamically (per-tier `static_<t>` win-rates) via `defaultdict`; `_merge_league_diags`
  now unions buckets across workers instead of a fixed `(mirror,anchor,scripted)`
  tuple; parallel worker args drop `scripted_names`.
- **`rl/train_league.py`** — threaded `StaticCurriculum` through `train_league` /
  `_league_iter` (resolve `pool.weights` pre-collect, `update()` post-collect, log
  promotions + frontier win-rate + unlocked count); CLI: `--w-scripted` →
  `--w-static`, added `--static-tiers/--promote-at/--curric-window/--curric-min-games`,
  reduced mirror/anchor defaults (0.5/0.3 → 0.3/0.2, static 0.5). Corrected the
  misleading "shaping gives anti-flood teeth" docstring the analysis flagged.
- **`rl/tests/test_static_opponent.py`** (new) — pins the correctness gate
  (per-game module isolation), real-obs run, pool label resolution, curriculum
  weights + promotion gating.

## Why those files changed
Touch boundary set by the clarified packet: opponent definition (`opponents.py`),
collection/diagnostics (`rollout.py`), and the driver/CLI (`train_league.py`).
Per-tier win-rate had to flow through both the serial and the spawn-parallel diag
merge for the curriculum to gate on it.

## Checks run
- `rl/tests/test_static_opponent.py` — PASS (isolation, run, pool, curriculum).
- `rl/tests/test_opponent_equivalence.py` — PASS (main_agent adapter unbroken).
- `rl/tests/test_shaped_invariance.py` — PASS (GAE wiring unbroken).
- Runtime smoke: `collect_league` + `collect_league_parallel` (workers=2, spawn) with
  a static-heavy pool → per-tier buckets present, `curriculum.update` consumes diag,
  240/240 samples. PASS.
- `python -m rl.train_league --help` — CLI parses with new args. PASS.
- Note: `pytest` is shadowed by the `rtk` proxy in this shell ("No tests collected");
  tests were run via `python -m rl.tests.<name>`. CI/`pytest` invocation unverified
  here.

## Assumptions introduced (reversible defaults, delegated by the packet)
- **Promotion gate**: `promote_at=0.6`, `window=4` iters, `min_games=20` terminated
  frontier games. All CLI-overridable.
- **Lower tiers decay (not hand-off)**: mastered tiers stay in the mix at geometric
  decay (`frontier_share=0.7`, `decay=0.5`) to preserve contrast / guard forgetting.
- **Pool split**: mirror 0.3 / anchor 0.2 / static 0.5.
- **Loader re-execs per game** (vs reset-globals): simpler and provably clean;
  cost is negligible (only the heuristic body re-runs; imports hit `sys.modules`).
- **`static_opponent` calls `agent(obs)`** — valid for 400/600/800. heuristic_1100
  uses `agent(obs, config=None)`; if 1100 is added later the loader needs the 2-arg
  call.
- Rewrote two docstrings (opponents.py, train_league.py) to the contrast framing the
  analysis requested (the only deviation beyond pure wiring; low-risk, same files).

## Unresolved issues / follow-up
- **Deferred (out of this change, per decision)**: entropy-coef cut (reviewer Step 1),
  per-launch r_env cost (Step 3), 1000/1100 tiers, held-out eval harness.
- **Diagnostics gap (reviewer Step 4)**: pre-normalization adv_std and
  corr(advantage, launch_count) are not yet reported — worth adding before trusting a
  run, since EV is a red herring here.
- **Memory note** `project-rl-league-first-run.md` headline hypothesis (Φ lacks
  anti-flood teeth) is refuted by the analysis; recommend a review-sync to correct it.
- No full training run executed (compute-bound; not in scope). First real signal to
  watch: win-rate vs `static_400` climbing off 0 and the first PROMOTE line.

## Review/sync signals (not note actions)
- Correct/replace `project-rl-league-first-run.md` (refuted mechanism).
- The `train_league` docstring + this report now carry the contrast framing; the
  RL_ROADMAP league section still describes the old fixed-weight pool.
