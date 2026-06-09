# Orbit Wars — Architecture Diagnosis & Plan to Raise the Score

> Produced by a multi-agent code audit (6 subsystem surveys → consolidated diagnosis → 3 competing
> designs → leverage-ranked judgment → adversarial critique), cross-checked against first-hand reads of
> the critical files. Every claim below cites `file:line`. Date: 2026-06-09.

---

## 0. Context — why this document exists

The current agent caps out for two **independent** reasons, matching the original complaint:

1. **The heuristic (`main_agent/`)** picks targets greedily with no real global control, and — more
   importantly — has **no working force-concentration mechanism**. On a game whose win metric is *"most
   total ships at turn 500"* and whose combat rule is *"same-owner ships arriving the same tick SUM;
   staggered waves get ground down one at a time against a garrison that regenerates"*, concentration is
   the single most valuable skill, and the heuristic structurally cannot do it. The "funnel" (which allies
   send, how many) is genuinely broken, and the code is coupled enough that changes ripple.
2. **The RL stack (`rl/`)** is ~90% built but has **never produced a usable checkpoint**. Its headline
   bug — *"greedy decoding never fires, only sampling works"* — is a precise, near-one-line calibration
   defect. The rest (BC covariate shift, PPO weak signal) are real but secondary, and the whole
   credit-assignment foundation (Φ_win, episode data) is **cold**.

The goal is a *much higher score*. The conclusion below is: **bank the large, near-certain heuristic gains
first; use the cheap RL STOP fix only as a probe; gate every speculative ML piece behind a measurable
improvement.** This is option (c) — a hybrid — but front-loaded on deterministic fixes because that is
where the certain leverage is.

---

## 1. Game facts that drive everything

- **Win metric**: most total ships (on planets + in fleets) at turn 500, or last player standing. The
  objective is *literally a ship count*. Idle ships are a direct deficit.
- **Combat** (turn order: expire → spawn → launch → production → movement → rotation/sweep → combat): at a
  contested planet, **same-owner ships arriving the same tick SUM**; the largest attacker fights the
  second-largest (difference survives), then the survivor hits the garrison. **Staggered waves are ground
  down one at a time** against a garrison that **regenerates by `production` between arrivals**. ⇒
  **concentration (same-tick mass) beats fragmentation** — this is the mechanical reason the heuristic's
  missing concentration is the #1 gameplay cap.
- **Fleet speed is concave in ship count**: `speed = 1 + 5·(ln n / ln 1000)^1.5`, capped at 6
  (`geometry.py:fleet_speed`). n=10→~1.67, n=100→~3.54, n=1000→6.0. Bigger fleets are *much* faster ⇒
  synchronizing disparate-distance sources means loading the distant ones heavier (this is exactly what the
  *dead* `_synchronized_allocation` does).
- Board 100×100, sun (50,50) r10, 20–40 planets (mirror-symmetric), production 1–5, orbiting planets
  av 0.025–0.05. Strong play closes in **~150–200 turns**; weak play drags to the **499 cap**.
- Pipeline (the clean boundary to preserve): `agent(obs) → plan_assignments(...) → [Intent] →
  intents_to_moves(...) → [[src, angle, ships]]`. Geometry/aim/collision/comet-orbit are deterministic and
  stay outside any policy.

---

## 2. DIAGNOSIS

### 2A. Heuristic root causes (`main_agent/`)

| # | Root cause | Evidence | Why it caps score |
|---|---|---|---|
| H1 | **No force-concentration mechanism in the dominant posture.** `select_front` is **observe-only** (docstring), its only effect is a noise-level **1.2× score nudge** (`OBJECTIVE_SCORE_MULT=1.2`) on a `score_target` that spans orders of magnitude, plus a relay that only runs in press/counter/finish (balanced only in late). In balanced/early/mid-balanced — *most of the game* — ships never mass at the chosen front. | `objective.py` docstring "OBSERVE-ONLY … does not drive any sends"; `constants.py:67`; `stages.py:434` posture gate | Loses the concentration-vs-fragmentation exchange the combat rules reward — the user's #1 complaint. |
| H2 | **`COOP_SYNC_TOL=0` makes the synchronized-strike code DEAD.** The same-tick wave builder `_synchronized_allocation` (correct!) is gated on `stage=="early" AND COOP_SYNC_TOL>0`, so it is *never reached*. All coops use the **staggered** path, which the code itself documents as ground-down-by-regen. | `constants.py:42 COOP_SYNC_TOL=0`; `strike_group.py:227`; `_synchronized_allocation` at `strike_group.py:152` | Multi-source captures arrive piecemeal and get ground down — the mechanically losing pattern. |
| H3 | **One-fire-per-source cap.** `_solo_pass` adds each source to `fired_sources` after a single launch and excludes it for the rest of the turn. A 200–300-ship backline planet that spends 80 contributes nothing more that turn; coop does **not** compensate (it only runs for targets solo already *failed*). | `assignments.py:110,116,190` | Rich planets strand surplus every turn; cross-turn concentration from one strong planet is impossible. Idle ships = direct ship-count deficit. |
| H4 | **Greedy targeting hard-capped at 2 candidates/source.** The "global best-pair" loop only ranges over each source's **top-2** `biased_score` targets (`TARGET_CHECK_LIMIT=2`), truncated *before* the global loop. Any target ranking 3rd+ for a source is invisible even if globally optimal. | `constants.py:78`; `assignments.py:102` then loop at `:113-124` | Systematically wrong assignment in the decisive mid/late window; high-ROI enemy production left uncaptured. |
| H5 | **`source_reserve` double-counts current ships → strands the fleet.** `future_required_garrison = p.ships + future_gap` (`tactical.py:92`), but `future_gap` is *already* net of current ships+production; `source_reserve` then reserves `max(0, req − already)`. A 50-ship planet with a 20-ship future gap reserves ~70 instead of ~20. | `tactical.py:91-94`; `sources.py:55-57` | A large fraction of the deployable fleet sits idle as phantom reserve — directly suppresses tempo and the turn-500 count. **(See critique in §4: there is a *second consumer* — do not fix line 92 alone.)** |
| H6 | **Broken funnel.** Receiver chosen by **pure nearest distance** (ignores deficit/value), send sized as a **flat `FUNNEL_SEND_FRAC=0.6` of surplus** (not the receiver's need), and a **dead `return intents`** after the real return signals an incomplete refactor. | `stages.py:382, 395`; `constants.py:58` | Reinforcements go to safe nearby planets while threatened valuable ones starve — the user's "funnel not working correctly." |
| H7 | **`ATTACK_ROI_FLOOR=8.0` is a self-described placeholder that freezes late offense.** `target_roi` has `useful_turns` in the numerator → it shrinks toward turn 500, so a fixed floor aborts *all* firing in the last ~150 turns. | `constants.py:82` (comment "PLACEHOLDER"); `assignments.py:131` | Agent passively hoards instead of converting an advantage to board control; games drag to the cap. |
| H8 | **`combat_readiness` is computed but never used** (`include_readiness=False` at every call site). Frontline planets within strike range empty themselves for distant missions. | `sources.py:54,60-61` | Predictable loss of frontline planets to reachable strikes. |
| H9 | **Stage/posture thresholds not adaptive + no hysteresis.** `game_stage` returns "late" only at turn≥350 (strong games end ~150–200), so the decisive 100–350 window runs "mid" logic; `combat_posture` can flip to "press" as early as turn 5 from a transient share spike. | `posture.py:67` (`EARLY_END=100,MID_END=350`); `advantage_metrics` | Wrong macro mode during the deciding window; oscillating posture destabilizes sourcing. |
| H10 | **Coupling / cross-game global state.** Module globals `_pending` (`agent.py:9`), `_objective/_challenger_*` (`objective.py:29-32`), `_last_posture` (`trace.py:5`) persist across games and reset only at `gs.turn==0`. Scoring is a 5-multiplier chain (`score_target → biased_score → target_roi`). | as cited | Cross-game contamination in reused Kaggle workers; high coupling makes every change risky. |
| H11 | **Amount/exec hazards.** Static early buffer can inflate `send` past available with no aim check (executor silently drops); coop dropped atomically if one member's aim fails (no solo fallback); executor coop drop-check uses *current* not *future* garrison; `committed(+=needed)` vs `exec_committed(+=send)` diverge. | `buffering.py:56-59`; `execution.py:80`; `assignments.py:186-187` | Valid captures silently wasted or under-fired — the "how many ships" half of the funnel is unreliable. |

### 2B. RL root causes (`rl/`)

| # | Root cause | Evidence | Why it caps score |
|---|---|---|---|
| R1 | **STOP-head collapse (the headline bug).** STOP is a **standalone Bernoulli** per step. BC trains it with **plain BCE** because `_STOP_POS_WEIGHT=1.0` on a stream **dominated by `stop=1`** (every turn ends with a terminal stop; every hold is a pure stop; holds ~70% even after 25% subsampling). The loss-minimizing bias makes **P(stop)>0.5 almost everywhere**. **Greedy** uses a hard `p_stop≥0.5` threshold → fires STOP on step 0 → *empty action every turn*. **Sampling** draws `rng.random()<p_stop` → even P=0.7 still launches 30% → the observed "fires very spread out, only sampling works." | `train_bc.py:1162-1170` (`_STOP_POS_WEIGHT=1.0`, plain BCE); `policy.py:243` (greedy threshold) vs `:244` (Bernoulli) | **The entire BC/RL policy is non-functional under deterministic eval.** Nothing downstream can matter until this is fixed. **Fix is near-free**: `--stop-pos-weight` in {0.2,0.35,0.5} *or* a negative `stop_bias` at decode (both already wired). |
| R2 | **BC covariate shift with no correction path.** Pure offline imitation; no DAgger (no queryable expert). **Target/amount heads are teacher-forced on the ground-truth source/target at train, but fed the policy's own (≈45% wrong) source at inference** — a conditioning distribution the heads never saw → cascading wrong-source→arbitrary-target→arbitrary-amount. Joint launch accuracy ≈0.43, source ≈0.55. | `train_bc.py:1419-1423` (uses `src_y`/`tgt_y` labels); `bc_baseline.py` | Deployed BC compounds errors across a turn and across turns. Caps any BC warm-start. |
| R3 | **BC discards whole multi-launch turns on any single failure.** `_record_to_example` returns `None` for the *entire* turn if any one launch fails inversion / lands on a comet / fails bucketing / fails confirm. Aggressive multi-source turns are the most likely to contain one failing launch. | `train_bc.py:_record_to_example` (multiple `return None` in the per-launch loop, ~`:668-712`) | The teacher signal is biased *away from* the concentration moves that win — before covariate shift even applies. |
| R4 | **PPO weak signal (the "re-ranking failed" story).** Symmetric mirror self-play + co-moving anchors → wins/losses ≈50/50 → **batch-normalized advantages ≈0** → the entropy bonus becomes the only gradient and diffuses the pointer heads (observed launch drift). `StaticCurriculum` fixes the contrast but is **off by default**; `train_ppo.py` has no curriculum. | `train_league.py:20-28`; `gae.py:normalize_advantages`; `_abort_watch` flags `ADV~0` as non-fatal | PPO has no learnable gradient in the symmetric regime — re-ranking cannot improve play. |
| R5 | **PPO warm-start frozen-stop dead zone.** At PPO start the BC stop head outputs P(stop)≫0.5 on OOD self-play states → sampling stops immediately → zero-launch turns → flat gradient. The `stop_bias` escape exists but **defaults to 0.0** and must be set *negative*. | `policy.py:241-244`; `train_league.py` `--stop-bias` default 0.0 | PPO can't escape the no-launch region from a BC init unless manually activated. |
| R6 | **Credit-assignment foundation is COLD & leaky.** No episodes downloaded, no `rl/offline/cache/`, no fitted `Φ_win`, no checkpoints. Gates (inversion hit-rate ≥85%, Φ_win AUC>0.6) **unrun**. The critic **omits edge features** (can't price reachability). `Φ0` over-counts production for planets that will be lost. `Φ0` is also an **input feature** to `Φ_win`, so "beats Φ0" is a weak gate. The downloader **defaults to a single agent** (`typeIIIfairy`), worsening data bias. | `fit_pwin.py:13,252-253`; `model.py:Critic.encode`; `aggregate.py` includes `projected__phi0`; `download_episodes.py:35-36` | Even with a working actor, value/reward are unvalidated and biased ⇒ high-variance, possibly non-converging RL. |
| R7 | **Representation ceiling.** ~0.2M-param MLP, **no cross-planet attention by default** (`planet_attn=False`); STOP head sees only 2 scalars + a mean-pool ctx insensitive to individual crises; 6 amount buckets with silent 2%-tolerance approximation. | `train_bc.py:BCPolicy`; `config.py:AMOUNT_BUCKETS` | Limited relational capacity for the combinatorial concentration problem; caps the BC+PPO ceiling. |

### 2C. The verification loop is currently BROKEN (hard prerequisite)

`main_agent/constants.py:4` and `state.py:4` import
`kaggle_environments.envs.orbit_wars.orbit_wars`, and `test_agent.py:181` calls `make("orbit_wars")`.
**Verified: `kaggle_environments` is NOT installed** in this environment and **not vendored** in the repo —
so `main_agent` won't import and `test_agent.py` can't run. **`orbit_wars` is a custom competition env;
stock PyPI `kaggle_environments` does not register it**, so `pip install kaggle_environments` alone will
*not* satisfy the import. Until the real env package is on the path, **every effort/score estimate is
unmeasurable**. (torch 2.x CPU and lightgbm 4.x *are* installed.)

---

## 3. RECOMMENDED PLAN (synthesis, sequenced by leverage-per-risk)

Principle: **bank certain deterministic gains first, gate every learned/structural addition behind a
measurable improvement on the (now-runnable) paired-seed harness, keep `new_agent` strictly held-out.**

### Phase 0 — Unblock verification *(hard prerequisite; 0.5–2 days, real risk)*
- **Resolve the provenance of the `orbit_wars` env** (competition fork of `kaggle_environments`, a vendored
  drop into `…/envs/orbit_wars/`, or a private package) and install it. This is **not** a 1-hour pip.
- **Gate**: `import main_agent.agent` succeeds **and** `python test_agent.py --baseline old_top_agent.py --n 10`
  runs end-to-end and prints win% + ship-delta; `rl/tests/` green; per-turn latency probe < 1 s on a
  40-planet map. **Do not estimate any later phase until this is green.**

### Phase 1 — Deterministic concentration & reserve fixes *(the bulk of the gain; ~1–2 weeks)*
Land each behind the existing `ORBIT_WARS_CONSTANT_OVERRIDES` hook and **A/B independently** (do not stack
unattributable changes). Treat the "quick wins" as small features *with regression tests*, not one-liners.

1. **Reserve double-count (H5) — highest single-change leverage, but TWO consumers.** `future_gap` is
   already net of current ships. Fix both: (a) `tactical.py:92` store the marginal gap, **and** (b) rewrite
   `is_critical` at `sources.py:82-83` from `req > src.ships + already` to `gap > already` — otherwise
   critical-source classification silently stops firing. Unit test: 50-ship/20-gap planet → reserve ≈ 20
   **and** a genuinely critical planet still classifies critical.
2. **Mid/late concentration mechanism (H1+H2) — promote into Phase 1 core, NOT deferred.** Flipping
   `COOP_SYNC_TOL` alone only touches *early* stage (`strike_group.py:227`) and does **not** address the
   rank-2 cap. Add a guarded `fund_target(target, ctx)` that assembles **same-tick waves via
   `_synchronized_allocation` across mid/late**, called from the global loop, with `_staggered_capture_ok`
   sizing as fallback (never drop a feasible capture). Cache `intercept_travel_turns`/aim per `(src,tgt)`
   per turn; hard wall-clock fallback to single-source fire.
3. **Multi-fire sourcing (H3) — 2–3 days, lands on the silent-drop hazard.** Replace the `fired_sources`
   cap with a per-source remaining-budget (`ships − exec_committed − reserve`). Requires **recomputing
   `available`/ROI keys inside the loop** (they're cached at candidate-build, `assignments.py:108`), a
   loop-iteration cap (termination), and asserting `committed`/`exec_committed` bounds every iteration.
4. **Need-weighted funnel (H6).** `pick_receiver` ranks by `deficit·value/eta` (not nearest); size send to
   residual need (not flat 0.6); delete the dead `return intents` at `stages.py:395`.
5. **Phase-aware ROI floor (H7).** Replace the fixed `ATTACK_ROI_FLOOR=8.0` with a fraction of *this turn's*
   best ROI (or scale by `useful_turns/turns_remaining`).
6. **Widen candidate set (H4).** `TARGET_CHECK_LIMIT` → 4–6 (watch latency — see gate).
7. **Enforce `combat_readiness` (H8)** for frontline planets so they retain a strike-sized garrison
   (pairs with fix #1 to prevent over-deploy).
8. **Per-game reset (H10).** Wire the existing `reset_objective_state()/reset_combat_posture_state()/
   reset_trace_state()` + a `_pending` reset into the live `agent()` path at `gs.turn==0` (verify it's in
   `agent.py`, not just `test_agent.py`).

**Gate (per fix):** paired-seed both-sides `test_agent.py --baseline old_top_agent.py` **and** held-out
`eval_heldout` vs `new_agent` (never tuned against) show a **non-regressing Wilson-CI lower bound** and a
rising point estimate. **Primary metric = ship-delta at turns 100/200/350** (lower variance than win% —
win% half-width is ±13–14pp at n=50, too wide for small per-fix gains); win% secondary; also track
stall-rate (games hitting 499). **Run the p99 latency probe after *every* fix.** Keep only fixes that pass.

### Phase 1b — RL STOP probe *(in parallel, ~1–2 days, NON-shipping, decision-information only)*
- Retrain BC with `--stop-pos-weight` ∈ {0.2,0.35,0.5}; persist the per-step calibrated greedy threshold
  from the existing `_best_stop_threshold` diagnostics. Needs a small `download_episodes.py` pull with
  **`--no-player-name-filter` / multiple `--player-name`** for diversity.
- **Gate / decision (broadened per critique):** report greedy **launches/turn > 0**, **stop-recall > ~0.5**,
  **and inference-time (non-teacher-forced) source top-1 accuracy.** A policy that *fires but cascades*
  (wrong source → arbitrary target) will look "alive" yet play badly — so **do not kill the RL track on
  win-rate alone.** Only deprioritize RL if the STOP head is calibrated *and* the source cascade is the wall.

### Phase 2 — *(conditional)* deepen concentration only if Phase-1 A/B shows residual fragmentation
Scoped edits, **not** a full `assignments.py` rewrite: extend the wave-builder, tune
`COOP_SYNC_TOL`/budget/floor constants via `tune_constants.py` (throughput-bound). Gate on
accumulated-advantage + stall-rate beating Phase 1 with non-overlapping CI, p99 latency < 1 s, and trace
evidence of multi-source same-tick arrivals *without* undefended-frontline losses.

### Phase 3 — *(conditional, downside-free)* learned Φ=P(win) plan-ranker
Only if the value model is genuinely predictive. Download a **diverse** replay set; run
`invert.hit_rate_report` (≥85% conflict-phase gate) to validate labels; `fit_pwin` **with `projected__phi0`
dropped** from `aggregate.position_features` (de-leak the AUC gate). Build `main_agent/planning/rank.py`:
generate K=4–6 candidate Intent sets via a macro-knob sweep, project each cheap next-state with
`capture_option`/`race_adjusted_garrison`, score with the lightgbm Φ, argmax with a **margin-fallback to the
default plan** (so a weak Φ can never override a good heuristic plan — zero deployed downside).
- **Hard GO/NO-GO:** `fit_pwin` held-out **conflict-phase weighted AUC > 0.6 AND beats Φ0 with Φ0 excluded.**
  If it fails, **ship Phase 1 (+2) and stop.** Caveat: even at AUC>0.6 the 1-ply projection (no opponent
  move, Φ0 over-counts losable planets) is an optimistic surrogate — the gate is necessary, not sufficient;
  validate end-to-end on held-out seeds, not on the projection.

### Separate, conditional research track — full PPO (option b)
**Do not fund up front.** Justified only if the broadened Phase-1b probe shows an un-collapsed greedy BC
already plays surprisingly competently. If pursued: fix BC honesty first (scheduled sampling to remove the
train/inference conditioning mismatch R2; stop the whole-turn discard R3; DAgger-from-forward-sim-oracle —
relabel the policy's *own* drifted states with the deterministic `capture_option` feasibility oracle, which
is **not** the held-out heuristic), add edge features to the critic (R6), then activate `StaticCurriculum`
+ negative-annealed `stop_bias` (R4/R5) on validated `Φ_win`+GAE. Author's own estimate: ~40–50% chance PPO
yields no net gain over a good BC+DAgger checkpoint given symmetric-map signal + 4-core throughput. Treat as
upside, not a dependency. Define a rollouts/hour budget and an `ADV≈0` stopping rule before starting.

---

## 4. Why this ordering (and honest caveats)

- **Heuristic fixes are near-certain and cheap; RL is speculative and cold.** Every heuristic bug above is
  verified line-for-line and is a *direct* loss on the literal ship-count metric. The RL stack's best honest
  outcome is "competitive with" the heuristic after weeks of CPU-bound PPO — except the STOP fix, which is
  free and worth doing as a probe regardless.
- **Don't oversell the "one-liners."** Reserve has a second consumer (`is_critical`); multi-fire needs
  candidate-refresh + termination guard; the `COOP_SYNC_TOL` flip only touches early-game. These are small
  features with regression tests, not constant flips.
- **The heuristic has a ceiling.** Even a perfect global allocator over hand-tuned `biased_score` weights
  (never validated against win outcomes) won't out-think a learned policy that discovers non-obvious
  tempo/sacrifice play. That ceiling is exactly what the (conditional) PPO track buys — at high cost/risk.
- **Throughput is the binding constraint** for anything RL; the dev box is a 4-core laptop. This is the
  reason RL is gated/parallel, not primary.

---

## 5. Verification methodology (applies to all phases)

- **Primary metric: paired-seed ship-delta at turns 100/200/350** (low variance); win% secondary with a
  defined n large enough for <8pp CI half-width; stall-rate (games→499) tracked.
- **Tuning opponents: `old_top_agent.py` + Static League tiers.** **`new_agent.py` is the untouched judge**
  (`eval_heldout.py:10` warns that training against it contaminates the metric). Never tune against it.
- **Latency: p99 < 1 s/turn on 40-planet maps after every change** (`test_throughput`/throughput probe).
- **Determinism + masks** stay green (`rl/tests/test_determinism.py`, mask round-trip).
- **Submission**: regenerate `submission.py` via `tools/create_submission.py`; smoke-test one full game under
  the 1 s/turn cap; Φ-ranker (if shipped) is lightgbm/torch-free-importable with a pure-heuristic fallback
  on any exception.

---

## 6. Reusable assets (build on these; they are correct)

- `geometry.py`: `fleet_speed`, `intercept_travel_turns`, `aim_angle` (collision/sun/comet/orbit-safe) —
  deterministic, stay outside any policy; reuse verbatim and as RL features.
- `strike_group.py`: `_synchronized_allocation` (same-tick wave load-balancer — **correct but dead**, the
  centerpiece to re-enable) and `_staggered_capture_ok` (faithful wave-combat sim with regen).
- `capture.py`: `capture_option`, `capture_need`, `race_adjusted_garrison` — the right "how many ships"
  primitives for the rebuilt funnel and for reward/projection.
- `tactical.py` + `analysis.py` + `sources.py`: `TacticalView` single-pass perception (also the RL obs set)
  — *after* fixing the `future_required_garrison` double-count.
- `pending.py` `PendingFleets` + `planning/types.py` `AssignmentContext` (committed/exec_committed split) —
  sound infra; just needs an explicit per-game reset.
- `rl/offline/invert.py` `first_hit_planet` + hit-rate gate; `rl/offline/fit_pwin.py` + `aggregate.py`
  `position_features` + `rl/potential.py` `Potential`; `rl/gae.py` `compute_gae` — the credit backbone
  (cold; download + de-leak Φ0 before trusting the gate).
- `rl/policy.py` `score_steps` (consistent collection/update log-prob) + `stop_bias`; `rl/opponents.py`
  `StaticCurriculum`; `rl/eval_heldout.py` paired-seed Wilson-CI harness; `rl/rollout.py` `rollout_stats`.
- `tools/download_episodes.py` (the only way to populate BC/Φ_win data; **pass multiple players** — the
  `typeIIIfairy`-only default biases the set; mind the date-mismatched output folder).

---

## 7. Immediate next actions

1. Resolve `orbit_wars` env provenance and install it; confirm import + `test_agent.py --n 10` (Phase 0 gate).
2. In parallel, kick off `download_episodes.py --no-player-name-filter` and the BC `--stop-pos-weight 0.35`
   probe (Phase 1b).
3. Land the reserve fix (**both consumers**) + dead-code deletion + phase-aware ROI floor behind overrides;
   A/B with ship-delta as primary. Then multi-fire, need-weighted funnel, and the mid/late sync wave-builder.
