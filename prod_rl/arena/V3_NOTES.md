# V3 implementation notes — batched planner spec (read from source 2026-06-13)

Goal: `planner_batch.py` reproducing `plan_lite_waves` + payload→moves for B
games over `BatchedView`, gated on moves-parity vs `reference.pt`.
All f32, all slot conventions = obs order (view compaction).

## Pipeline order (main.py plan_lite_waves)
1. `source_mask = owned & alive & (ships >= min_ships_to_launch=4)`; early-empty.
2. `source_idx = _candidate_indices(obs.ships, source_mask, S_cap=12 (4P:6))`
   — `_stable_topk_indices` = argsort(values, desc, stable)[..., :k]; exists =
   gathered mask; values masked to -inf first (check _candidate_indices body
   ~planner_core L181-195: values where(mask, v, -inf), order, exists).
3. Shortlist: `attack_mask = (enemy|neutral) & alive & ~comet`;
   `proximity = min_distance_to_targets(cache, source_mask, attack_mask, max_k=K_eta)`
   (cross_dist[1:K+1] masked ±inf by alive_steps/src/tgt, amin over (k, src);
   nonfinite→0); pref = where(attack, -proximity, -inf);
   atk = _candidate_indices(pref, attack_mask, n_attack=12).
   Defensive R=4 (4P:2): `friendly_flip_targets`: owner_h = status.owner[...,1:];
   flips = owned & (owner_h != pid); flip_turn = _stable_argmax(flips int64)+1;
   urgency = prod*(H - flip_turn).clamp(0) + ships; -inf where no flip;
   def = _candidate_indices(urgency, flip_mask, R). target = cat(atk, def).
   (staging appended after, policy mode only, then n_targets_pre_stage marker.)
4. K_eta = max(1, min(horizon, H)); W = 6; H from garrison axis (= horizon).
   H_eff = float(H) scalar.
5. `safe_drain`: traj = status.ships[src][...,1:]; held = (owner==pid) &
   (turn<=H_eff) & (traj>0); min over held (inf fill) capped by current ships,
   clamp ≥0. sizes = drain.floor() expand [S,T].
6. eta_cap = K_eta per target. `capture_floor(status, tgt, k_max=K_eta,
   overhead=1.0)`: defenders = ships[tgt][k=1..K]; mine_at_k → floor 1 else
   ceil(defenders+1.0) clamp≥1. K = min(K_eta, H_axis-1).
7. `reachable_mask`: K = max(1, min(H, ceil(eta_cap.max()))); point-to-segment
   dist from src@0 to tgt swept segments [k-1,k]; gap = src_r+tgt_r+
   (LAUNCH_SURFACE_OFFSET+TARGET_HIT_SURFACE_OFFSET) (movement_aiming consts);
   surf=(seg-gap).clamp0; ratio=surf/k; inf outside eta_cap; min over k;
   reachable = min_ratio <= fleet_speed(sizes.clamp≥1)*(1+1e-4); & src≠tgt.
8. `intercept_angle(movement, src[S,1], tgt[1,T], sizes[S,T], active)`:
   broadcast→flat M; speed=fleet_speed(ships.clamp≥1).clamp≥1e-6;
   target orbit from its OWN integer frames: R=|t0-C|, a0=atan2(t0),
   a1=atan2(t1), omega=atan2(sin(a1-a0),cos(a1-a0));
   gap = src_r+LAUNCH_OFF+tgt_r+HIT_OFF; t* fixed point
   t=(d(target(t),src)-gap)/v from t0 estimate, `_FP_ITERS` iterations (check
   const, intercept_aim.py top), clamp [0,H] each iter; angle=atan2 to
   target(t*); launch pos = src + (src_r+LAUNCH_OFF)·(cos,sin);
   eta_cap_seg=(t*+2).clamp(max=H); seg_len=speed*eta_cap_seg+tgt_r+2.
   First contact `_analytic_first_contact` (we do full [.,H,P], skip AABB/chunk
   — byte-neutral): fleet pos at k=0..H from LAUNCH pos; per step h=1..H
   swept_pair_hit vs planets (alive@0 ONLY — note: p_alive0, not per-step
   alive!) → planet_hit_step per planet = min h (big if none); first_planet =
   min step then lowest slot via amin over (slot where is_first);
   env: oob(new pos)|sun(segment) per step → death_step = min h;
   hit iff first_planet_step <= death_step & < big; eta = first step; else
   contact=-1, eta=H. viable = contact==tgt; eta=inf if not viable.
   NOTE active-gating path computes identical values (compaction); we can
   screen all M.
   `_swept_pair_hit_mask` (movement.py 1735): same quadratic as engine
   (a<1e-12 → c<=0; else disc>=0 & t2>=0 & t1<=1) — CHECK exact eps/clamps.
9. viable &= eta <= eta_cap[T]. floor gate: k_arr = (eta.clamp(1,K).ceil
   .long()-1).clamp(0,K-1); floor_at_arr = floor[T,K] gathered; clears =
   sizes >= floor_at_arr. valid = viable & clears & sizes>=1 & src≠tgt &
   src_exists & tgt_exists.
10. Pack C=S*T, L=1: cand_send = where(valid, sizes, 0); cand_eta where valid
    else 1; LaunchSet owner=pid; `score = sparse_launch_flow_delta(status,
    prod=movement.planet_prod (=view prod), alive_by_step[:H+1], player_count,
    launches, pid, tail_turns=tail_value_weight=2.0)` → competitive_score:
    2P me−sum(opp); current planner_core: me − opp/n_opp (MEAN — sub4 version;
    REPO planner_core has opp_weights + mean. Use repo semantics: mean +
    opp_weights from 4P block w/ weak_rival_boost & denial tilt in CONFIG_4P
    =0.2/0.2; check repo main.py FFA block exists (user added) — YES (memory:
    FFA fixes). Reference battery recorded WITH this code → must port FFA
    block too for 4P parity: strength = sum ships*mask + 10*prod*mask per
    owner; live=strength>0, not pid; lam=denial tilt; opp_weights =
    (1-lam)*uniform + lam*share (share=strength/sum over live); weakest =
    argmax(-masked strength) via _stable_argmax; weak boost: tgt_owner ==
    weakest & ~is_def & score>0 → score += score*0.2.
    score = where(valid, score, -inf).
11. Exposure (weight 0.1>0): `exposure_pressure(movement, obs, horizon=K_eta)`
    [P] (port: same-time positions 1..H, min dist & argmin → min_t=amin+1;
    closing = min<d0; strength = ships+prod*min_t; tt = ceil(min/speed(strength
    .clamp≥1)); gate enemy & closing & min_dist>=1 & tt>0; sum strength/tt).
    penalty = where(is_def, 0, 0.1*exposure[tgt]); score -= penalty.
12. Objective (weight 0.4, memory.objective_state): READ objective.py NEXT
    (select_front + fresh_state: per-game persistent dict; port as per-game
    tensors; hysteresis across turns!). best_short=score.view(S,T).amax(0)
    finite→0; ptf scatter_reduce amax onto P; select_front(...) → front,
    wedge_mask; boost = where(wedge & ~is_def & score>0, score*0.4, 0).
13. score_adjust hook + staging handicap (policy mode; plain parity first).
14. `_greedy_select` W=6 iters: mask = isfinite & ~taken[tgt_short] & can_fund
    (send<=budget[src] | ~active, all over L=1) & ~used_src[tgt_slot] &
    ~(defended[src]&active); masked argmax _stable_argmax; fired iff finite &
    > roi_threshold(1.5); debit budgets scatter; taken[short]; used_src |=
    contributors; defended[tgt] |= is_def.
15. Regroup (enable=True): src by leftover top-6 (4P:6) ≥ min_send 4;
    drain−committed cap floor; dst owned alive ~comet top-(7;4P:8) by
    `cheap_enemy_pressure` (main.py: enemy mass distance-decay); reachable
    (eta_cap=max_regroup_time 7;4P:6) → aim; gap=dst_pres−src_pres >
    delta_min 0.25; still_mine at ceil(eta); score = gap − 1e-3*eta; best dst
    per src _stable_argmax; entries.
16. concat entries; `disambiguate_duplicate_launches`: dups share (src, angle,
    ships) with EARLIER valid entry → k-th dup angle += k*1e-5 (port exact:
    pairwise i>j matching count).
17. payload: valid entries in order → moves [planet_ids[src], angle,
    int(ships)] — adapter `_sparse_actions_to_list`: skips ships<1, validates
    owner & ships<=available (raises if violated), int(round) check.
    Moves comparison vs reference: list order = entries order (waves then
    regroup) ✓ deterministic.

## Gotchas
- All tie-breaks via stable sort/lowest-index (`_stable_topk_indices`,
  `_stable_argmax`) — replicate per game over [B, ...] (argsort stable dim=-1).
- `movement.planet_prod` = view prod; `alive_by_step[:H+1]`.
- obs fields needed: owned/is_enemy/is_neutral/alive/ships/prod/owner_abs/
  step/P — all from view; is_comet from view.
- 4P: CONFIG_4P horizon 13, S_cap 6, def targets 2, regroup time 6, regroup
  tgt/src 8, weak_rival_boost .2, denial_tilt .2. player_count from
  largest_initial_player_count (view: A).
- per-game memory: objective_state dict (front hysteresis) — port to tensors;
  movement cache N/A (fresh view).
- positions ≤4e-5 f32 diff vs original (V2): may flip knife-edge eta/floor
  ceils; parity battery counts these; if >0, match f32 trig bit-exactly
  (compute view frames with torch on same f32 inputs — already done; residual
  source TBD).
- Verify harness: replay reference states through batched planner (B=1 first),
  compare emitted moves lists; then full battery + multi-game batch (B=40).

## Still to read before coding
- objective.py select_front/fresh_state/_score_fronts/_adopt (~150 lines).
- _candidate_indices exact body (L181-195).
- _FP_ITERS value + LAUNCH/HIT offsets (movement_aiming.py).
- _swept_pair_hit_mask exact body (movement.py 1735-1765).
- main.py FFA block exact ops (repo version w/ weak_rival/denial).
- sparse_launch_flow_delta tail (tail_turns term, L400-470) + GarrisonFlowDiff
  net_ship_delta definition (produced − combat_lost?) L208-233.

## Read-complete addenda (coding-ready facts)
- `_candidate_indices`: ranked = where(mask, values, -inf); stable desc argsort
  top-k; exists = top_vals > -inf. cap<=0 → k=P.
- `_FP_ITERS = 6`; LAUNCH_SURFACE_OFFSET=0.1; TARGET_HIT_SURFACE_OFFSET=0.0.
- `_swept_pair_hit_mask`: near_static = a<1e-12 → c<=0; else disc>=0 & t2>=0 &
  t1<=1 with safe_a=where(near_static,1,a); sq=sqrt(clamp(disc,0)).
- `GarrisonFlowDiff.net_ship_delta` = produced_delta − combat_lost_delta
  (verify exact sign in builder tail when porting).
- objective.py: WEDGE_ETA/SUPPORT_ETA/SUSTAIN_THREAT_K/SWITCH_MARGIN/
  SWITCH_PERSIST constants at file top (grab at coding). front_score uses
  plain torch.argmax (CPU = first-max ✓). Per-game python state
  {objective{anchor_id, wedge_ids set, score, committed_turns}, challenger_id,
  challenger_streak}; batch port: tensors anchor_id[B] (-1 none),
  challenger_id[B], streak[B]; wedge recomputed per turn from wedge_mask
  [anchor_slot] (returned wedge = ??? read select_front tail ~150-170 at
  coding: likely wedge of committed anchor each turn).
- eta semantics for floor/flow: cand_eta from aim (continuous, float);
  flow h_idx = ceil(eta)-1; floor k_arr = (eta.clamp(1,K).ceil-1).clamp.
- adapter move emission: int(ships) (engine), payload num_ships f32; validation
  raises if ships != round(ships) or > available — planner guarantees.

## V3 RESOLVED (2026-06-13) — fresh-view is canonical; planner is decision-exact
The "remaining ~2.35% real decision diffs" below were a MISDIAGNOSIS. They are
not planner bugs. Root cause (traced to candidate level, all 6 failing turns):

- The batched view is built FRESH-from-obs each turn (= engine ground truth).
  Verified: at every failing turn `BatchedView` == a fresh `PlanetMovement`
  built from the recorded obs, maxdiff 0.0 (one at 1.5e-5). V1 (40/40) confirms
  that fresh-from-obs IS the real game state.
- production_high instead plans against a STATEFUL ROLLING movement cache
  (`memory.movement`: `ensure_planet_movement.update` + `apply_private_planned_
  launches` + reconcile). That cache drifts from ground truth in ≥2 ways:
  (a) stale own-fleet arrival prediction — game 0 t50: cache says enemy holds
      planet 13 all horizon (`[1]*19`); reality is a 70-ship friendly fleet
      captures it at step 17 → cache scores a +12 capture, we correctly score 0;
  (b) missed planet death/alive projection — games 1/2/30: cache keeps a planet
      orbiting past its real death (positions off by up to 51 units), shifting
      exposure penalties and flipping reachability/eta validity.
- PROOF: force production_high to rebuild fresh every turn (disable rolling
  cache) → batched planner matches it 1527/1529 = 99.87% over the 6 games;
  the only 2 residual diffs are angle ULPs (~7e-6, same src+ships). So the
  planner logic is 100% DECISION-exact on identical (ground-truth) inputs.

DECISION (user, 2026-06-13): accept fresh-view as canonical (ground truth is the
correct RL env; the rolling cache is a strictly-less-accurate approximation).

GATE REDEFINED (`verify_planner.py`):
- `--mode fresh` (default, CANONICAL): batched planner vs a fresh-forced
  reference, ALL seats, decision-level compare (src id + ships exact; angle
  within DECISION_ANGLE_TOL=1e-4; sub-tol angle ULPs reported, not counted).
- `--mode recorded`: legacy compare vs recorded moves (rolling-cache drift shows
  as mismatches) — forensics only, NOT the correctness gate.
- 6-game subset [fresh]: 4039/4040 = 99.98% decision-exact (1 case = 1.17e-5
  angle ulp, same src+ships), 312 sub-1e-4 angle-ulp-only.
- FULL 40-game battery [fresh]: 26930/26938 = 99.97% decision-exact, 2949
  sub-1e-4 angle-ulp-only. The 8 residual decision diffs are f32 FLOW-RECURRENCE
  KNIFE-EDGES: e.g. 565008 t80 seat1 cand (9->18) identical send/eta/validity but
  flow score 1.33 (bat) vs 1.65 (ref), straddling roi=1.5. eta integer-exact, so
  not an eta-ceil flip — a ~0.3 score swing because combat (top1-top2 survivor,
  ties annihilate) is discontinuous: a sub-ulp ship-count diff (different tensor
  reduction order, bat [N,C,H,A] vs ref per-cell) flips a survivor near a tie.
  Same class as the angle ulps. Unfixable without bit-exact op-order matching and
  irrelevant to RL (the batched planner is a correct self-consistent agent).
  Probe: /tmp/probe8.py <game> <turn> <seat> (fresh-ref vs batched cand diff).
- `debug_planner.py`: per-candidate (src,tgt)->(valid,send,eta,score) diff tool
  (replays both planners to turn T); the recipe that cracked this.

Residual angle ULP source (intercept_aim f32 fixed point) is still open but
cosmetic: max observed ~1.2e-5, below the engine's 1e-5 dup-disambiguation
quantum and 1000x below any real retarget — cannot change engine play.

V4 STARTED: `rollout_batched.py` (V4.0 batched scripted self-play + speed
benchmark). Plan: V4.1 policy hooks+TurnRecords, V4.2 Φ0/PBRS/resign+critic
feats, V4.3 GAE+PPO. V4.4 (tensor-move engine.step) DROPPED — see profile.

V4.0 RESULTS (CPU, 4 threads, no local CUDA):
- B=40 2p full games (499 turns, 40/40 terminated): 88 game-turns/s (227s).
- Throughput FLAT ~95 game-turns/s across B=8/40/128 -> flops-bound, work ∝ B
  (no CPU per-game batching win; the win is GPU at large B, for the Kaggle pipe).
- PROFILE (B=40, 30 turns): planner.plan 96%, view.build 2%, engine.step 2%.
  => engine.step tensorization (old V4.4) is pointless. The cost is the planner's
  full-screen aim [N,S,T,H,P] first-contact + flow recurrence (we skip
  production_high's AABB/active-gating for parity simplicity). Per-decision this
  is ~186 seat-turns/s on 4 threads (1 proc) vs ~96/s for 4-worker kaggle, i.e.
  ~2x on the same box + removes kaggle_environments/rolling-cache from training.
- OPTIONAL future speed pass (not blocking V4.1-3): prune the aim first-contact
  to reachable candidates only (`reach` is known pre-aim; "active-gating path
  computes identical values"), and/or run on Kaggle GPU.

V4.1 DONE — batched policy hooks + featurizer + TurnRecords:
- `features_batched.py` (candidate_features_batched): [N,C,22], mirrors
  features.py. BUG FOUND+FIXED: features.py reads status.arrivals_by_owner
  [P,H+1,A] (idx k == step k, idx0 empty); view.fleet_buckets is that minus the
  step-0 frame, so k_arr was off by one step on the target-inbound cols (8,9).
  Fix: prepend zero frame -> arr [N,P,H+1,A] before cumsum/gather.
- `verify_features.py` GATE: transform columns EXACT (max 1.2e-7); inherited
  cols {0 score, 5 exposure} carry the planner's f32 flow/exposure knife-edges
  (max 0.42, same root as the 8 V3 diffs) -> PASS.
- `driver_batched.py` (BatchedResidualDriver): score_adjust returns [N,C]
  base+residual (masked); select_fn samples/argmaxes Categorical([masked;stop]/
  tau) per lane per greedy iter, stop logit owns roi; records batched
  TurnRecord (features/base/masks/actions/logprobs/active) for the V4.3 PPO
  recompute. Tracks per-lane _stopped across iters (== planner lane_done).
- `verify_driver.py` GATE: zero-init greedy == scripted, 2p 2268/2268 and
  4p 2880/2880 decision-exact -> PASS. Sampling mode records well-formed.

V4.2 DONE — batched Φ0 + critic features:
- `rewards_batched.py`: proj_strength/phi0/critic_features/phi_lane from engine
  ground truth (ports potential.py + critic.featurize). PBRS reward built in the
  collector.
- `verify_critic.py` GATE: phi/planets/glob vs single-game potential.phi0 +
  critic.featurize, ~1e-7 across 2p/4p all seats, 0 unmatched -> PASS.

V4.3 DONE — batched collection -> PPO (reuses ppo_update/episode_gae unchanged):
- `rollout_batched.collect_arena_episodes` (self-play) + `collect_league_episodes`
  (learner on controlled seat, pool opponents on others) -> per-lane Episode
  objects. PBRS shaped reward (Φ0), real terminal ±1, truncation bootstraps from
  final critic features. Per-lane TurnRecords sliced from batched records by the
  active-iteration mask (== single-game recording).
- `driver_batched` generalized to per-lane routing: lane_models / lane_model_idx
  / lane_tau / lane_greedy (None model == scripted: 0 residual, stop=
  STOP_LOGIT_INIT). Single-model path byte-identical (verify_driver still
  2268/2268). NOTE: stage_targets is planner-wide -> anchor lanes also see the
  staging menu, but STAGE_SCORE_HANDICAP makes a zero-residual anchor's staging
  picks ~e^-12 at anchor_tau (documented approximation vs single-game).
- `verify_arena_ppo.py` GATE: (1) turn_stats logprob recompute == recorded,
  2.15e-6 over 634 records; (2) episode_gae+ppo_update run end-to-end (finite)
  -> PASS.
- `train_ppo.py --arena`: swaps the kaggle worker pool for collect_league_episodes
  (single process). Smoke: 1 iter, 6 games, 535 records, ppo_update ran, EV 0.43.
  (Eval/baseline still use the kaggle path = accuracy canary.)

V4 COMPLETE. Remaining OPTIONAL: resign in the arena collector (episode-length
efficiency only).

## GPU-readiness + perf pass (2026-06-13, after user moved things to GPU)
CUDA-correctness BUGS found + fixed (CPU gates all still green):
- engine first-hit planet + movement_view first_slot used `torch.argmax` over the
  planet axis. argmax tie-break is first-index ONLY on CPU; on CUDA it's
  undefined -> a fleet whose swept path crosses MULTIPLE planets lands on the
  WRONG one -> GPU games degenerate (drag out, truncate). Fixed: device-stable
  first-True via `where(hit, idx, BIG).amin`. THIS is the real GPU corruption;
  the Kaggle dataset must be re-staged (push.sh) to ship it.
- unified launch path: list path (`_apply_launches`) now packs to tensors and
  routes through the SAME `_apply_launch_tensors` as rollouts (was math.cos vs
  torch.cos). V1 still 40/40; new `verify_launch.py` gate (tensor==list) PASS.

PERF (B=64 self-play loop, CPU 4 threads): 57 -> 115 game-turns/s (~2x):
- `_aim` active-gating (THE win): screen only reachable candidates (reachability
  is a strict superset of viability), compact [N,S,T]->[N,M] and run BOTH the aim
  fixed-point AND the heavy [N,M,H,P] swept-hit on M=max-reachable instead of
  S*T. EXACT (verify_planner fresh still 100% over games 0,1,30). plan 74.6->36.5s
  (screen compaction 74.6->38.4; fixed-point compaction 38.4->36.5). Loop 57->121
  game-turns/s (~2.1x), all CPU-parity-gated.
  Padding factor M/mean-reachable ~1.8x. A fully-flat [K] (no padding) rewrite was
  analyzed and rejected: it must gather planet positions per candidate
  (x[n_of]->[K,H,P]), duplicating planet data, which ~cancels the padding win
  (the [N,M] form broadcasts planets [N,1,H,P] for free). Further speed would need
  AABB planet-pruning (ragged in P, high risk) — poor ROI, not done.
- driver: cache `model.body` embeddings once/turn (was recomputed every greedy
  iter in the stop pool).
- `_run_and_build`: bulk D2H once/turn (numpy) instead of per-(lane,iter) host
  syncs in episode assembly — big on CUDA where each .item() stalls.

CPU/GPU metric differences the user saw were MOSTLY CONFIG, not bugs: kaggle ARGS
use tau=0.5 (vs default PPO_TEMPERATURE=5) -> 10x sharper softmax -> entropy
0.21 vs 1.27 and near-greedy mirror win 0.50 vs 0.00; eval_pairs=12 (24 games)
vs 20 (40) -> baseline 0.542 vs 0.525. Inherent: f32/f64 transcendentals differ
~1ulp CPU vs CUDA -> games diverge by chaos over full episodes (statistically
equivalent at the same config, never bit-identical).

## V3 debugging status (2026-06-13 session end) [SUPERSEDED — see "V3 RESOLVED"]
- planner_batch.py + _planner_helpers.py + verify_planner.py implemented.
- Fixed: _cheap_pressure double-unsqueeze; _reachable float K (regroup_time);
  _aim planet-frame axis scramble (permute+reshape bug — frames are [N,H+1,P],
  use unsqueeze, NO permute); engine rotation now python-libm TABLE (rot_pos
  [B,P,501,2] built in _build_game) — V1 still 40/40 after.
- GATE (games 0,1,2,3,30,31): **97.65% seat-turns decision-exact** at angle
  atol 5e-6. Angle ulps ~1.5e-6 persist (source not fully closed; cosmetic —
  below dup quantum 1e-5; decisions unaffected).
- REMAINING ~2.35% = real decision diffs, all in specific states:
  (a) 565000 t=73 seat0: ref fires [[23,...,15]], got [] — drill candidate
      table at that state (suspect 4P path: opp_weights/weakest or flip-target
      or drain boundary).
  (b) 565001 t=86 seat0: got EXTRA 4-ship move [14,...,4] (= regroup size) —
      regroup gating differs (suspect: my regroup eta<=time uses aim eta vs
      original also caps via reachable eta_cap; or still_mine k clamp; or
      delta/pressure tie).
  (c) 555003 t=51+: missing FIRST wave [[14,...,79]] but second matches —
      greedy iteration 1 picked nothing? suspect score ulp at roi boundary OR
      flow-score diff for that candidate — dump candidate scores vs original
      (use the t=4-style diff script in this file's history).
- Debug recipe that works: replay engine to turn T with reference moves; build
  view; capture original candidates via score_adjust hook on raw obs
  (verify_movement.raw_obs_from_state); capture batched via score_adjust
  param dumping locals; diff (src,tgt)->(score,send,eta) maps.
- After decision-parity: full 40-game battery, then batch B=40 all-games run,
  speed benchmark, then V4 (rollout integration: PBRS/resign/policy hooks on
  lanes; engine.step taking tensor moves instead of python lists).
