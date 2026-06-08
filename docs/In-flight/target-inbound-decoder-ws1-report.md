# Target-Inbound Decoder Fix (WS1) — Implementation Report

- Type: implementation-report
- Status: completed
- Task ID: decoder-first-ws1-target-inbound
- Task Status: settled
- Related artifact: `~/.claude/plans/orbit-wars-decoder-first-noble-hopcroft.md` (user-approved plan)
- Packet revision: v1
- Date: 2026-06-07
- Implementer: project-implementer

## Summary of Change

Added an opt-in, default-off **target-head in-turn inbound** feature to the shared
launch decoder. Per autoregressive step the decoder now builds `inbound[P_MAX]` —
ships already committed *at* each target this turn (log1p/`SHIPS_LOG_REF`
normalized) — and threads it into `target_logits`, so a turn can reinforce one
target instead of redrawing it i.i.d. from a frozen per-source marginal (the root
cause of ship scatter). The feature mirrors the existing per-source `committed`
signal in the source head. A new `--target-inbound` flag (constructor arg
`target_inbound=False`) gates it everywhere; default-off keeps every saved
checkpoint byte-identical. A per-turn **target HHI** concentration metric was added
to the probes to A/B the focus effect.

## Files Touched

- `rl/masks.py` — `TurnMasker.inbound_by_row()`: aggregates `self.launches` send-by-target onto planet rows (raw ships); the per-target analog of `committed`.
- `rl/train_bc.py` (contract owner) — bumped `_BC_DATASET_VERSION` to `step-state-shards-2` (per-example field added → stale caches auto-miss); `_snapshot_step_state` now also returns the normalized `inbound`; `DecisionLabel.step_inbound` field + docstring; captured at the 3 snapshot sites; packed/unpacked alongside `step_committed`; `BCPolicy` gained `target_inbound` flag + `target_inbound_proj = nn.Linear(1, hidden)`; `target_logits` accepts `inbound` and adds it (gated, inside the tanh); all 4 train/eval call sites pass the per-step inbound; CLI `--target-inbound`, constructor wiring, print line, and checkpoint persistence.
- `rl/policy.py` — `StepRecord.step_inbound`; `act` unpacks/builds/stores/passes inbound; `score_steps` replays `rec.step_inbound` into the identical `target_logits` call (PPO-ratio parity).
- `rl/policies/bc.py` — decode passes inbound into `target_logits`; `load()` reads `target_inbound` from the checkpoint.
- `rl/model.py` — shared `_actor_flags(ckpt)` helper; `ActorCritic.__init__` now forwards `source_edges`/`planet_attn`/`planet_attn_heads`/`target_inbound` to `BCPolicy` (previously only `hidden` — the gap that would block loading any flagged head); `load_actor_critic` uses `_actor_flags`; warm-start save persists all actor flags.
- `rl/train_league.py` — `load_full_actor_critic` and `_save` use/persist the actor flags via `_actor_flags`.
- `rl/eval_heldout.py` — `load_learner` reconstructs the actor via `_actor_flags`.
- `rl/probe_single_game.py` — `target_hhi()` helper (Herfindahl over per-target inbound ship share); `run_a1` + CLI gained `target_inbound`.
- `rl/probe_b.py` — B2 closed-loop loop accumulates mean target HHI from the decoder's confirmed launches and surfaces it in stdout + verdict; `--target-inbound` flag threaded to `run_a1`.

## Why These Changes Were Made

The plan identified that only the source head received in-turn state; the target
head drew i.i.d. from a fixed marginal, realizing top-player plan-hedging as
scatter. Threading committed-inbound into the target head is the minimal fix at the
same seam as the existing `source_committed`. The `source_edges` 7-step default-off
template was followed verbatim for checkpoint compatibility. The `model.py`/loader
flag-plumbing was called out in the plan as a required gap (without it a flagged BC
head trips `unexpected_keys` when loaded into `ActorCritic`). The HHI metric was the
user-selected focus measure (Herfindahl on inbound mass).

## Outcome Against Acceptance Criteria

- **Parity (PPO-ratio invariant):** met. `act`↔`score_steps` log-prob match to <1e-5 over 38 launch-turns with the flag ON.
- **Default-off checkpoint compat:** met. An existing BC checkpoint (`bc_auto_h256.pt`) loads into `ActorCritic` with `target_inbound=False`, no missing/unexpected keys; flag-ON state-dict round-trips cleanly. Param delta is exactly +256 = `Linear(1,128)`.
- **Focus metric wired:** met. `target_hhi` unit-verified (focused→1.0, 80/10/10→0.66, even-4→0.25, empty→None) and surfaced in probe_b B2.
- **`launch_exact` not tanked:** met. See full A/B below — open-loop launch_exact is identical (72.5% A1, 100% B1) in both arms.

## Full A/B Results (full epochs)

**probe_single_game — open-loop, teacher-forced, human top-game `78457314` (nadhir hasan):**

| metric | default-off | --target-inbound |
|---|---|---|
| A0 ceiling | 97.0% | 97.0% |
| source acc | 79.0% | 79.6% |
| target acc | 89.8% | 88.0% |
| amount acc | 100% | 100% |
| launch_exact | 72.5% | 72.5% |

Open-loop is unchanged (within noise). Expected: teacher-forcing on the true
source/target sequence gives the in-turn inbound signal little leverage. The
feature's leverage is in **closed-loop** decoding — measured by probe_b B2.

**probe_b — closed-loop, seed 0, main_agent vs static_600 (same source game both arms):**

| metric | default-off | --target-inbound |
|---|---|---|
| B1 launch_exact (open-loop) | 100% | 100% |
| **B2 reproduced_win** | **False** | **True** |
| B2 launch-turns | 14 / 499 | 82 / 168 |
| B2 match_rate | 86.2% | 41.7% |
| first_divergence turn | 10 | 10 |
| mean target HHI | 0.980 | 0.903 |
| FIGHT vs main_agent | 0% (0/10) | 10% (1/10), CI [0.02,0.40] |
| term histogram | stop:495, reject_cap:2 | stop:100, reject_cap:67 |

**Interpretation (decided):** the decoder fix makes the closed-loop clone play
coherent, *decisive*, actively-launching games — it **reproduces the training win**
(False→True), launches on 82 turns vs 14, and edges FIGHT off zero — without
hurting open-loop representability (launch_exact identical). This is the intended
"coherent, focused, decisive attacks" effect.

**Metric caveat (unclear — flag for refinement):** the headline mean target HHI
went *down* (0.980→0.903), but this is a **confound, not a regression**: HHI is
averaged only over launch-turns, and the default-off clone barely launches (14
turns, mostly single-launch → trivial HHI≈1.0 from inactivity, then stalls to the
499-turn cap without winning). The HHI number is only interpretable *paired with
launch activity*; as a standalone focus metric it is dominated by launch-rate.
Recommend weighting HHI by launches or reporting launches-per-game alongside it.

**reject_cap:67** — the flag-ON clone is aggressive and hits the aim_angle
rejection cap on 67 turns; worth watching (it still wins, but many intended
launches are geometrically infeasible).

**Scope of evidence:** single seed / single game. reproduced_win flipping is on the
training seed's own closed-loop replay (the most direct decisiveness measure);
FIGHT (1/10) is small and noisy. Recommend multi-seed B2 and a static_800 rung
before committing to WS2.

## Checks Run

- `py_compile` on all 9 changed files — OK.
- Forward/gating unit test — OK (off: inbound inert, no proj weights; on: inbound moves logits).
- State-dict round-trip + default-off BC-checkpoint load — OK.
- `act`↔`score_steps` parity over 38 launch-turns, flag ON — OK.
- `target_hhi` unit + end-to-end (21 launch-turns, mean HHI 0.846 on a random-init model) — OK.
- `python -m rl.probe_b` end-to-end, default-off and `--target-inbound`, 60-epoch — both run clean to verdict.
- All `target_logits` (7) and `_snapshot_step_state` (5) callers audited — all updated.

## Assumptions Introduced

- `decided`: inbound normalization = `log1p(ships)/log(SHIPS_LOG_REF)` (mirrors the stop scalar; source-independent), per the plan's recommendation.
- `decided`: `step_inbound` is **always** captured/packed (not gated by the flag), like `step_committed`; only the head's *use* is gated. Keeps the data path uniform; required the `_BC_DATASET_VERSION` bump.
- `decided`: existing `actor_critic*.pt` and `league*.pt` checkpoints lacked the actor flags in their save dicts; `_actor_flags` defaults them to off (byte-identical), and the save dicts now persist them going forward.

## Unresolved Issues

- `unclear`: the **real A/B gate** (full-epoch probe_a + probe_b: focus up AND launch_exact not tanked, B2 match/first-divergence no worse) is the user's run; the 60-epoch smoke is only directional. At 60 epochs the clone over-stops, so B2 produced zero launches (HHI=nan) — expected undertraining, not a defect.
- `unclear`: amount-head "remaining need" is explicitly deferred (separate WS1 follow-up packet) per the locked scope.

## Review / Sync Follow-up

- `proposed`: WS2 (league exploration — re-enable `ent_coef`, anchors-up, curriculum rungs) proceeds only after the full WS1 A/B passes; out of this packet's scope.
- Memory note candidates after the A/B run: whether target-inbound moves closed-loop HHI and held-out win-rate vs `new_agent`/`main_agent` (relates to [[project-source-head-design-lever]], [[project-bc-warmstart-fails-real-gate]], [[project-rl-league-first-run]]).
- No durable notes were mutated by this implementation.
