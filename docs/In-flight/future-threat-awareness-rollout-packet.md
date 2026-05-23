---
title: Future Threat Awareness Rollout
status: paused
pause_note: Phase 4 reverted 2026-05-23 — ~10% win-rate drop on 50-game harness. Trace inspection showed offense paralyzed by coop infrastructure (~0.56 launches/turn, 203 coop failures). Phase 4 benchmark is contaminated until coop is fixed. Phases 0-3 retained. Resume Phase 4 evaluation after coop reliability work.
type: clarified-context-handoff
origin: user prompt 2026-05-23 — extend `_future_threat_gap` concept across threat-consuming surfaces in main_agent/
scope: main_agent/ only (live agent surfaces)
next_gate: user approval of Phase 0 (no-op lift) → route to project-implementer
verification_rule: each phase = test_agent harness with 50 games; if improved → commit + proceed; if regressed → view_game --trace trace.txt on worst losing seed → decide revert vs iterate
---

# Future Threat Awareness Rollout

## Goal

Extend the friendly-aware, horizon-projecting threat model currently
implemented as `planning.stages._future_threat_gap` to the rest of the
threat-consuming surfaces in `main_agent/`, so that scoring, source
classification, reserve sizing, and ROI all benefit from "think about
the future before acting" rather than reacting only to current-turn
threat sums.

## Problem Shape (separated from solution)

Today the codebase has three threat lenses with different fidelity, used
inconsistently:

- `analysis.threat_info` and `analysis._required_garrison` walk the
  enemy wave timeline but **ignore friendly inbound waves entirely**.
- `analysis.inbound_enemy_ships` / `inbound_friendly_ships` collapse the
  timeline to a single sum, **losing ETA information**.
- `planning.stages._future_threat_gap` is the only surface that walks
  *both* enemy and friendly waves over a horizon and tracks the worst
  projected garrison. It is used in exactly one place
  (`_defense_pass`'s proactive defense block).

Consumers paper over the missing dimensions with hacks like
`tl - already_friendly` (treats friendly help as instantly available) or
`1 / (1 + 0.05 * sum)` (a fleet 30 turns out penalizes scoring the same
as one landing next turn).

## Proposed Direction (provisional, not yet approved)

Lift `_future_threat_gap` into `analysis.py`, precompute it once per turn
in `TacticalView`, then migrate consumers one at a time — highest
leverage / lowest blast-radius first — with a benchmark gate between
every phase.

## Surface Inventory

Threat-aware primitives currently feeding everything:

| Lens | Time-aware? | Friendly-aware? | Built in |
|---|---|---|---|
| `analysis.threat_info` → `view.threat` (level, eta) | walks enemy wave timeline | no | `tactical.py:55` |
| `analysis._required_garrison` → `view.required_garrison` | walks enemy wave timeline | no | `tactical.py:60` |
| `inbound_enemy_ships` / `inbound_friendly_ships` → `view.inbound_enemy`, `view.inbound_friendly` | no (sum only) | n/a | `tactical.py:45-54` |
| `planning/capture.race_adjusted_garrison` | yes (neutral pre-capture only) | n/a | `planning/capture.py:21` |
| `planning/stages._future_threat_gap` | **yes + friendly-aware** | **yes** | `planning/stages.py:43` — the only place this signal lives today |

Consumers and what they decide:

| # | Surface | Reads | Decides | Future-aware? |
|---|---|---|---|---|
| C1 | `stages._defense_pass` (current-wave) | `view.threat`, `view.inbound_friendly` | Reactive defense send | partial |
| C2 | `stages._defense_pass` (future block) | direct `_future_threat_gap` | Proactive defense send | **yes — model surface** |
| C3 | `sources.source_reserve` | `view.required_garrison`, sums | Reserve every source holds back | no |
| C4 | `sources._classify_source` (`is_threatened`, `is_critical`) | `view.threat`, `view.required_garrison`, `view.inbound_friendly` | Source role + `allowed_priorities` + `reserve_mult` | no |
| C5 | `posture.defensive_pressure` & `combat_posture` | `view.threat`, `view.inbound_friendly` | Whole-game posture (`finish`/`press`/`balanced`/`defend`) | no |
| C6 | `scoring.score_target.pressure_factor` | `view.inbound_enemy[t.id]` (sum) | Penalize targets under enemy fire | no |
| C7 | `scoring.target_roi` | `view.inbound_friendly[t.id]` | ROI denominator | no |
| C8 | `scoring._opening_rotating_neutral_score` | `view.inbound_enemy[t.id] > 0` | Binary 4P opening risk flag | no |
| C9 | `planning/capture.capture_need` + `race_adjusted_garrison` | enemy waves to OUR arrival | Pre-capture race (neutral targets only) | yes (one-sided) |
| C10 | `pending.py` | `view.inbound_friendly[t.id] == 0` | Pending-intent prune | no |

## Pros / Cons per Surface

The future-aware projection adds two missing dimensions: (a) friendly
waves on the timeline, (b) worst projected garrison over a horizon.

| Surface | Upside | Downside / risk |
|---|---|---|
| **C3 `source_reserve`** | Highest-leverage. Over-reserves when friendly help is inbound; under-reserves when enemy follow-ups arrive after production catches up. Friendly-aware projection frees offensive ships and hardens fragile sources. | Cascades through every assignment. Easy to over-commit. Must benchmark in both winning and defending regimes. |
| **C4 `_classify_source`** | Cheap, local. `is_critical = req > ships + already_sum` hides timing — a source reinforced *after* an enemy lands is wrongly labeled "survivable". | Switching role labels alters `allowed_priorities` and `reserve_mult`. Source flipping CRITICAL → balanced unlocks outgoing — boost or leak depending on map. |
| **C5 `defensive_pressure` / posture** | Honest "are we actually under threat" signal — fewer false positives. | Posture is bi-modal, gates massive behavior (`enemy_only`, `retention_mult`). Threshold-equivalent change. **High benchmark risk, do last.** |
| **C6 `score_target.pressure_factor`** | Today `1/(1+0.05·sum)` — distant fleet penalizes equal to imminent one. ETA-weighted ranks targets more sanely. | Multiplicative on every target score. Re-tuning will likely require re-fitting `0.05`. Benchmark-sensitive. |
| **C7 `target_roi`** | Adds "this capture won't hold" awareness. Symmetric to `race_adjusted_garrison` but post-capture. | ROI cost denominator already inflated by `target.production*travel_turns`. Risk of double-discount. |
| **C9 `capture_need`** | Extend `race_adjusted_garrison` to enemy targets + post-arrival follow-ups. Bigger correctness win for contested captures. | More iterations in convergence loop (currently capped at 8). Audit needed. |
| **C8 `rotating_neutral`** | Trivial swap binary → ETA-bucketed. | Low impact, only 4P opening. Defer. |
| **C10 `pending.py` prune** | Minor — could prune pending toward fully-defended-in-projection targets. | Low priority. |

## Complexity vs Improvement

```
                       Improvement →
            low                    high
high  │ C6 pressure              │ C3 source_reserve
      │ C7 ROI projection        │ C9 capture (enemy-side)
      │                          │ C5 posture
Complexity
      │ C8 rotating_neutral      │ C4 is_critical
low   │ C10 pending prune        │ C1/C2 defense_pass (refactor)
```

High-leverage / low-complexity cluster: **C4 → C3**, in that order.
Posture (C5) and ROI projection (C7) are high-leverage / high-risk —
last in queue.

## Phased Rollout Plan

One change per phase. Old code paths stay alive until the final cleanup
phase.

### Per-phase verification protocol

For every phase below:

1. Implement the single phase change.
2. Run `test_agent` harness with **50 games**.
3. If results improved over baseline → commit, proceed to next phase.
4. If results regressed → identify worst losing seed → re-run that seed
   with `view_game --trace trace.txt` enabled → inspect the trace.
5. If the trace shows the new path is broken in a fundamental way →
   revert the phase. Otherwise iterate on the implementation within
   the phase (no scope creep into the next phase).

### Phase 0 — Lift, no behavior change

Move `_future_threat_gap` from `planning/stages.py` into `analysis.py`
as `future_garrison_projection(planet, enemy_fleets, my_fleets, …,
horizon)` returning `(worst_gap, worst_eta, trajectory_list)`. Add
`view.future_gap: dict[planet_id → (gap, eta)]` precomputed for
`my_planets` in `tactical.py`. **Wire nothing.** Verify trace shows the
field, no intents change.

- Edge cases: orbiting vs straight planets (already handled in
  `_gather_threat_waves`); comet planets excluded; horizon clamped to
  `turns_remaining`.
- Benchmark expectation: no-op (within RNG noise).

### Phase 1 — Refactor `_defense_pass` future block to read `view.future_gap`

Pure refactor — intent set must be byte-identical on a recorded replay.

- Edge cases: confirm friendly_waves still sorted; `gap_eta` semantics
  match.
- Benchmark expectation: identical.

### Phase 2 — Compute `view.future_required_garrison` alongside existing field

Same shape as `view.required_garrison`, friendly-aware. **Do not switch
any consumer yet.** Add trace line `[req] #pid: old=X new=Y` per my
planet. Run a few games, eyeball divergence on critical turns. Dry-run
catches projection bugs before they affect play.

- Benchmark expectation: identical (no consumer change).

### Phase 3 — Switch C4 only (`_classify_source.is_critical`)

Read `view.future_required_garrison` for the critical check. Everything
else unchanged.

- Edge cases: source becoming non-critical now permits outgoing —
  verify `source_reserve` (still on old path) holds the line.
- Watch traces for sources flipping role label mid-game.
- Rollback: one-line revert.

### Phase 4 — Switch C3 (`source_reserve`)

Replace `req - already` block with future-aware version. Simpler hack
`max(0, enemy_in - already)` should fall out automatically.

- Edge cases: production-driven reserve floor
  (`src.production * prod_factor`) must still dominate when there is no
  threat — do not let projection pull reserve *below* that.
- This is the load-bearing one — benchmark 2P + 4P + at least one
  defend-posture seed.
- Rollback: keep old `_required_garrison` field for one release.

### Phase 5 — Replace `pressure_factor` in `score_target`

Compute `worst_enemy_pressure_in_horizon` (do not swap the formula
shape immediately). Re-fit `0.05` only if benchmark shifts. Multiplier
is the tunable knob.

- Edge case: enemy fleets not pointing at target — reuse
  `_gather_threat_waves` filter.

### Phase 6 — Extend `race_adjusted_garrison` to enemy targets + post-capture

For `target_roi`. Tightest blast radius last — ROI sort changes target
choice dramatically.

- Edge case: convergence loop in `capture_option` may need more
  iterations; cap and trace divergence.

### Deferred indefinitely

- **C5 posture** — too coupled to retention math; do not touch until
  C3/C4 land cleanly.
- **C8 rotating_neutral** — low leverage.
- **C10 pending prune** — low leverage.

### Cleanup phase (after Phase 6 stable)

Delete `threat_info`, `_required_garrison`, and the old fields. Single
commit, no benchmark expected to move.

## Open Decisions Before Phase 0

1. **Horizon value.** Reuse `FUTURE_THREAT_HORIZON` everywhere for
   consistency, or introduce `THREAT_HORIZON_SCORING` (shorter, 5-8
   turns) so distant fleets do not drag scores?
2. **Trajectory caching shape.** Phase 0 returns `(worst_gap, eta)` —
   enough for C3/C4. C5/C6 benefit from full per-tick array. Decide
   now: store array or just summary?
3. **Old-path retention.** Keep `threat_info` and `_required_garrison`
   exported through Phase 6, then delete. Avoids per-phase "did I miss
   a caller?" risk.

## Status

`needs_clarification` on the three open decisions above. Implementation
is gated on user resolution of (1)/(2)/(3) and explicit approval of
Phase 0.

## Next Action

User decides on the three open questions, then routes to
`project-implementer` with Phase 0 scope:
`approved_scope: ["main_agent/analysis.py", "main_agent/tactical.py", "main_agent/planning/stages.py"]`.
