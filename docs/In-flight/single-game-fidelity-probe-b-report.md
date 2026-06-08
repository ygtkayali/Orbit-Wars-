# Single-Game Fidelity Test — Probe B (closed-loop) Implementation Report

- Type: implementation-report
- Status: completed
- Task ID: single-game-fidelity-probe-b
- Task Status: settled
- Related artifact: user request "lets try the gate b. overfit on a single seed and fight against main agent" + the pasted Probe B spec
- Date: 2026-06-06
- Implementer: project-implementer

## Summary of Change

Added `rl/probe_b.py`: closed-loop fidelity probe. Generate a game where `main_agent` (seat 0) beats a fixed Static-League heuristic (seat 1) on a seed S, clone main_agent's seat into π₀, then fight main_agent and measure drift.

Run (seed 0, `static_600`, 600 epochs / batch 16 / lr 1e-3, source_edges on):
- **B0** inversion ceiling = **100%** (42/42; amount coverage 92.9%).
- **B1** overfit clone = **100% launch_exact** (src/tgt/amt all 100% by epoch 300) — a flawless open-loop clone.
- **FIGHT** π₀ vs main_agent (3 seeds ×2 seats) = **0% (0/6)**.
- **B2** drift (π₀ closed-loop vs static_600, query main_agent) = match_rate **56%**, **first_divergence turn 41**, **reproduces_win True**, term `{stop:350, reject_cap:69}`, game length 420 turns (vs main_agent's 111).

## Files Touched

- `rl/probe_b.py` — **new**. Game generation (drive `make("orbit_wars")` with `scripted_opponent("main_agent")` + `static_opponent(tier)`, serialize to episode-log schema), decisive-seed scan, B0/B1 via `probe_single_game.run_a0/run_a1`, the fight (`OrbitWarsEnv` + `policies.bc.act` + `eval_heldout._wilson`), and B2 drift metrics.
- `rl/probe_single_game.py` — `run_a1` now returns `(model, metrics, stats)` (was `(metrics, stats)`) so Probe B can reuse the trained π₀; `main()` unpack updated. Behavior otherwise unchanged.

## Why These Changes Were Made

Implements the spec's Probe B on the user's chosen setup (clone main_agent vs a fixed deterministic heuristic; report both head-to-head win-rate and B2 fidelity). Maximises reuse: the generated game is serialized to the episode-log schema so B0/B1 are literally Probe A's A0/A1; the fight/B2 reuse `OrbitWarsEnv`, the up-to-date `policies.bc.act` decoder, `scripted_opponent`/`static_opponent`, and `_wilson`. No edits to env/opponents/eval_heldout/policy.py.

## Outcome Against Acceptance Criteria

- **B0 ceiling: `decided` ✅** — 100% inversion; schema expresses these moves.
- **B1 clone: `decided` ✅** — 100% launch_exact open-loop; π₀ is a faithful clone (re-confirms machinery soundness, consistent with Probe A).
- **B2 drift measured (non-silent): `decided` ✅** — match 56%, first-divergence turn 41 (matches main_agent exactly for 40 turns, then drifts), `reproduces_win True` but degenerately (420 vs 111 turns; `reject_cap:69` = π₀ proposes launches that fail to confirm on drifted states — a closed-loop failure mode distinct from the undertrained-smoke freeze). open(B1 100%) − closed(B2 56%) = +44% covariate shift.
- **Fight π₀ vs main_agent: 0/6** — the expected covariate-shift zero, now *explained* by B2 rather than silent. **But over-determined** (see Unresolved): the clone game has no conflict phases, so π₀ never saw the decisions fighting main_agent requires.

## Checks Run

- Compile (ast.parse) on both files — pass.
- Smoke (tier 400, 10 epochs, exit 0) — surfaced two issues since fixed/flagged: static_400 is too weak (pure-expansion game, conflict-gate `0/0`), and the undertrained π₀ freezes (`term={stop:499}`, game to turn cap).
- Full run (tier 600, 600 epochs, exit 0) — all stages produce coherent metrics; verdict prints the open−closed gap.
- **Not run: `rl/tests/` (pytest still not installed in this env).** No edits to env/opponents/eval_heldout/policy.py, so existing decode/equivalence behavior is unchanged; the `run_a1` signature change is contained to the two probe files.

## Assumptions Introduced

- **Default tier 600** (`decided`, reversible) after 400 proved too weak. (See Unresolved — 600 is *still* expansion-only here.)
- **B2 match = set equality of (source_id, target_id) launch pairs** per turn, ignoring amount and order (`decided`). first_divergence = first turn the sets differ.
- **main_agent is queried with a single persistent instance** fed π₀'s actual visited observations (coherent "main_agent observing this game"), not a fresh instance per turn.
- **B0 ceiling falls back to overall hit-rate** when a game has no conflict-phase turns (added to probe_b).
- **source_edges on by default** for π₀ (matches the probe's A1 default); target_first/planet_attn off.

## Unresolved Issues

- **Pure-expansion clone game (central limitation, `blocked` on a decision):** main_agent beats the deterministic static heuristics (400 and 600) by out-expanding — the cloned trajectory has **no conflict phases**, so π₀ never sees the contested decisions that fighting main_agent requires. The 0/6 fight loss is therefore over-determined. To make Probe B test conflict reproduction, the source game needs real conflict: a stronger deterministic opponent (`static_800`/`1000`) or main_agent self-play (user previously ruled out). **This decision gates a meaningful B-conclusion.**
- **`reject_cap:69` closed-loop failure mode** — π₀ proposes launches that fail `confirm` (aim/legality) on drifted states; worth chasing if it persists with a conflict-bearing clone.
- **B3 (DAgger correction) not built** — the spec's next step to close the 56%→high match-rate gap.
- **pytest unavailable here** — equivalence suite not run.

## Review / Sync Follow-up

- `proposed` (review/sync, not yet written): Probe B built; covariate shift now *measured* (first-divergence 41, match 56%, 0/6 vs main_agent) rather than a silent zero — refines [[project-bc-warmstart-fails-real-gate]] (the loss is covariate shift + never-saw-conflict, not a machinery bug). New finding: deterministic static opponents yield expansion-only games against main_agent.
- No changes to `main_agent/`, league, env, or eval harness ([[feedback-edit-main-agent-only]] respected).
- Recommended next step: decide the conflict-bearing opponent (static_800/1000 or self-play), re-run Probe B, then B3 DAgger if the B2 gap holds.
