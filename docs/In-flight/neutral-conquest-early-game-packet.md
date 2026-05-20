# Early Neutral Conquest Trace And Candidate Evaluation Packet

- Type: task-packet
- Status: approval_pending
- Task ID: neutral-conquest-early-game
- Task Status: planned
- Related to: direct request to restart from early-game neutral conquest
- Revision: v1
- Created: 2026-05-18

## Objective

Design and implement the first neutral-conquest improvement pass for the early game.

The immediate outcome is not a full strategy rewrite. The first implementation should make early neutral capture decisions explainable by adding source-local neutral candidate evaluation and trace output. Behavior changes should be deferred until the trace shows the candidate components match map intuition.

This work exists because the map is symmetric, so global neutral ranking is often less important than local capture efficiency, tempo, cohesion, race timing, and whether a captured planet becomes part of a useful local expansion chain.

## Scope

In scope:

- Early-game neutral conquest only.
- Source-target neutral candidate evaluation.
- Trace-only neutral candidate components before behavior replacement.
- Cohesion as a local influence signal, not as a fixed orbit penalty.
- Reuse of existing capture legality and need machinery.
- Keeping support behavior shelved.

The packet should guide a first implementation pass that can inspect current early-game traces and decide whether the next behavior change is justified.

## Non-goals

- Do not implement support behavior.
- Do not add a fixed orbital penalty.
- Do not rewrite enemy attack scoring.
- Do not remove or replace existing capture need calculations.
- Do not make global `neutral_opps` the main early expansion ordering signal.
- Do not tune every scoring component in one pass.
- Do not change external agent entry points.

## Relevant Context

Read first:

- `orbit_wars/CONTEXT_HANDOFF.md`
- `orbit_wars/assessment.py`
- `orbit_wars/strategy.py`
- `orbit_wars/analysis.py`
- `orbit_wars/geometry.py`
- `orbit_wars/execution.py`
- `test_agent.py`

Current relevant architecture:

- `assessment.py` builds `SituationReport`, including neutral opportunities and source facts.
- `strategy.py` builds `DecisionContext`, source roles, and intents.
- `strategy.py` currently uses `_source_first_assignments()` for neutral and enemy target assignment.
- Existing old mechanics include `_capture_option()`, `_capture_need()`, `_race_adjusted_garrison()`, inbound calculations, `_target_ledger`, and cooperative local strike groups.

Planning context:

- Neutral conquest should be local and source-specific because symmetric maps usually give each side equivalent neutral opportunities.
- Orbiting targets should not receive a fixed penalty. Cohesion should decide whether a target is useful or isolated.
- Cohesion should consider ally influence, enemy influence, local chain value, and target position over relevant future turns.

## Allowed Implementation Area

May edit:

- `orbit_wars/assessment.py`
- `orbit_wars/strategy.py`
- `orbit_wars/constants.py`
- `orbit_wars/geometry.py` only if a small helper is needed for future-position sampling.
- `orbit_wars/CONTEXT_HANDOFF.md` only if implementation findings need a short status update.

May read but should not edit unless explicitly needed:

- `orbit_wars/analysis.py`
- `orbit_wars/execution.py`
- `main.py`
- `old_top_agent.py`
- `old_bastard.py`
- `test_agent.py`
- `docs/Durable Notes/Orbit Wars Current Best Agent Baseline.md`
- `docs/Durable Notes/Orbit Wars Stage Strategy And Target Selection.md`
- `docs/Durable Notes/Orbit Wars Tactical Analysis Model.md`
- `docs/Durable Notes/Orbit Wars Moving Target Geometry And Aiming.md`

Do not perform broad discovery outside the listed files unless code reality blocks implementation.

## Constraints

- Keep support shelved.
- Keep the first pass trace-only unless the user explicitly approves a behavior-routing change.
- Preserve the existing `main.py` entry point.
- Reuse existing capture legality and need functions:
  - `_capture_option(...)`
  - `_capture_need(...)`
  - `_race_adjusted_garrison(...)`
  - `inbound_friendly_ships(...)`
  - `inbound_enemy_ships(...)`
  - `_target_ledger`
- Do not replace cooperative capture logic in the first pass.
- Treat cohesion as a score component, not a hard reject, unless the target is clearly impossible or invalid.
- Keep trace output compact enough to inspect early turns without flooding every target on every source.
- Preserve existing unrelated user changes in the dirty worktree.

## Acceptance Criteria

The implementation is complete when:

- A neutral-specific candidate representation exists, or an equivalent structured trace path exists, for source-target neutral evaluation.
- Candidate trace includes at least:
  - source id,
  - target id,
  - target production,
  - needed ships,
  - available ships,
  - our ETA,
  - enemy ETA or race delta,
  - whether the target is orbiting,
  - cohesion value,
  - chain or follow-up value,
  - final candidate score,
  - reject reason when applicable.
- Cohesion is computed without a fixed orbit penalty.
- Orbiting targets are sampled at arrival and at future offsets when practical.
- Static targets use their current position as their sampled position.
- Current capture need logic is reused rather than reimplemented.
- Existing tests/checks still run.
- No support behavior is added.

## Verification Expectations

Run:

```bash
rtk python3 -m compileall main.py orbit_wars
rtk python3 test_agent.py --n 1 --turns 20
```

Then generate trace samples for early neutral conquest on `seed=0`, preferably around turns 0, 20, and 40.

If behavior remains unchanged, run:

```bash
rtk python3 test_agent.py --n 5 --turns 150
```

If behavior changes, run the 5-seed smoke and compare against the current reference:

```text
4W / 6L / 0D / 0E
avg final ship delta: -126
```

## Risks / Open Questions

- `unclear`: The exact cohesion formula is not settled. Start with a simple influence ratio and inspect trace output before tuning.
- `unclear`: How much tempo value should be assigned to sending extra ships for faster capture.
- `unclear`: Whether candidate evaluation should initially be purely trace-only or replace neutral ordering after trace inspection.
- `proposed`: Use source-local candidate scoring for neutrals, while leaving enemy target scoring more global/strategic.
- `proposed`: Use `report.neutral_opps` as diagnostic context only, not as the primary target ordering mechanism.
- `blocked`: Do not implement proactive support in this packet.

## Assumptions

- The map symmetry means local efficiency is more important than global neutral ranking for early neutral capture.
- Existing capture legality logic is valuable and should be reused.
- Cohesion is a better abstraction than orbit penalty because some maps are mostly orbital.
- A first trace-only implementation is safer than changing behavior immediately.
- The current worktree is dirty; unrelated changes must be preserved.

## Confidence Assessment

Confidence: medium.

The objective, scope, and allowed implementation area are clear. The main uncertainty is the exact cohesion and tempo formula, so the packet intentionally makes the first implementation trace-first rather than behavior-first.

## Approval Status

Approval status: approval_pending.

Implementation must not begin until this exact packet revision is explicitly approved.

