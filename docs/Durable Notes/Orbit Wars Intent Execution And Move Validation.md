# Orbit Wars Intent Execution And Move Validation

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[execution]]
Related: [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Stage Strategy And Target Selection]], [[Orbit Wars Moving Target Geometry And Aiming]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Improvement Pipeline Process]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `main.py`
Priority: [[priority-high]]

---

## Subject

Current implemented execution layer for converting strategic intents into Orbit Wars move tuples.

This note documents the execution behavior in the current best `main.py`. It defines the boundary between strategy output and the final move list returned by `agent(obs)`.

## Current Design

Strategy returns `Intent` objects. Execution converts those intents into environment moves:

```text
[from_planet_id, direction_angle, num_ships]
```

Execution does not choose targets or rank actions. It performs final mechanical validation:

- source planet lookup,
- moving-target aim calculation,
- available ship clamping,
- duplicate source commitment tracking,
- dropping invalid or unaimable moves.

## Execution Flow

`intents_to_moves(intents, gs)` processes intents in order.

For each intent:

1. Look up the source planet through `gs.planet_by_id`.
2. Drop the intent if the source planet is missing.
3. Call `aim_angle(...)` using the source, target id, orbiting planet ids, angular velocity, and intended ship count.
4. Drop the intent if no verified angle is found.
5. Compute ships still available from that source after earlier emitted moves.
6. Clamp the intended ship count to available ships.
7. Drop the move if the clamped ship count is zero.
8. Emit `[from_planet_id, angle, send]`.
9. Record the emitted ship count in `already_committed`.

## Contract With Strategy

Strategy is expected to:

- choose source and target planet ids,
- choose intended ship counts,
- order intents by priority,
- avoid obvious over-commitment during planning.

Execution is expected to:

- preserve the strategy order,
- emit only mechanically valid move tuples,
- prevent final over-sending from a repeated source,
- drop intents that cannot be aimed safely.

Execution does not currently send diagnostics back to strategy.

## Contract With Geometry

Execution delegates aiming to the geometry layer.

`aim_angle(...)` returns:

- a direction angle when a hit is verified,
- `None` when the current geometry layer cannot verify a safe hit.

Execution treats `None` as a dropped move. It does not try alternate targets or lower-level path repair in the same turn.

## Design Rationale

The execution layer is intentionally narrow. It protects the environment contract without hiding strategic policy inside final move conversion.

This keeps responsibilities separate:

- strategy owns intent quality,
- geometry owns aiming correctness,
- execution owns final move validity.

That boundary makes future experiments easier to interpret. A change to strategic ranking should not also change move validation behavior unless explicitly planned.

## Constraints

- Do not add target selection or scoring to execution.
- Do not let execution silently create new strategic alternatives when an intent fails.
- Keep final ship clamping because repeated sources can still appear after strategy-level commitment tracking.
- Treat execution diagnostics, retries, or feedback loops as explicit future hypotheses.
- Preserve the environment move tuple contract from [[Orbit Wars Agent Interface And Local Testing]].

## Known Limits

- Dropped moves are silent.
- Strategy does not learn within the same turn when an intent is dropped by geometry.
- Execution uses the intended ship count when computing the aim angle, then may clamp the emitted ship count afterward.
- The layer does not validate ownership beyond resolving the source id in the current planet map; strategy is expected to provide owned source ids.
- There is no replay/log artifact that summarizes execution drops.

## Open Questions

- Should execution return diagnostics alongside moves during local testing?
- Should clamping happen before aim calculation so angle uses the actual emitted ship count?
- Should failed aim attempts trigger a same-turn fallback target or remain a future strategy concern?
- Should invalid or dropped intents be counted in experiment summaries?
