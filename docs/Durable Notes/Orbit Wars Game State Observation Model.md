# Orbit Wars Game State Observation Model

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[state]]
Related: [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Moving Target Geometry And Aiming]], [[Orbit Wars Improvement Pipeline Process]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `main.py`
Priority: [[priority-high]]

---

## Subject

Current implemented game-state model for Orbit Wars observations.

This note documents the state layer in the current best `main.py`. It defines the normalized fields and partitions that geometry, analysis, strategy, and execution depend on.

## Current Design

`GameState` is the only layer that reads raw observations.

It accepts both dict-like and object-like observations, then converts environment arrays into typed `Planet` and `Fleet` records from the Kaggle Orbit Wars environment. Downstream layers receive a `GameState` instance and should not access raw observation fields directly.

## Observation Boundary

The current parser reads:

- `player`,
- `step`,
- `angular_velocity`,
- `comet_planet_ids`,
- `initial_planets`,
- `planets`,
- `fleets`.

It uses this access pattern:

- dict observations use `obs.get(...)`,
- object observations use `getattr(obs, field, default)`.

This keeps the rest of the agent insulated from minor observation-shape differences.

## Normalized Fields

`GameState` exposes:

- `player` — current agent player id,
- `turn` — current environment step,
- `turns_remaining` — `TOTAL_TURNS - turn`,
- `angular_velocity` — orbiting planet rotation rate,
- `comet_planet_ids` — ids currently representing comets,
- `initial_planets` — typed initial planet records,
- `initial_planet_by_id` — lookup table for initial planets,
- `planets` — typed current planet and comet records,
- `planet_by_id` — lookup table for current planets,
- `fleets` — typed current fleet records.

## Partitioned Views

The state layer also provides filtered views:

- `my_planets`,
- `enemy_planets`,
- `neutral_planets`,
- `comets`,
- `my_fleets`,
- `enemy_fleets`.

Comets are excluded from `my_planets`, `enemy_planets`, and `neutral_planets`. They are exposed separately through `comets`.

This matters because comets have temporary board lifetime and should not automatically behave like normal durable planets in strategy.

## Orbiting Planet Detection

`orbiting_planet_ids` is derived from `initial_planets`.

A planet is treated as orbiting when:

```text
distance_from_sun + planet.radius < ROTATION_RADIUS_LIMIT
```

This uses initial positions rather than current positions, because current positions change as planets rotate. Geometry uses this set to decide whether future positions should be predicted by rotation or treated as static.

## Design Rationale

The state layer turns volatile environment data into a stable internal contract.

That contract lets:

- geometry predict orbits without reparsing observations,
- analysis inspect typed planets and fleets,
- strategy reason over already-filtered ownership groups,
- execution resolve source and target ids through `planet_by_id`.

Keeping this responsibility centralized reduces duplicated parsing logic and prevents subtle disagreement between layers.

## Constraints

- Raw observation access belongs in `GameState` only.
- Downstream layers should consume normalized fields, not raw arrays.
- Comets should remain separate from normal owned, enemy, and neutral planet lists unless a later hypothesis explicitly changes comet handling.
- Orbiting status should be derived from initial planet geometry, not transient current coordinates.
- Changes to parser fields or partitions should be treated as state-layer experiments, not incidental strategy edits.

## Known Limits

- `turn` currently reads from `step`; compatibility with other environment field names is not documented in code.
- The state model stores comet records but does not expose comet lifetime/path features beyond membership in `comet_planet_ids`.
- `enemy_fleets` includes every non-player fleet, which is appropriate for 1v1 and broad 4-player threat awareness but does not distinguish individual opponents.

## Open Questions

- Should `GameState` expose opponent-specific fleet and planet groupings for 4-player games?
- Should comet path and remaining lifetime become normalized state fields?
- Should state cache per-planet distance to sun or orbital radius for reuse?
- Should turn extraction support additional observation field names beyond `step`?
