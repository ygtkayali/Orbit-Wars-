# Orbit Wars Stage Strategy And Target Selection

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[strategy]]
Related: [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Tactical Analysis Model]], [[Orbit Wars Moving Target Geometry And Aiming]], [[Orbit Wars Hybrid Agent Architecture]], [[Orbit Wars Improvement Pipeline Process]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `main.py`
Priority: [[priority-high]]

---

## Subject

Current implemented stage strategy and target-selection behavior for Orbit Wars.

This note documents the strategy layer in the current best `main.py`. It is the main reference for future ideas that change expansion, attack, reinforcement, risk scoring, game-stage behavior, or ship allocation.

## Current Design

Strategy receives a normalized `GameState` and returns a list of `Intent` objects.

An `Intent` contains:

- `from_planet_id`,
- `target_planet_id`,
- `num_ships`,
- `priority`.

The strategy layer does not emit final move tuples. Execution converts intents into `[from_planet_id, angle, ships]` only after geometry verifies a usable launch angle.

## Game Stages

The current stage boundaries are:

- early: turns `0-99`,
- mid: turns `100-349`,
- late: turns `350-499`.

`plan_assignments(gs)` routes to the stage planner:

- `_assignments_early(gs)`,
- `_assignments_mid(gs)`,
- `_assignments_late(gs)`.

Retention floors currently increase by stage:

- early: `RETENTION_EARLY = 0`,
- mid: `RETENTION_MID = 20`,
- late: `RETENTION_LATE = 30`.

## Target Selection

`select_target_intents(...)` builds target options, scores them, then chooses the best non-conflicting intents.

For each target:
- choose the nearest source candidates,
- compute ships available after committed ships and retention floor,
- compute capture need from projected target strength,
- subtract friendly inbound and planned support,
- add scaled enemy inbound pressure,
- iterate capture need until travel time and required ships stabilize,
- score the resulting option.

The current selector limits work with:

- `MAX_SOURCE_CANDIDATES = 8`,
- `MAX_TARGET_INTENTS = 8`.

## Target Scoring

The target score combines:

- production value over turns remaining,
- neutral ownership bonus,
- required ships,
- travel turns,
- source threat penalty,
- target risk penalty.

Risk currently increases for:

- orbiting targets, especially in the opening,
- enemy-owned targets,
- targets stronger than the strongest owned source,
- long travel times,
- captures that consume most of the source planet.

Risk decreases for early stationary neutral targets that are weaker than the strongest source.

## Stage Behavior

Early game:
- considers neutral and enemy planets together,
- uses low enemy awareness,
- emphasizes reachable production value,
- does not retain a fixed ship floor.

Mid game:
- reinforces threatened owned planets first,
- accounts for friendly inbound ships before sending reinforcements,
- then attacks enemy and neutral planets,
- uses medium enemy awareness.

Late game:
- reinforces threatened owned planets first,
- attacks enemy planets,
- uses high enemy awareness,
- consolidates surplus ships toward owned planets near enemy positions when those fleets can land before turn 500.

## Coordination Rules

The strategy layer currently coordinates assignments by:

- tracking ships already committed from each source planet,
- tracking targets already selected in the current planning pass,
- accounting for planned support to targets,
- preferring sorted high-score options,
- preventing a later option from reusing ships that have already been committed.

This prevents the same planet from over-committing and prevents multiple selected intents from redundantly targeting the same planet in the same pass.

## Design Rationale

Orbit Wars strategy depends on timing and resource allocation. The current design keeps stage policy, target scoring, and ship commitments together because these decisions interact.

Reinforcement runs before attacks in mid and late game because preserving owned production can matter more than new captures. Early game keeps the retention floor low because rapid expansion has high remaining-turn value.

The scorer is intentionally heuristic and interpretable so future improvement-pipeline ideas can change one factor at a time and compare measured deltas.

## Constraints

- Strategy should return intents, not final move tuples.
- Strategy should use analysis and geometry-derived concepts, but final aiming remains in execution.
- Keep one strategic hypothesis per experiment.
- Do not bundle stage-boundary, scoring, reinforcement, and consolidation changes into one unmeasured edit.
- Treat retention floors, enemy-awareness weights, risk penalties, and target ordering as separate candidate experiment surfaces unless a future plan explicitly combines them.

## Known Limits

- Stage boundaries are fixed turn cutoffs rather than learned or board-state-sensitive.
- Enemy awareness is a hand-tuned scalar.
- The risk penalty values are heuristic and not separately benchmarked.
- The selector caps source and target candidates, so it may skip a globally better option in unusual boards.
- Late consolidation is simple and does not model all final-score consequences.
- The strategy does not currently receive feedback when execution drops a move because no verified angle exists.

## Open Questions

- Which strategic component should be the first improvement-pipeline candidate: stage boundaries, retention floors, target risk, enemy awareness, reinforcement, or late consolidation?
- Should target selection prefer stronger sources over closer sources in some cases?
- Should execution failures feed back into target scoring on the same turn or only through future experiments?
- Should strategy model comet captures separately from normal planet captures?
- Should the late game optimize final ship count directly instead of using the current consolidation heuristic?
