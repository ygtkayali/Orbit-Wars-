# Orbit Wars Tactical Analysis Model

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[analysis]]
Related: [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Game State Observation Model]], [[Orbit Wars Moving Target Geometry And Aiming]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Improvement Pipeline Process]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `main.py`
Priority: [[priority-high]]

---

## Subject

Current implemented tactical analysis model for Orbit Wars.

This note documents the analysis layer in the current best `main.py`. These calculations provide strategy with reusable tactical signals without deciding which action to take.

## Current Design

The analysis layer answers small game-state questions:

- how strong a planet will be when a fleet arrives,
- whether enemy fleets threaten an owned planet,
- how much production value a planet can still provide,
- how many ships a source can spare,
- how many friendly or enemy ships are already inbound to a planet.

Strategy combines these signals into target scoring, reinforcement, and capture decisions.

## Implemented Signals

Effective garrison:
- `effective_garrison(planet, travel_turns)` returns `planet.ships + planet.production * travel_turns`.
- This corrects the static-garrison mistake where a fleet sends only current ships plus one and arrives short after the target produces.

Threat level:
- `threat_level(planet, enemy_fleets, planet_by_id)` estimates net enemy pressure on a planet.
- It only counts enemy fleets moving toward the target and close enough to intersect the planet radius.
- It tracks the earliest estimated arrival and compares total inbound ships against projected garrison.
- Positive values indicate a planet may flip without reinforcement.

Planet value:
- `planet_value(planet, turns_remaining)` returns `planet.production * turns_remaining`.
- This keeps production timing visible to strategy and naturally reduces expansion value late in the game.

Surplus ships:
- `surplus_ships(planet, retention_floor)` returns ships available above a retention floor.
- Current strategy mostly computes availability directly, but the helper preserves the shared concept.

Inbound ships:
- `inbound_friendly_ships(...)` and `inbound_enemy_ships(...)` share `_inbound_ships(...)`.
- Inbound detection checks whether fleet direction points toward the target and whether the line passes within target radius.

## How Strategy Uses It

Current strategy uses analysis signals to:

- compute capture need from future target strength,
- subtract friendly help already inbound or planned,
- add scaled enemy inbound pressure,
- penalize source planets under threat,
- reinforce owned planets before attacking in mid and late game,
- value planets by remaining production opportunity.

The analysis layer does not rank final actions by itself. It provides values that strategy turns into decisions.

## Design Rationale

Orbit Wars rewards timing-sensitive decisions. A planet's current ship count is not enough because production continues during fleet travel, and fleets already in transit can change ownership outcomes.

Separating these calculations from strategy makes later experiments easier:

- a strategy change can reuse the same tactical signals,
- an analysis change can be tested as its own hypothesis,
- future ML features can reuse the same derived quantities.

## Constraints

- Keep analysis functions focused on derived quantities, not final action selection.
- Do not add broad strategy policy inside threat, value, or inbound helpers.
- Treat changes to threat estimation, inbound detection, or effective garrison as their own improvement-pipeline hypotheses.
- Preserve the distinction between implemented signals and proposed future ML features.

## Known Limits

- Inbound detection approximates targeting from fleet direction and radius intersection rather than replaying full moving-target collision.
- Threat level groups all enemy inbound ships together and does not distinguish separate opponents in 4-player games.
- Threat level uses the earliest ETA for projected garrison even when multiple enemy fleets may arrive at different times.
- `planet_value(...)` does not discount by capture cost, travel time, orbital risk, ownership, or opponent response; those adjustments live in strategy scoring.
- `surplus_ships(...)` is available but not the main availability path in current strategy.

## Open Questions

- Should threat level account for friendly inbound ships directly, or should strategy continue handling that separately?
- Should inbound detection use the same swept collision logic as geometry?
- Should analysis expose opponent-specific pressure for 4-player games?
- Which analysis signals should be logged now for future ML feature construction?
