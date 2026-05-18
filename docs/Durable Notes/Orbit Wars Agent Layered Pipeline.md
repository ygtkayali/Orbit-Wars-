# Orbit Wars Agent Layered Pipeline

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[state]], [[geometry]], [[analysis]], [[strategy]], [[execution]]
Related: [[Orbit Wars Hybrid Agent Architecture]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Improvement Pipeline Process]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `main.py`
Priority: [[priority-high]]

---

## Subject

Current implemented Orbit Wars agent pipeline in `main.py`.

The current `main.py` is the best known agent version and is the source of truth for this note. The agent is organized as five responsibility layers: state, geometry, analysis, strategy, and execution. Future ideas should use this structure as the baseline before applying the improvement pipeline.

## Current Layer Shape

| Layer | Responsibility | Current implementation |
| --- | --- | --- |
| State | Normalize the raw observation into typed game state views. | `GameState` parses dict-like or object-like observations, builds planet/fleet collections, filters comets out of normal planet groups, tracks orbiting planet ids, and exposes turn state. |
| Geometry | Compute movement, orbit prediction, sun collision, and target aiming. | `distance`, `angle_to`, `fleet_speed`, `travel_time`, `orbit_position`, `crosses_sun`, `swept_circle_hit`, `first_hit_turn`, and `aim_angle`. |
| Analysis | Compute tactical quantities used by strategy. | Effective garrison, inbound friendly/enemy ships, planet value, surplus ships, and threat level. |
| Strategy | Choose intents by game stage and coordinate ship commitments. | Early expansion, mid reinforcement plus attack, late reinforcement/attack/consolidation, target scoring, risk penalties, committed ship tracking, and target deduplication. |
| Execution | Convert strategic intents into valid game moves. | `intents_to_moves` resolves source planets, computes aim angle, clamps ship counts, drops unaimable moves, and returns `[from_planet_id, angle, ships]`. |

## Decided Design

- `main.py` is currently the best-version submission artifact.
- The agent keeps mechanics and strategy separated even inside the single-file submission form.
- `GameState` is the only layer that reads raw observations.
- Strategy emits `Intent` objects instead of direct move tuples.
- Execution owns final mechanical validation and move emission.
- Geometry owns moving-target aiming and sun avoidance.
- Analysis functions stay small and reusable so strategy can combine them in different scoring rules.

## Current Strategy Behavior

Early game:
- Targets neutral and enemy planets together.
- Uses zero retention floor.
- Applies low enemy-awareness pressure.
- Scores candidates by production value, required ships, travel time, and risk.

Mid game:
- Reinforces threatened owned planets first.
- Then attacks enemy and neutral planets.
- Uses a higher retention floor and medium enemy awareness.

Late game:
- Reinforces threatened owned planets.
- Prioritizes enemy attacks.
- Consolidates surplus ships toward owned planets near enemy positions when useful before turn 500.

## Important Implementation Details

- Orbiting planets are detected from `initial_planets` using `ROTATION_RADIUS_LIMIT`.
- `aim_angle` first tries iterative predicted arrival timing, then scans a turn window.
- Moving target collision uses swept-circle detection rather than only endpoint distance.
- Sun crossing is checked during simulated fleet movement.
- Capture need accounts for target future production, friendly inbound support, planned support, and scaled enemy inbound pressure.
- `select_target_intents` tracks committed ships per source and targeted planets to avoid over-allocation.

## Constraints

- This note documents the current best system; it is not approval to change strategy.
- New ideas should start from `docs/Durable Notes/Orbit Wars Improvement Pipeline Process.md`.
- One hypothesis should be tested at a time against the current `main.py` baseline.
- Durable promotion should not imply the experiment log has a full comparison row unless that row is actually recorded.

## Open Questions

- Should the modular `orbit-wars/*.py` files be treated as source of truth, or is root `main.py` the only source until packaging is formalized?
- Should the current best version get a retrospective experiment-log row, or should the log only track future controlled comparisons?
- Which layer should own feedback from dropped execution moves: strategy scoring or execution diagnostics?
