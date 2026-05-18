# Orbit Wars Hybrid Agent Architecture

Status: [[status-active]]
Type: [[design-note]]
Tags: [[strategy]], [[analysis]], [[execution]]
Related: [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Competition Overview And Evaluation]], [[Orbit Wars Improvement Pipeline Process]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `main.py`
Project Subjects: [[Orbit Wars Agent Layered Pipeline]]
Priority: [[priority-high]]

---

## Design Scope

Architecture for developing Orbit Wars agents in two phases:

- a rule-based foundation that handles deterministic mechanics and baseline strategy,
- a later ML-driven strategy layer that can replace or augment heuristic assignment scoring.

This note documents the current architectural direction. It does not approve phase 2 ML work by itself.

## Current Status

Decided:
- The current best agent is a rule-based layered agent in `main.py`.
- Deterministic mechanics belong in code, not in a learned model.
- `plan_assignments(gs)` is the current strategy entry point and the likely future ML handoff.
- Geometry and execution should remain rule-based even if strategy becomes learned.

Proposed:
- Phase 2 can replace or augment `plan_assignments(gs)` with a learned scorer or policy.
- Analysis outputs can become model features when there is enough replay or self-play evidence.

Unclear:
- The threshold for starting ML work.
- Whether phase 2 should use imitation learning, self-play RL, or a lightweight value model.
- Whether model inference can fit inside the per-turn action budget.

## Chosen Design

The agent is structured around a stable mechanics foundation and a swappable strategy layer.

Mechanics stay rule-based:
- observation parsing,
- orbit prediction,
- fleet speed and travel time,
- sun avoidance,
- collision-aware aiming,
- effective garrison and inbound ship accounting,
- final move validation.

Strategic judgment is isolated in the assignment planner:
- candidate source-target scoring,
- game-stage policy,
- risk penalties,
- enemy-awareness scaling,
- reinforcement priority,
- late-game consolidation.

This lets the agent improve in phase 1 through interpretable heuristics while preserving a clear phase 2 integration point.

## Rationale

Orbit Wars mechanics have deterministic answers. Hand-coded mechanics prevent avoidable losses from missed moving targets, sun crossings, invalid launches, and underestimating production during travel.

Strategic choices do not have a single correct answer. Target value, resource allocation, opponent behavior, and stage timing are context-sensitive and may eventually benefit from learned scoring.

The architecture therefore keeps correctness-oriented code below strategy and leaves strategic ranking as the main experimentation surface.

## Current Technical Shape

The current `main.py` implements:

- `GameState` as the raw-observation boundary,
- pure geometry helpers for distance, angle, speed, travel time, orbit prediction, sun checks, and collision-aware aiming,
- analysis helpers for effective garrison, inbound ships, threat, value, and surplus,
- `Intent` as the stable strategy-to-execution contract,
- `plan_assignments(gs)` as the strategy entry point,
- `intents_to_moves(intents, gs)` as the final move converter.

The current phase 1 strategy is heuristic:

- early game expands aggressively with a low retention floor,
- mid game reinforces threatened owned planets before attacking,
- late game attacks enemy planets and consolidates ships where useful,
- all stages account for committed ships and already-targeted planets.

## Future ML Seam

The intended seam is `plan_assignments(gs)`.

A future learned strategy should consume candidate assignments and game-state features, then return the same `Intent` structure used today. The execution layer should not need to know whether the intent came from hand-tuned heuristics or a model.

Candidate future feature sources:
- effective garrison and capture need,
- target production value,
- travel time and orbital status,
- inbound friendly and enemy ships,
- source threat,
- stage and turns remaining,
- target risk components.

## Constraints

- Do not move ML logic into geometry or execution.
- Do not make ML work a prerequisite for continuing phase 1 heuristic improvements.
- Do not change the `Intent` contract casually; it is the stable boundary between strategy and execution.
- New strategic changes should still follow the improvement pipeline: one hypothesis, baseline snapshot, bounded implementation, comparison, disposition.

## Alternatives Considered

- Fully rule-based forever: simpler and interpretable, but may plateau on target valuation and opponent adaptation.
- End-to-end learned policy: flexible, but wastes learning capacity on deterministic mechanics and increases invalid-action risk.
- Model in execution: rejected because execution should preserve mechanical validity rather than strategic judgment.

## Impacted Project Subjects

- [[Orbit Wars Agent Layered Pipeline]]
- [[Orbit Wars Improvement Pipeline Process]]
- [[Orbit Wars Agent Interface And Local Testing]]

## Open Questions

- What local result threshold should trigger phase 2 exploration?
- Which phase 1 analysis outputs should be logged now to make later ML easier?
- Should `plan_assignments(gs)` return diagnostics in addition to intents before ML work begins?
- How should dropped execution moves be surfaced for strategy feedback?
