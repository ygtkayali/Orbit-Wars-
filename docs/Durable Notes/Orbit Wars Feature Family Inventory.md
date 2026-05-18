# Orbit Wars Feature Family Inventory

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[strategy]], [[analysis]], [[geometry]], [[state]], [[execution]]
Related: [[Orbit Wars Current Best Agent Baseline]], [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Stage Strategy And Target Selection]], [[Orbit Wars Tactical Analysis Model]], [[Orbit Wars Moving Target Geometry And Aiming]], [[Orbit Wars Improvement Pipeline Process]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Current and candidate Orbit Wars state features, tactical signals, policy heuristics, and later promoted bot feature families.

---

## Subject

Current feature-family inventory for Orbit Wars agent development.

This note tracks implemented feature families in the current best `main.py`, candidate future families, and directions that should stay as backlog until tested through [[Orbit Wars Improvement Pipeline Process]].

## Current Baseline Family

Current baseline artifact:
- root `main.py`.

Current baseline role:
- active rule-based agent baseline for future experiments.
- documented in [[Orbit Wars Current Best Agent Baseline]].

Current implemented families:

| Family | Purpose | Status | Source Note |
| --- | --- | --- | --- |
| Game-state observation model | Normalize raw observations into typed state, partitions, comet filtering, and orbiting planet ids. | active | [[Orbit Wars Game State Observation Model]] |
| Moving target geometry and aiming | Estimate travel, predict orbiting targets, avoid sun crossing, and verify moving-target hits. | active | [[Orbit Wars Moving Target Geometry And Aiming]] |
| Tactical analysis model | Compute effective garrison, inbound pressure, threat, planet value, and surplus concepts. | active | [[Orbit Wars Tactical Analysis Model]] |
| Stage strategy and target selection | Choose stage-specific intents, score targets, reinforce threatened planets, and track commitments. | active | [[Orbit Wars Stage Strategy And Target Selection]] |
| Intent execution and move validation | Convert intents into final move tuples and drop or clamp invalid moves. | active | [[Orbit Wars Intent Execution And Move Validation]] |
| Local comparison harness | Compare new `main.py` against `old_top_agent.py` with fixed seeds and both sides. | active | [[Orbit Wars Local Comparison Harness]] |

## Candidate Future Families

| Family | Purpose | Status | Notes |
| --- | --- | --- | --- |
| Comet exploitation | Decide when temporary comet planets are worth capturing or launching from. | proposed | Current state model separates comets, but strategy does not yet score comet TTL/path value separately. |
| Execution diagnostics feedback | Count and expose dropped or clamped intents so strategy experiments can learn from execution failures. | proposed | Current execution silently drops unaimable moves. |
| 4-player opponent modeling | Distinguish multiple enemy players rather than grouping all non-player fleets together. | proposed | Current state and analysis use broad enemy groups. |
| Endgame final-score optimization | Directly optimize final ships on planets plus fleets near turn 500. | proposed | Current late consolidation is heuristic. |
| Adaptive stage timing | Replace fixed turn cutoffs with board-state-sensitive stage behavior. | proposed | Current stage boundaries are fixed at 100 and 350. |
| Persistent comparison artifacts | Save local comparison results as structured files. | proposed | Current harness prints results only. |
| Learned strategy scorer | Replace or augment `plan_assignments(gs)` with a model-driven candidate scorer. | proposed | Deferred until phase 2 evidence and data policy are ready. |

## Retired Or Replaced Context

Nearest Planet Sniper was the initial smoke-test anchor and starter policy. It is no longer the current best documented system.

It remains useful historical context only when interpreting early smoke-test rows in [[Experiment Log]].

## Carry-Forward Guidance

- Start new ideas from one candidate family or one active-family weakness.
- Use the current best `main.py` as the baseline unless a later accepted experiment replaces it.
- Keep one hypothesis per experiment.
- Do not bundle multiple feature-family changes unless a task packet explicitly approves a combined test.
- Promote a candidate family only after comparison evidence is recorded.

## Open Questions

- Which candidate family should be tested first after documentation catch-up?
- Should comet exploitation become its own first-class strategy subject before implementation?
- Should execution diagnostics be added before more strategy tuning?
- Should phase 2 ML stay deferred until several heuristic families have controlled results?
