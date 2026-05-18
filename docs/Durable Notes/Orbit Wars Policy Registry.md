# Orbit Wars Policy Registry

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[strategy]], [[analysis]]
Related: [[Orbit Wars Current Best Agent Baseline]], [[Orbit Wars Feature Family Inventory]], [[Orbit Wars Hybrid Agent Architecture]], [[Orbit Wars Stage Strategy And Target Selection]], [[Orbit Wars Local Comparison Harness]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars agent policy families, training assumptions, selection decisions, and future model candidates.

---

## Subject

Current registry of Orbit Wars policy families and model directions.

This note tracks the selected current policy, candidate future policy families, and evidence requirements for changing the selected policy.

## Selected Policy

Selected policy:
- current rule-based layered agent in root `main.py`.

Status:
- active current best baseline.

Selection basis:
- user has identified current `main.py` as the best available version.
- documentation catch-up treats `main.py` as the source of truth.
- controlled future experiments should compare against this baseline through [[Orbit Wars Local Comparison Harness]].

Core policy components:
- state parser and ownership partitions,
- moving-target geometry and sun-safe aiming,
- tactical analysis signals,
- stage-based target selection,
- intent execution and move validation.

## Policy Families

| Policy Family | Purpose | Status | Evidence | Notes |
| --- | --- | --- | --- | --- |
| Nearest Planet Sniper | Minimal starter capture policy. | historical | early smoke tests | Starter anchor only; no longer current best. |
| Rule-based layered agent | Current active heuristic policy. | selected | current `main.py`; documentation catch-up | Uses state, geometry, analysis, strategy, and execution layers. |
| Value-based heuristic tuning | Improve target scoring, risk penalties, retention floors, and enemy awareness. | proposed | game rules and current strategy note | Should be tested one hypothesis at a time. |
| Defensive reactive policy | Improve reinforcement and threat response. | proposed | tactical analysis model | Needs controlled comparison against current baseline. |
| Comet opportunist policy | Capture or avoid temporary comet opportunities based on TTL/path value. | proposed | game rules and state model | Requires explicit comet feature design before implementation. |
| Endgame optimizer | Improve final-turn ship count and useful fleet placement. | proposed | current late-game heuristic limits | Should account for final score and landing before turn 500. |
| Search/planning policy | Simulate candidate moves over short horizons. | unclear | none | Higher complexity and timeout risk under one second per turn. |
| Learned policy or value model | Tune assignment decisions from simulations or replays. | proposed_deferred | hybrid architecture note | Requires data policy, feature logging, and runtime budget review. |

## Selection Criteria

A future policy should replace the selected baseline only when:

- the hypothesis is documented before implementation,
- the previous baseline is snapshotted,
- the change is bounded to the approved policy surface,
- local comparison is run against the intended baseline,
- win percentage and average ship delta are recorded,
- errors are zero or explicitly explained,
- the disposition is recorded in [[Experiment Log]].

Kaggle validation or ladder evidence can supplement selection, but should not replace the local comparison gate for improvement-pipeline disposition.

## Current Hyperparameter Surfaces

Current rule-based policy exposes several tunable surfaces:

- retention floors by stage,
- stage boundaries,
- enemy-awareness scaling,
- target risk penalties,
- source candidate limits,
- target intent limits,
- orbiting-target risk,
- travel-time penalties,
- late-game consolidation behavior.

These are policy surfaces, not independent models. Changes should still be tested as bounded hypotheses.

## Deferred ML Assumptions

Before ML policy work begins, the project needs:

- clearer data-use rules for downloaded replays,
- structured comparison artifacts or logged features,
- runtime budget checks,
- a stable candidate-action representation,
- a decision on whether to train from self-play, imitation data, or value estimates.

`plan_assignments(gs)` remains the intended seam for future learned scoring.

## Open Questions

- Which proposed policy family should be tested first after documentation catch-up?
- Should strategy tuning begin with retention floors, target risk, enemy awareness, or execution diagnostics?
- What evidence threshold should promote a policy when win-rate deltas are near the noise floor?
- Should ML remain deferred until several heuristic policy families have controlled results?
