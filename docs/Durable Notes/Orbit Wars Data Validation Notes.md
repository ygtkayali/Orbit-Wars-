# Orbit Wars Data Validation Notes

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[analysis]], [[execution]]
Related: [[Orbit Wars Data Inventory]], [[Orbit Wars Game State Observation Model]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Local Comparison Harness]], [[Orbit Wars Submission And Monitoring Workflow]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars observation parsing, local simulation checks, replay/log checks, and competition-runtime diagnostics.

---

## Subject

Current validation checks and known validation state for Orbit Wars data, observations, local runs, and competition-runtime artifacts.

This note records validation expectations and known findings. It does not replace the experiment log or prove strategy improvement by itself.

## Required Checks

Observation structure:
- Validate expected planet count at game start.
- Validate active comets after spawn turns when comet behavior is under review.
- Validate expected player count for 1v1 or 4-player games.
- Check that planet ids and fleet ids are unique within an observation.
- Convert raw planet rows to `Planet(*p)` and fleet rows to `Fleet(*f)` only after shape assumptions are clear.

Agent robustness:
- Agent should tolerate missing optional fields with safe defaults where allowed.
- Final rewards and statuses are only available after a completed episode.
- Agent should avoid invalid move lists and obvious timeout risk.
- Watch timeout and overage behavior when logic grows.

Data leakage:
- Legal live fields include `initial_planets`, `angular_velocity`, current planets, current fleets, comet fields, and current player id.
- Post-episode future actions from replays must not be used in live-agent decisions.
- If learning from generated games begins, seed ranges or replay sets should be separated by experiment.

Distribution drift:
- Compare local seeded behavior against ladder replay behavior once enough ladder episodes exist.
- Treat Kaggle validation as runtime health evidence, not local strategic improvement proof.

## Current Findings

| Check | Result | Artifact | Decision |
| --- | --- | --- | --- |
| Local environment import | pass | `base` conda env | `kaggle-environments==1.29.1` installed and importable. |
| Baseline syntax | pass | `orbit-wars/main.py` | `python3 -m py_compile orbit-wars/main.py` passed. |
| 1v1 local smoke test | pass | `orbit-wars/main.py` | Seed 42 and seed batch 0-4 completed against `random` with all statuses `DONE`. |
| 4p local smoke test | pass | `orbit-wars/main.py` | Seed 42 completed against three `random` agents with all statuses `DONE`. |
| Local comparison harness | exists | `test_agent.py` | Default comparison is `main.py` vs `old_top_agent.py`, 50 seeds x 2 sides. |
| Agent validation episode | unclear | none yet | First or next submission must pass self-play validation before ladder evaluation. |
| Timeout budget | unclear | none yet | Keep per-turn logic under `actTimeout=1` second and watch `remainingOverageTime`. |

## Validation Relationship To Pipeline

Validation checks answer whether an artifact can run and whether its inputs/outputs are well formed.

Improvement-pipeline comparison answers whether a new agent version improved against the saved baseline.

Do not collapse these:
- a valid run can still be strategically worse,
- a smoke test can pass without proving improvement,
- a Kaggle validation episode can pass without proving ladder strength.

## Open Risks

- Current best root `main.py` still needs an explicitly recorded controlled comparison result if it will anchor the next idea.
- Replay/log review checklist is not yet defined for Kaggle episodes.
- Timeout margin is not measured beyond successful local execution.
- 4-player validation is smoke-tested but not part of the default comparison harness.
- Observation-shape assumptions are documented but not enforced by dedicated tests.

## Open Questions

- Should `test_agent.py` persist validation and comparison results to a file?
- Should there be a small parser validation script for observation rows before future ML work?
- Should timeout/overage metrics be logged during local comparison runs?
- Should 4-player checks become required before each Kaggle submission?
