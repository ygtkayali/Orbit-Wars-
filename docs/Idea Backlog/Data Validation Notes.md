# Data Validation Notes

Status: [[status-draft]]
Parent: [[../Main Hubs/Data Hub]]
Related: [[Data Inventory]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Submission And Monitoring Workflow]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars observation parsing, local simulation checks, replay/log checks, and competition-runtime diagnostics.

## Required Checks

- Row count checks: Validate 20-40 planets at game start, active comets after spawn turns, and expected player count for 1v1 or 4p games.
- Primary key uniqueness: Planet ids and fleet ids should be unique within an observation.
- Target missingness: Final rewards/status are only available after a completed episode.
- Feature missingness: Agent should tolerate missing optional fields with safe defaults where allowed.
- Type parsing: Convert raw planet rows to `Planet(*p)` and fleet rows to `Fleet(*f)` only after checking shape.
- Date/time parsing: Not applicable except submission/log timestamps.
- Duplicate rows: Detect repeated planet or fleet ids in parsed observations.
- Leakage-sensitive columns: Distinguish legal predictive fields (`initial_planets`, `angular_velocity`, comet paths) from post-episode future action traces.
- Train/validation overlap: If learning from generated games, separate seed ranges or replay sets by experiment.
- Train/test distribution drift: Compare local seed behavior against ladder replay behavior when enough episodes exist.

## Current Findings

| Check | Result | Artifact | Decision |
| --- | --- | --- | --- |
| Local environment import | pass | `base` conda env | `kaggle-environments==1.29.1` installed and importable. |
| Baseline syntax | pass | `orbit-wars/main.py` | `python3 -m py_compile orbit-wars/main.py` passed. |
| 1v1 local smoke test | pass | `orbit-wars/main.py` | Seed 42 and seed batch 0-4 completed against `random` with all statuses `DONE`. |
| 4p local smoke test | pass | `orbit-wars/main.py` | Seed 42 completed against three `random` agents with all statuses `DONE`. |
| Agent validation episode | unclear | none yet | First submission must pass self-play validation before ladder evaluation. |
| Timeout budget | unclear | none yet | Keep per-turn logic under `actTimeout=1` second and watch `remainingOverageTime`. |

## Open Risks

- Need a stable local regression command or script for repeated seed batches.
- Need a replay/log review checklist once the first submission produces episodes.
