# Model Registry

Status: [[status-draft]]
Parent: [[../Main Hubs/Experiments Hub]]
Related: [[Orbit Wars Strategy And Feature Ideas]], [[Current Feature Families]], [[Orbit Wars Agent Interface And Local Testing]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars agent policy families, training assumptions, and selection decisions.

## Baseline Model

- Model family: Rule-based heuristic baseline, currently the competition-provided Nearest Planet Sniper in `orbit-wars/main.py`.
- Library: Python standard library plus `kaggle_environments.envs.orbit_wars` helpers.
- Hyperparameters: Capture threshold, ship reserve, value weights, sun-safety margin, comet value threshold.
- Target treatment: Not applicable.
- Early stopping: Not applicable.
- Selection criterion: Valid local execution, no timeout/errors, improved local outcome against fixed baselines, and ladder rating movement after submission.

## Candidate Models

| Model | Purpose | Status | Evidence | Notes |
| --- | --- | --- | --- | --- |
| Nearest planet sniper | Minimal capture baseline | smoke_tested | `orbit-wars/main.py`; local seeds | Sends enough ships to nearest non-owned planet. Local smoke tests pass; still needs sun and movement safety improvements. |
| Value-based heuristic | Stronger deterministic baseline | proposed | game rules | Score targets by production, garrison, travel time, collision risk, and ownership. |
| Defensive reactive policy | Protect owned production base | proposed | game rules | Requires incoming fleet and combat simulation. |
| Comet opportunist policy | Exploit temporary production and launch points | proposed | game rules | Must avoid departing comets and late-game stranded ships. |
| Search/planning policy | Simulate candidate moves over short horizons | unclear | none | Higher complexity and timeout risk under 1 second per turn. |
| Learned policy or value model | Tune decisions from simulations/replays | unclear | none | Requires data pipeline and rule-compliance review before use. |

## Selected Model

- Current selected model: Nearest Planet Sniper baseline for initial local anchor.
- Selection evidence: Competition-provided starter agent exists at `orbit-wars/main.py`; local smoke tests completed against `random`.
- Limitations: No replay corpus or Kaggle validation result yet; the policy ignores sun collisions, moving targets, comets, defense, and over-targeting.
- Follow-up: Package or copy the agent as root-level `main.py` before Kaggle submission, then record validation episode status.
