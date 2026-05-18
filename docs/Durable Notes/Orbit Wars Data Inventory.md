# Orbit Wars Data Inventory

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[analysis]], [[execution]]
Related: [[Orbit Wars Game State Observation Model]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Local Comparison Harness]], [[Orbit Wars Submission And Monitoring Workflow]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars observation, replay, log, and evaluation data sources.

---

## Subject

Current inventory of Orbit Wars data sources used by the agent, local comparison loop, Kaggle validation, and future replay analysis.

This note is active context for documentation catch-up. It records available data sources and their intended use; it does not approve a training pipeline or replay-learning strategy.

## Source Datasets

| Dataset | Path or Source | Version | Grain | Target Available | Notes |
| --- | --- | --- | --- | --- | --- |
| Live observation | `obs` passed into `agent(obs)` | `kaggle-environments>=1.28.0` | one player turn | no direct target during action | Contains planets, fleets, player id, angular velocity, initial planets, comet data, comet ids, and remaining overage time. |
| Local episodes | `kaggle_environments.make("orbit_wars", configuration={"seed": ...}, debug=True)` | local environment version | one game | yes, final rewards/status | Use seeded games for regression checks and bot comparisons. |
| Local comparison runs | `test_agent.py` | project harness | seed pair / game | yes, reward/status and final non-comet ship totals | Current improvement-pipeline comparison surface. |
| Kaggle validation episode | Kaggle submission flow | competition runtime | one validation game | pass/error status | Submission plays copies of itself before joining ladder. Logs are downloadable on error. |
| Ladder episodes | `kaggle competitions episodes <SUBMISSION_ID>` and replay/log commands | competition runtime | one evaluated game | yes, win/loss/draw and rating update context | Ongoing evaluation against similarly rated submissions. |
| Replays | `kaggle competitions replay <EPISODE_ID>` | competition runtime | full game trajectory | yes, after episode | Useful for post-game analysis, visualization, and failure diagnosis. |
| Agent logs | `kaggle competitions logs <EPISODE_ID> <agent_index>` | competition runtime | one agent's episode log | indirect | Useful for validation errors and behavior debugging. |

## Entity And Key Definitions

- Live policy grain: one observation per agent turn.
- Analysis grain: one game, turn, planet-turn, fleet-turn, or episode depending on artifact.
- Entity identifiers: `player`, planet id, fleet id, comet planet id, submission id, episode id, local seed.
- Time columns: game step/turn, comet `path_index`, local run timestamp, submission timestamp.
- Agent action key: `[from_planet_id, direction_angle, num_ships]`.
- Evaluation targets: final reward/status, win/loss/draw, final ship total, comparison win percentage, and ladder rating movement after episodes.

## Split And Evaluation Context

Train source:
- unclear until learning work is explicitly planned.
- possible future sources include generated local simulations and downloaded replays/logs if allowed by competition rules.

Validation source:
- seeded local games against fixed baselines,
- self-play validation after Kaggle submission,
- ladder evidence after accepted submissions.

Test or prediction source:
- Kaggle ladder episodes after submission.

Official metric:
- ladder skill rating with `mu` and `sigma`,
- rating updates depend on episode outcome.

Local proxy metrics:
- win percentage,
- final ship delta,
- survival or elimination,
- planet control over time,
- invalid-action count,
- timeout or error status.

## Data-Use Constraints

- No privacy constraint is currently identified from competition data.
- Submission artifacts must be safe for Kaggle execution and respect timeout constraints.
- External sharing and replay use must follow Kaggle competition rules and accepted terms.
- Live-agent decisions must not use post-hoc replay-only future opponent actions.
- Learning from downloaded ladder replays remains unresolved until competition-rule compliance is checked.

## Current Gaps

- Exact local folder convention for replays, logs, and submission archives is not decided.
- Training-data policy is not decided.
- Replay/log artifact retention policy is not decided.
- Local comparison output is currently printed, not persisted as structured data.

## Open Questions

- May downloaded ladder replays be used to train or tune future agents under competition rules?
- Should local comparison runs write durable CSV or markdown artifacts?
- Should replay and log folders be gitignored, archived, or summarized only?
- What is the minimum evidence needed before creating a data pipeline for phase 2 ML work?
