# Data Inventory

Status: [[status-draft]]
Parent: [[../Main Hubs/Data Hub]]
Related: [[Data Validation Notes]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Submission And Monitoring Workflow]], [[Orbit Wars Artifact Index]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars observation, replay, log, and evaluation data sources.

## Source Datasets

| Dataset | Path or Source | Version | Grain | Target Available | Notes |
| --- | --- | --- | --- | --- | --- |
| Live observation | `obs` passed into `agent(obs)` | `kaggle-environments>=1.28.0` | one player turn | no direct target during action | Contains planets, fleets, player id, angular velocity, initial planets, comet data, comet ids, and remaining overage time. |
| Local episodes | `kaggle_environments.make("orbit_wars", configuration={"seed": ...}, debug=True)` | local environment version | one game | yes, final rewards/status | Use seeded games for regression checks and basic bot comparisons. |
| Kaggle validation episode | Kaggle submission flow | competition runtime | one validation game | pass/error status | Submission plays copies of itself before joining ladder. Logs are downloadable on error. |
| Ladder episodes | `kaggle competitions episodes <SUBMISSION_ID>` and replay/log commands | competition runtime | one evaluated game | yes, win/loss/draw and rating update context | Ongoing evaluation against similarly rated submissions. |
| Replays | `kaggle competitions replay <EPISODE_ID>` | competition runtime | full game trajectory | yes, after episode | Useful for post-game analysis, visualization, and failure diagnosis. |
| Agent logs | `kaggle competitions logs <EPISODE_ID> <agent_index>` | competition runtime | one agent's episode log | indirect | Useful for validation errors and behavior debugging. |

## Entity And Key Definitions

- Primary row grain: For live policy decisions, one observation per agent turn. For analysis, likely one row per turn, planet-turn, fleet-turn, or episode depending on artifact.
- Entity identifiers: `player`, planet id, fleet id, comet planet id, submission id, episode id, local seed.
- Time columns: Game step/turn, comet `path_index`, local run timestamp, submission timestamp.
- Target column: No static target. Evaluation targets are final reward/status, win/loss/draw, final ship total, and ladder rating movement after episodes.
- Prediction key: Not applicable. Agent action key is `[from_planet_id, direction_angle, num_ships]`.

## Split And Evaluation Context

- Train source: Unclear. If learning is introduced, use generated local simulations and downloaded replays/logs.
- Validation source or strategy: Seeded local games against fixed baselines and self-play; Kaggle validation episode for submission health.
- Test or prediction source: Kaggle ladder episodes after submission.
- Official metric: Ladder skill rating with `mu` and `sigma`; only episode outcome matters.
- Local proxy metric: Win rate, final ship total, survival/elimination, planet control over time, invalid-action count, timeout/error status.

## Data-Use Constraints

- Privacy constraints: None identified from competition data.
- Security constraints: Submission must be safe for Kaggle execution and respect timeout constraints.
- External sharing constraints: Follow Kaggle competition rules and accepted terms.
- Columns excluded from modeling: Do not use post-hoc replay-only future opponent actions in live-agent decisions.

## Open Questions

- Exact local folder convention for replays, logs, and submission archives is not decided.
- Need confirm whether downloaded ladder replays may be used to train or tune future agents under competition rules.
