# Start A New Data Science Project

Status: [[status-draft]]
Parent: [[project-hub]]
Related: [[Orbit Wars Competition Overview And Evaluation]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Submission And Monitoring Workflow]], [[Data Inventory]], [[Current Feature Families]], [[Model Registry]], [[Experiment Log]], [[Orbit Wars Artifact Index]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: First-pass setup checklist for the Orbit Wars bot-development project.

## Project Definition

- Project name: Orbit Wars
- Business or competition objective: Build and iterate AI agents for a Kaggle multi-agent 1v1 or 4-player FFA game.
- Prediction target: Not a supervised prediction target. The agent returns fleet-launch actions each turn.
- Evaluation metric: Kaggle ladder skill rating modeled as Gaussian `N(mu, sigma^2)`; only win/loss/draw updates rating, not margin of victory.
- Success threshold: Unclear. Initial practical threshold is a locally valid agent that survives validation episodes and improves ladder rating over baseline submissions.
- Main audience: Project owner and coding agents working on local bot strategy, testing, and submission workflow.
- Current phase: New project setup and competition-reference capture.

## Data Setup

- Raw data location: No static training dataset identified yet. Primary input is per-turn observation data from `kaggle_environments.envs.orbit_wars`.
- Dataset version: Orbit Wars environment from `kaggle-environments>=1.28.0`.
- Train/test split source: Not applicable yet. Local seeds and replay episodes can become evaluation samples.
- Known identifiers: `player`, planet ids, fleet ids, comet planet ids, submission ids, episode ids.
- Target availability: Episode reward/status and final ship totals are available after local or ladder games.
- Leakage-sensitive columns: Future positions may be computed from legal observation fields such as `initial_planets`, `angular_velocity`, and comet paths; avoid using replay-only opponent future actions for live decisions.
- Data refresh cadence: Local simulations on demand; Kaggle ladder episodes continue after submission and newer submissions receive more frequent games.

## Pipeline Setup

- Source code path: `orbit-wars/main.py` currently contains the competition-provided Nearest Planet Sniper baseline. A Kaggle submission still needs `main.py` at the submission root or an archive layout that puts this file at the root.
- Notebook path: Unclear.
- Artifact path: Proposed: `replays/`, `logs/`, and submission archives once created.
- Baseline model: Competition-provided Nearest Planet Sniper rule-based baseline in `orbit-wars/main.py`.
- Validation strategy: Local `make("orbit_wars", configuration={"seed": ...}, debug=True)` runs against random or baseline agents, plus Kaggle validation episode after upload.
- Target treatment: Not applicable. This is agent policy optimization, not tabular target modeling.
- Feature-family registry location: Proposed note seed is [[Current Feature Families]] until code architecture exists.
- Experiment summary artifact: [[Experiment Log]]; no local run result recorded yet.

## Initial Notes To Fill

1. [[Orbit Wars Competition Overview And Evaluation]]
2. [[Orbit Wars Game Rules Reference]]
3. [[Orbit Wars Agent Interface And Local Testing]]
4. [[Orbit Wars Submission And Monitoring Workflow]]
5. [[Data Inventory]]
6. [[Data Validation Notes]]
7. [[Current Feature Families]]
8. [[Model Registry]]
9. [[Orbit Wars Strategy And Feature Ideas]]
10. [[Experiment Log]]
11. [[Orbit Wars Artifact Index]]

## First Implementation Packet

Create the first task packet only after the project goal, local validation loop, baseline agent surface, and submission artifact shape are clear.
