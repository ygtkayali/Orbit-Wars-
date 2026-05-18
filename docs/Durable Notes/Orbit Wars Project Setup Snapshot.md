# Orbit Wars Project Setup Snapshot

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[strategy]], [[analysis]], [[execution]]
Related: [[Orbit Wars Competition Overview And Evaluation]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Current Best Agent Baseline]], [[Orbit Wars Improvement Pipeline Process]], [[Orbit Wars Feature Family Inventory]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Current project setup state for Orbit Wars bot-development work.

---

## Subject

Current setup snapshot for the Orbit Wars bot-development project.

This note replaces the initial starter checklist. It records the current project frame and points to the durable notes that now own detailed context.

## Project Definition

- Project name: Orbit Wars.
- Objective: build and iterate AI agents for a Kaggle multi-agent game that supports 1v1 and 4-player free-for-all play.
- Agent output: fleet-launch actions returned from `agent(obs)`.
- Current baseline artifact: root `main.py`.
- Current baseline role: best available agent version and comparison anchor for future improvement-pipeline ideas.
- Evaluation target: episode outcome and Kaggle ladder rating, not a supervised tabular target.

## Current Phase

Documentation catch-up for the current best agent is active.

The project now has durable notes for:

- competition and evaluation rules,
- game rules,
- agent interface and local testing,
- current agent baseline,
- layered agent architecture,
- state, geometry, analysis, strategy, and execution layers,
- local comparison harness,
- experiment logging,
- submission monitoring,
- data inventory and validation,
- artifact tracking,
- feature-family and policy registries,
- improvement candidates.

## Current Source And Artifact Shape

Decided:
- root `main.py` is the current best agent artifact.
- `test_agent.py` is the current local comparison harness.
- `old_top_agent.py` is the default saved baseline path for comparisons.

Unclear:
- whether modular `orbit-wars/*.py` files or root `main.py` should be the long-term source of truth.
- whether comparison runs should persist structured artifacts.
- whether replay/log folders should be normalized and gitignored.

## Current Workflow Shape

New ideas should use [[Orbit Wars Improvement Pipeline Process]]:

1. Create a one-sentence grounded hypothesis.
2. Snapshot the current baseline.
3. Implement one bounded change.
4. Compare against the previous version.
5. Record result and disposition.

No new idea should start from the old starter checklist. Use [[Orbit Wars Improvement Candidate Backlog]] and [[Orbit Wars Feature Family Inventory]] instead.

## Durable Context Map

Core references:
- [[Orbit Wars Competition Overview And Evaluation]]
- [[Orbit Wars Game Rules Reference]]
- [[Orbit Wars Agent Interface And Local Testing]]
- [[Orbit Wars Improvement Pipeline Process]]

Current system:
- [[Orbit Wars Current Best Agent Baseline]]
- [[Orbit Wars Agent Layered Pipeline]]
- [[Orbit Wars Hybrid Agent Architecture]]
- [[Orbit Wars Game State Observation Model]]
- [[Orbit Wars Moving Target Geometry And Aiming]]
- [[Orbit Wars Tactical Analysis Model]]
- [[Orbit Wars Stage Strategy And Target Selection]]
- [[Orbit Wars Intent Execution And Move Validation]]

Experiment and evidence flow:
- [[Orbit Wars Local Comparison Harness]]
- [[Experiment Log]]
- [[Orbit Wars Submission And Monitoring Workflow]]
- [[Orbit Wars Artifact Index]]

Future work:
- [[Orbit Wars Feature Family Inventory]]
- [[Orbit Wars Policy Registry]]
- [[Orbit Wars Improvement Candidate Backlog]]

## Open Questions

- Should current `main.py` receive a controlled baseline comparison before the next idea starts?
- Should modular source files be regenerated from root `main.py` or treated as source modules?
- Should the next workflow step be documentation sync/closeout or the first new Stage 1 idea note?
