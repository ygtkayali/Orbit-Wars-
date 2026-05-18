# Context Map

Last Updated: 16-05-2026

---

## Purpose

Stable project-structure map for this project.
Use this file to understand what major files and folders are for.

This file describes structure only. Workflow rules, routing, gates, and loading policy belong in `AGENTS.md`.

When this file is copied into a project, replace the example rows with that project's real files and folders. Keep it short enough to read at the start of a session.

---

## Project Type

Kaggle Orbit Wars bot-development workspace.

The repository owns local project documentation, competition references, bot iteration notes, and eventually the agent code and submission artifacts.

---

## Root Files

| Path                  | Purpose                                                                                                  |
| --------------------- | -------------------------------------------------------------------------------------------------------- |
| `AGENTS.md`           | Runtime contract, local authority, workflow routing, and gates                                           |
| `atlas.yaml`          | Atlas configuration for this workspace, when Atlas is used                                               |
| `docs/context-map.md` | Stable map of this project's files and folders                                                           |
| `docs/In-flight/`     | Current workflow state folder for active task lanes, handoffs, packets, reports, gates, and next actions |

---

## Project Folders

| Path               | Purpose                                                                                          |
| ------------------ | ------------------------------------------------------------------------------------------------ |
| `docs/`            | Project documentation, workflow artifacts, and Orbit Wars competition notes                       |
| `docs/In-flight/`  | Active handoffs, packets, reports, and review artifacts that still affect the next workflow step |
| `orbit-wars/`      | Layered agent package: `state.py`, `geometry.py`, `analysis.py`, `strategy.py`, `execution.py`, `main.py` |
| `src/`             | ML pipeline library (features, modeling, pipeline, data) — reserved for phase 2 ML integration  |
| `tests/`           | Local validation, replay, simulation, or regression checks, once created                         |

---

## Documentation Areas

| Path                    | Purpose                                                           |
| ----------------------- | ----------------------------------------------------------------- |
| `docs/Durable Notes/`   | Settled or active project notes, if promoted from the backlog     |
| `docs/Idea Backlog/`    | Exploratory Orbit Wars setup notes and unresolved bot directions  |
| `docs/Templates/`       | Reusable note or workflow templates, if used                      |
| `docs/Tags/`            | Tag notes and managed label definitions, if used                  |
| `docs/Archieved/Tasks/` | Distilled closeout summaries and archived workflow task artifacts |
| `docs/Archieved/Notes/` | Archived notes retained for historical reference                  |


## Initial Must-Read Documentation

| Path | Purpose |
| --- | --- |
| `docs/Durable Notes/Orbit Wars Project Setup Snapshot.md` | Current setup snapshot and durable context index |
| `docs/Durable Notes/Orbit Wars Competition Overview And Evaluation.md` | Competition objective, submission limits, and evaluation implications |
| `docs/Durable Notes/Orbit Wars Game Rules Reference.md` | Game mechanics, observations, fleets, planets, comets, and strategy consequences |
| `docs/Durable Notes/Orbit Wars Current Best Agent Baseline.md` | Current `main.py` baseline and comparison anchor |
| `docs/Durable Notes/Orbit Wars Improvement Pipeline Process.md` | Required idea-to-comparison loop for new agent changes |

## Durable Note Groups

| Group | Notes |
| --- | --- |
| Current system | `Orbit Wars Agent Layered Pipeline.md`, `Orbit Wars Hybrid Agent Architecture.md`, `Orbit Wars Game State Observation Model.md`, `Orbit Wars Moving Target Geometry And Aiming.md`, `Orbit Wars Tactical Analysis Model.md`, `Orbit Wars Stage Strategy And Target Selection.md`, `Orbit Wars Intent Execution And Move Validation.md` |
| Experiment workflow | `Orbit Wars Local Comparison Harness.md`, `Experiment Log.md`, `Orbit Wars Submission And Monitoring Workflow.md`, `Orbit Wars Artifact Index.md` |
| Future work | `Orbit Wars Feature Family Inventory.md`, `Orbit Wars Policy Registry.md`, `Orbit Wars Improvement Candidate Backlog.md` |




---

## Generated Or Managed Areas

| Path                       | Purpose                                                                                  |
| -------------------------- | ---------------------------------------------------------------------------------------- |
| `docs/.codex-note-search/` | Note-search index/cache files, if present                                                |
| `docs/In-flight/`          | Active workflow artifacts; primary open workflow state and not durable project knowledge |
| `docs/Archieved/`          | Historical material retained after closeout                                              |
| `replays/` and `logs/`     | Downloaded Kaggle evidence folders, if created                                           |
