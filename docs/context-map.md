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
| `orbit-wars/`      | Current Orbit Wars agent source folder                                                           |
| `orbit-wars/main.py` | Competition-provided Nearest Planet Sniper baseline                                             |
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

---

## Generated Or Managed Areas

| Path                       | Purpose                                                                                  |
| -------------------------- | ---------------------------------------------------------------------------------------- |
| `docs/.codex-note-search/` | Note-search index/cache files, if present                                                |
| `docs/In-flight/`          | Active workflow artifacts; primary open workflow state and not durable project knowledge |
| `docs/Archieved/`          | Historical material retained after closeout                                              |
| `replays/` and `logs/`     | Downloaded Kaggle evidence folders, if created                                           |
