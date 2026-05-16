# Orbit Wars Current Best Agent Baseline

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[strategy]], [[analysis]], [[execution]]
Related: [[Orbit Wars Improvement Pipeline Process]], [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Stage Strategy And Target Selection]], [[Orbit Wars Tactical Analysis Model]], [[Orbit Wars Intent Execution And Move Validation]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 2026-05-16
Source: `main.py`
Priority: [[priority-high]]

---

## Subject

Current best known Orbit Wars agent baseline for future improvement-pipeline experiments.

The root `main.py` is the current best available agent version. New ideas should compare against this baseline unless a later accepted experiment promotes a replacement.

## Baseline Role

This note defines the current baseline for Stage 2 of [[Orbit Wars Improvement Pipeline Process]].

Before implementing a new idea:

```bash
cp main.py old_top_agent.py
```

That snapshot should represent the behavior documented here and in the related layer notes.

## Current Behavior Summary

The baseline is a rule-based layered agent:

- parses raw observations into `GameState`,
- predicts orbiting target positions,
- avoids sun-crossing fleet paths,
- uses swept collision checks for moving targets,
- estimates effective garrison at fleet arrival,
- accounts for friendly and enemy inbound ships,
- chooses stage-specific target intents,
- reinforces threatened planets in mid and late game,
- converts intents into validated move tuples.

## Current Strategic Profile

Early game:
- expands or attacks using low enemy awareness,
- keeps no fixed retention floor,
- values production while many turns remain.

Mid game:
- reinforces threatened planets first,
- attacks enemy and neutral targets afterward,
- uses a moderate retention floor.

Late game:
- reinforces first,
- attacks enemy planets,
- consolidates surplus ships when they can still land before turn 500.

## What Is Decided

- `main.py` is the current baseline source of truth.
- The baseline should be treated as active project knowledge.
- Future experiments should change one hypothesis at a time.
- Future promoted results should replace this baseline only after comparison evidence is recorded.
- Current `main.py` includes `PROD_VALUE_EXP=1.5` in `planet_value` (production-weighted-capture-value experiment, accepted 2026-05-16, 59.0% win rate).

## What Is Not Proven

- This note does not claim the baseline outperforms every prior version.
- This note does not replace the Experiment Log.
- Current layer documentation is source-aligned, but not a full controlled performance report.
- Existing smoke tests and local runs are not the same thing as the 100-game comparison required by the improvement pipeline.

## Baseline Evidence State

Known:
- Current `main.py` exists as the preferred agent version.
- The layered architecture is implemented in root `main.py`.
- The improvement pipeline requires future deltas to be compared against the previous version.
- Local win rate: 59.0% (100-game run, 2026-05-16) — production-weighted-capture-value experiment row recorded in [[Experiment Log]].

Unclear:
- Which seed set should become the stable baseline comparison suite.

## Constraints

- Do not overwrite `old_top_agent.py` except as part of an approved new experiment snapshot.
- Do not treat documentation catch-up as an experiment result.
- Do not promote a future baseline without updating the comparison evidence.
- Keep current baseline documentation separate from proposed improvement ideas.

## Open Questions

- Should the current best version get a retrospective comparison run before the next idea starts?
- Should the Experiment Log add a row that marks this baseline as documentation-caught-up but not comparison-proven?
- Should the stable comparison suite remain 100 games by default or expand once strategy changes become smaller?
