# Orbit Wars Local Comparison Harness

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[execution]], [[analysis]]
Related: [[Orbit Wars Improvement Pipeline Process]], [[Orbit Wars Current Best Agent Baseline]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Competition Overview And Evaluation]], [[Experiment Log]], [[Orbit Wars Submission And Monitoring Workflow]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `test_agent.py`
Priority: [[priority-high]]

---

## Subject

Current local comparison harness for Orbit Wars improvement-pipeline experiments.

`test_agent.py` is the current local compare surface for evaluating a new `main.py` against a saved baseline agent.

## Current Design

The harness compares:

- new agent: `main.py`,
- default baseline: `old_top_agent.py`,
- default seed count: `50`,
- total default games: `100` because each seed is run with the new agent on both sides.

Default command:

```bash
conda run --no-capture-output -n base python test_agent.py
```

Additional supported commands:

```bash
python test_agent.py --n 20
python test_agent.py --baseline snapshots/v2.py
python test_agent.py --debug
```

## Comparison Method

For each seed, the harness runs:

1. `[main.py, baseline]`
2. `[baseline, main.py]`

This reduces side-position bias by giving the new agent one game as player 0 and one game as player 1 for each seed.

## Recorded Outputs

For each game, the harness prints:

- seed,
- side assignment,
- player rewards,
- player statuses,
- final non-comet ship totals.

At the end, it summarizes:

- wins,
- losses,
- draws,
- errors,
- win percentage,
- average ship delta.

Average ship delta is calculated from the new agent's perspective.

## Baseline Snapshot Contract

The harness expects a baseline agent file.

Default baseline path:

```text
old_top_agent.py
```

If that file is missing, the harness instructs the user to create it with:

```bash
cp main.py old_top_agent.py
```

That snapshot command matches Stage 2 of [[Orbit Wars Improvement Pipeline Process]].

## Result Interpretation

Win percentage is the primary local comparison signal because Kaggle rating updates depend on win, loss, or draw rather than score margin.

Average ship delta is still useful as a secondary diagnostic:

- it can reveal close wins or losses,
- it can surface blowout tendencies,
- it can help interpret noisy win-rate changes.

Errors are separate from losses. Any error count means the comparison result is not clean.

## Constraints

- Do not treat a smoke test as a comparison run.
- Do not record an improvement disposition without comparing against the intended baseline.
- Do not overwrite `old_top_agent.py` accidentally after implementation starts.
- Keep the default 100-game run as the normal comparison standard unless a task explicitly narrows it for fast iteration.
- Record win percentage and average ship delta in [[Experiment Log]] when using the result for disposition.

## Known Limits

- The harness runs 1v1 comparisons only.
- It does not run 4-player free-for-all comparisons.
- It does not persist machine-readable result artifacts.
- It does not record replay ids, logs, or per-turn diagnostics.
- It does not enforce a statistical noise threshold for promotion.
- It relies on final non-comet planet ships for ship delta, not owned fleet ships.

## Open Questions

- Should the harness write a CSV or markdown result artifact for each comparison?
- Should 4-player FFA checks become part of the default gate?
- Should the stable seed set remain `range(n)` or become an explicit saved list?
- Should final ship delta include fleets as well as planet garrisons?
- What practical win-rate delta should justify promoting an experiment?
