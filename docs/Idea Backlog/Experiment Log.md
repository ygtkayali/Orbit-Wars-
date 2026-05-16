# Experiment Log

Status: [[status-draft]]
Parent: [[../Main Hubs/Experiments Hub]]
Related: [[Current Feature Families]], [[Model Registry]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Submission And Monitoring Workflow]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars local simulation runs, Kaggle validation results, ladder episode evidence, and interpretation.

## Current Anchor

- Baseline experiment: Nearest Planet Sniper source added at `orbit-wars/main.py`; initial local smoke tests complete.
- Validation strategy: Proposed fixed-seed local games against `random`, then Kaggle validation episode after submission.
- Target treatment: Not applicable. This is policy evaluation, not supervised target modeling.
- Metric: Local reward/status, win/loss/draw, final ship total, timeout/error status; official ladder rating after submission.
- Artifact: `orbit-wars/main.py`; proposed future artifacts include local run summaries, Kaggle submission ids, replay ids, and logs.

## Experiment Results

| Experiment | Feature Families | Model | Metric | Delta vs Anchor | Artifact | Interpretation |
| --- | --- | --- | ---: | ---: | --- | --- |
| Baseline smoke test seed 42 | nearest capturable planet | Nearest Planet Sniper | reward `1`, statuses `DONE/DONE` | anchor | `orbit-wars/main.py` | 1v1 local run against `random` completes and wins. |
| Baseline 1v1 seed batch 0-4 | nearest capturable planet | Nearest Planet Sniper | rewards `[-1, 1, 1, -1, 1]`, all `DONE` | anchor | `orbit-wars/main.py` | 5-seed smoke batch completes cleanly; rough result 3-2 vs `random`. |
| Baseline 4p seed 42 | nearest capturable planet | Nearest Planet Sniper | reward `1`, all `DONE` | anchor | `orbit-wars/main.py` | One 4-player FFA smoke test completes against three `random` agents. |

## Refresh Needed

- Add Kaggle validation result after the first submission.
- Add a stable fixed-seed local test command or script before larger policy changes.

## Notes

- Use this note as the project-level summary, not as raw replay storage.
- Detailed replay/log analysis can become separate notes after there is evidence to summarize.
- `kaggle-environments==1.29.1` was installed into the `base` conda environment to run local tests.
