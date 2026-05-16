# Experiment Log

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[analysis]], [[execution]], [[strategy]]
Related: [[Orbit Wars Improvement Pipeline Process]], [[Orbit Wars Local Comparison Harness]], [[Orbit Wars Current Best Agent Baseline]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Competition Overview And Evaluation]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Orbit Wars local simulation runs, Kaggle validation results, ladder episode evidence, and interpretation.

---

## Subject

Operational experiment log for Orbit Wars agent development.

This note records comparison results that support improvement-pipeline dispositions. It is the durable summary surface for local runs, Kaggle validation outcomes, ladder evidence, and interpretation.

## Current Anchor

- Current best agent: root `main.py`.
- Baseline snapshot path for new experiments: `old_top_agent.py`.
- Local comparison harness: `test_agent.py`.
- Default comparison standard: 50 seeds x 2 sides = 100 games.
- Default local comparison command:

```bash
conda run --no-capture-output -n base python test_agent.py
```

## Metrics

Primary:
- win percentage against the intended baseline.

Secondary:
- average ship delta from the new agent's perspective,
- wins / losses / draws / errors,
- reward and status by side,
- validation status after Kaggle submission,
- ladder evidence after accepted submissions.

Errors are tracked separately from losses. A run with errors is not clean evidence for promotion.

## Experiment Results

| Experiment | Hypothesis | Feature Families | Model | Win% vs Baseline | Avg Ship-Delta | Artifact | Interpretation |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| Baseline smoke test seed 42 | - | nearest capturable planet | Nearest Planet Sniper | anchor | anchor | `orbit-wars/main.py` | Initial baseline; smoke test only, not a comparison run. |
| Baseline 1v1 seed batch 0-4 | - | nearest capturable planet | Nearest Planet Sniper | anchor | anchor | `orbit-wars/main.py` | Initial baseline; smoke test only, not a comparison run. |
| Baseline 4p seed 42 | - | nearest capturable planet | Nearest Planet Sniper | anchor | anchor | `orbit-wars/main.py` | Initial baseline; smoke test only, not a comparison run. |
| minimum-effective-launch-sizing | Avoid repeated tiny fleets; 1-5 ship launches slow and often fail moving targets | strategy, execution | hard floor: MIN_FLEET_ORBITING=20, MIN_FLEET_LONG_TRAVEL=10 in select_target_intents | 47.0% | +332 final; -244 @t100; accum -29266 | orbit-wars/strategy.py, main.py (commented out) | Slowed early expansion. Fragmentation is the real problem; floor was wrong lever. Pivot: proportional send. |
| early-stronghold-cluster-expansion | Change early neutral target scoring to prefer nearby clusters that can become defensible strongholds | strategy, geometry | early neutral stronghold score: owned anchor bonus, nearby neutral cluster value, static-neighbor bonus, isolated-target penalty | 49.0% | -315 final; +28 @t100; -445 @t350; accum -23452 | orbit-wars/strategy.py, main.py | Early snapshot improved slightly, but midgame/final margins were worse. Blocked/pending; do not promote. Pivot: reduce weight or include enemy-adjacent defensibility. |
| production-weighted-capture-value | Favor higher-production planets; prod^1.5 in planet_value instead of linear prod | strategy, analysis | PROD_VALUE_EXP=1.5 in planet_value (orbit-wars/analysis.py + main.py) | 59.0% | +2373 final; +124 @t100; +1973 @t350; accum +237,243; avg game 262t | orbit-wars/analysis.py, main.py | Consistent positive margin at all stage snapshots, 0 errors. Promoted to Durable Notes. |

## Current Evidence State

Decided:
- Use this note as the project-level summary, not as raw replay storage.
- Controlled comparison rows should include the hypothesis field from the idea note.
- The default local comparison result should include win percentage and average ship delta.

Unclear:
- Whether the current best root `main.py` has already completed a controlled 100-game comparison against `old_top_agent.py`.
- What practical win-rate delta clears the noise floor for promotion.
- Whether 4-player FFA should become a required gate for strategy changes.

## Logging Rules

For each completed improvement-pipeline comparison, record:

- idea or experiment slug,
- hypothesis,
- changed feature family or strategy area,
- baseline artifact,
- new artifact,
- command used,
- seed count and total games,
- win percentage,
- average ship delta,
- error count,
- interpretation,
- disposition.

Do not add a promotion interpretation without a comparison run.

## Refresh Needed

- Add a controlled comparison row for the current best `main.py` if it is run before the next idea.
- Add Kaggle validation result after the next submission.
- Decide whether local comparison result artifacts should be stored separately from this summary note.

## Notes

- Detailed replay or log analysis can become separate notes after there is evidence to summarize.
- `kaggle-environments==1.29.1` was installed into the `base` conda environment to run local tests.
- The noise floor for improvement remains a human judgment call under [[Orbit Wars Improvement Pipeline Process]].
