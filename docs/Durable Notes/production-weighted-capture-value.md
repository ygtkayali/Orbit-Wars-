# Production-Weighted Capture Value

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[strategy]]
Related: [[Orbit Wars Improvement Pipeline Process]], [[Orbit Wars Stage Strategy And Target Selection]], [[Orbit Wars Game Rules Reference]], [[Experiment Log]]
Created: 2026-05-16
Last Reviewed: 2026-05-16
Priority: [[priority-high]]

---

## Hypothesis

Change target value to favor higher-production planets more strongly because production drives both physical planet radius and long-term ship growth, so a medium or large high-production target can be better than a smaller low-production target with fewer defenders.

## Source Observation

Production ranges from 1 to 5 and determines radius with `radius = 1 + ln(production)`. Higher-production planets are physically larger and produce more ships per turn when owned.

When picking targets, the smallest planet with 20 ships should not automatically beat a medium planet with 45 ships if the medium planet has much better production and therefore stronger long-term payoff.

## Proposed Change

Refine production-weighted target value:

- increase the value of higher-production planets over remaining turns,
- account for larger radius improving hit/capture feasibility when relevant,
- compare capture cost against expected production payoff rather than raw defender count alone,
- keep capture feasibility and travel time in the score so high production does not override bad geometry.

## Grounding

Decided:
- Planet production is an integer from 1 to 5.
- Owned planets generate production ships each turn.
- Planet radius is derived from production.
- Production dominates target value over low initial garrison when travel and capture cost are acceptable — implemented as `PROD_VALUE_EXP=1.5` in `planet_value`, accepted 2026-05-16.

Unclear:
- Whether radius should affect strategy scoring directly or remain only an aiming/collision mechanic.

## Results

Comparison run: 100 games (50 seeds × 2 sides) vs `old_top_agent.py`

| Metric | Value |
| --- | --- |
| Win% | 59.0% (59W / 41L / 0D / 0E) |
| Ship delta @ t40 | +1 |
| Ship delta @ t100 | +124 |
| Ship delta @ t350 | +1,973 |
| Ship delta (final) | +2,373 |
| Planet delta (final) | +4 |
| Accumulated advantage | +237,243 |
| Avg game length | 262 turns |

Disposition: promoted. Consistent positive margin at all stage snapshots, 0 errors.

## Experiment Boundary

One bounded strategy experiment: tune the production-versus-capture-cost portion of target scoring. Do not combine with cluster scoring, locality scoring, stage timing, or launch sizing changes.

## Comparison Plan

Baseline snapshot:

```bash
cp main.py old_top_agent.py
```

Comparison command:

```bash
conda run --no-capture-output -n base python test_agent.py
```

Record win percentage, average ship delta, errors, and interpretation in [[Experiment Log]].
