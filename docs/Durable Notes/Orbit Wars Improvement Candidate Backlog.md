# Orbit Wars Improvement Candidate Backlog

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[strategy]], [[analysis]], [[geometry]], [[execution]]
Related: [[Orbit Wars Improvement Pipeline Process]], [[Orbit Wars Feature Family Inventory]], [[Orbit Wars Policy Registry]], [[Orbit Wars Current Best Agent Baseline]], [[Orbit Wars Stage Strategy And Target Selection]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-high]]

---

## Subject

Current backlog of candidate Orbit Wars improvement directions.

This note replaces the early strategy-ideas note. It separates ideas already implemented in the current best `main.py` from future candidates that still need one-sentence hypotheses and comparison runs before implementation.

## Current Baseline Context

The current improvement baseline is root `main.py`.

Future ideas should start from [[Orbit Wars Improvement Pipeline Process]]:

1. write one grounded hypothesis,
2. snapshot the current baseline,
3. implement one bounded change,
4. compare with [[Orbit Wars Local Comparison Harness]],
5. record disposition in [[Experiment Log]].

## Ideas Already Represented In Current System

These early ideas are no longer raw backlog items. They are implemented or partially implemented in current `main.py` and documented elsewhere:

| Original idea | Current documentation |
| --- | --- |
| Production-weighted target value | [[Orbit Wars Stage Strategy And Target Selection]] |
| Sun-safe launch filter | [[Orbit Wars Moving Target Geometry And Aiming]] |
| Moving-target intercept | [[Orbit Wars Moving Target Geometry And Aiming]] |
| Ship reserve rule | [[Orbit Wars Stage Strategy And Target Selection]] |
| Incoming threat detector | [[Orbit Wars Tactical Analysis Model]] and [[Orbit Wars Stage Strategy And Target Selection]] |
| Endgame launch guard | [[Orbit Wars Stage Strategy And Target Selection]] |
| Multi-launch coordination | [[Orbit Wars Stage Strategy And Target Selection]] and [[Orbit Wars Intent Execution And Move Validation]] |

These subjects may still need refinement, but future work should target a specific weakness rather than reintroducing the broad original idea.

## Candidate Improvement Directions

| Candidate | Current status | Hypothesis needed before implementation |
| --- | --- | --- |
| Comet TTL value | proposed | Change comet scoring because temporary lifetime and path position may make normal planet valuation waste ships. |
| Execution diagnostics | proposed | Count dropped/clamped intents because repeated execution failures may reveal scoring mistakes before they show up as losses. |
| Adaptive retention floors | proposed | Tune or adapt retention floors because fixed 0/20/30 floors may over-expand early or under-attack late. |
| Adaptive stage timing | proposed | Replace fixed stage cutoffs because board state may matter more than turn number alone. |
| Enemy-awareness calibration | proposed | Tune enemy pressure scaling because current scalars may overreact or underreact to inbound fleets. |
| Orbiting-target risk calibration | proposed | Adjust orbiting target penalties because current risk values are heuristic and may reject good captures. |
| 4-player opponent grouping | proposed | Separate opponents because grouping all non-player fleets can hide which player is actually threatening or benefiting. |
| Late-game final-score optimizer | proposed | Optimize final ships more directly because current consolidation is a simple heuristic. |

## Candidate Metrics For Local Analysis

Useful metrics remain:

- win/loss/draw against the saved baseline,
- final ship delta,
- owned production by turn,
- number of planets controlled over time,
- ships lost to sun collisions,
- ships lost out of bounds,
- capture success rate,
- idle ships on owned planets,
- dropped or clamped intent count,
- timeout or exception count.

Only win percentage and clean execution are required for the current comparison gate. Extra metrics should be added when they directly support a hypothesis.

## Decided Constraints

- Official rating ignores score margin, so local metrics should not overfit to blowout wins.
- The first priority is reliable comparison against the current best baseline.
- More complex policies must stay under the one-second action timeout.
- One hypothesis should map to one bounded code change unless a task explicitly approves a combined experiment.

## Open Questions

- Which candidate should become the first Stage 1 idea note?
- Should execution diagnostics come before additional strategy tuning?
- Should comet behavior be tested in 1v1 first, or only after 4-player checks are stronger?
- Is short-horizon simulation worth the timeout risk?
- What local opponent set is good enough beyond `old_top_agent.py`?
