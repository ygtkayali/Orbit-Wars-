# Scoring Wait/ROI Diagnostic Report

status: proposed
scope: `main_agent/scoring.py`, `main_agent/planning/assignments.py`, `main_agent/planning/capture.py`, `trace1.txt`, `trace2.txt`, `trace3.txt`

## Executive Summary

The heavy losses are mainly caused by the new waiting path overpowering immediate captures.

The active scoring path does not actually use `target_roi(...)`; it uses `production_score(...) -> score_target(...) -> strategic_score(...) -> _solo_pass(...)`. The wait decision then compares a waited target's normal production score directly against an immediately actionable target's normal production score. Because the score only subtracts wait indirectly through `effective_capture_turn`, high-production targets remain higher ranked even when they require several idle turns. This causes repeated "wait instead of expand now" behavior in the early game, then leaves the agent under-expanded and stuck in defensive mid-game.

## Active Layers

### Layer 1: Capture Metrics

File: `main_agent/planning/capture.py`

- `capture_metrics(...)` computes `needed`, `travel_turns`, `wait_turns`, `effective_capture_turn`, `affordable_now`, and `attainable_solo`.
- For neutrals, wait rate is `src.production`.
- For enemy planets, wait rate is `src.production - target.production`.
- If a target is not affordable now but can become affordable later, it remains scoreable as long as `attainable_solo=True`.

Diagnosis:

- This layer is mostly doing what the new waiting logic asked for.
- The risky part is semantic: `wait_turns` is treated as feasibility, not as a hard opportunity cost.
- The metric does not estimate what is lost by not firing this turn from the same source.

### Layer 2: Production/ROI Score

File: `main_agent/scoring.py`

- `production_score(...)` returns `target.production ** exp * useful_turns`.
- `useful_turns` is `gs.turns_remaining - metrics.effective_capture_turn`.
- `score_target(...)` applies distance discount, owner factor, pressure factor, counter factor, and divides by `needed ** capture_cost_exp(stage)`.
- `target_roi(...)` exists but is explicitly standalone and is not used by `scored_target(...)` or assignment selection.

Diagnosis:

- This is not true ROI in the active path. It is production value divided by a softened capture cost.
- Early scoring uses `target.production ** 1.4`, so production 5 targets dominate production 1-2 targets.
- Early capture cost uses exponent `1.10`, but the wait penalty is only `exp(-effective_capture_turn / 20)` plus fewer useful turns. That is too weak for early expansion tempo.
- Because waited and actionable targets share the same score scale, a high-production unaffordable target can beat a lower-production target that can be captured now.

### Layer 3: Strategic Biases

File: `main_agent/scoring.py`

- Role bias adds small nudges like expander-neutral bonuses.
- Four-player modifiers can boost weakest-enemy and enemy-battle opportunities.
- Opening rotating-neutral risk can penalize some risky orbiting neutrals.

Diagnosis:

- This layer is not the primary failure.
- Expander-neutral bias amplifies already high early neutral scores, but the decisive issue is still that waiting and immediate action are compared on the same raw score.

### Layer 4: Assignment Decision

File: `main_agent/planning/assignments.py`

- `_solo_pass(...)` sorts all targets by score before checking actionability.
- It records the first wait candidate within the stage wait limit.
- It records the first actionable target.
- It chooses `WAIT` if `best_wait[score] > best_action[score]`, or if no action exists.
- When it waits, it continues to the next source without creating any reservation or durable wait intent.

Diagnosis:

- This is the main break.
- Waiting is treated as a higher-priority action, but it does not actually do anything this turn.
- If a source has an actionable target but the waited target scores higher, the source idles.
- The waited target is rediscovered every turn and can repeatedly suppress action until it becomes affordable.
- Waiting is per-source and non-binding, so multiple sources can wait for the same target without coordinated planning.

## Trace Evidence

### Aggregate Counts

`trace1.txt`

- Early: 90 plan turns, 166 `WAIT`, 141 `WAIT no_actionable`, 25 `WAIT wait_score_gt_action`, 36 `FIRE`, 225 `no fire`, 117 coop no-group.
- Late-labeled turns: 10 plan turns, 5 `WAIT`, 50 `no fire`, 46 negative-infinity scores.
- Mid: 126 plan turns, 77 `WAIT`, 389 `no fire`, 343 negative-infinity scores, 30 `FIRE`.

`trace2.txt`

- Early: 56 plan turns, 134 `WAIT`, 29 `WAIT wait_score_gt_action`, 21 `FIRE`, 46 `no fire`.
- Mid: 88 plan turns, 48 `WAIT`, 431 `no fire`, 328 negative-infinity scores, 18 `FIRE`.
- Late-labeled turns: 7 plan turns, 11 `WAIT`, 71 `no fire`, 68 negative-infinity scores.

`trace3.txt`

- Early: 95 plan turns, 167 `WAIT`, 36 `WAIT wait_score_gt_action`, 47 `FIRE`, 208 `no fire`.
- Mid: 49 plan turns, 10 `WAIT`, 29 `no fire`, 26 negative-infinity scores, 1 `FIRE`.

### Representative Failure Lines

Early direct wait-over-action:

- `trace1.txt:170`: source waits for `#22` with score `67.1`, need `12`, wait `2/5`, while actionable `#16` exists with score `15.2`, need `10`.
- `trace2.txt:135`: source waits for `#8` with score `46.7`, need `27`, wait `5/5`, while actionable `#22` exists with score `34.0`, need `17`.
- `trace3.txt:198`: source waits for `#14` with score `39.8`, need `27`, wait `4/5`, while actionable `#30` exists with score `19.2`, need `10`.

Opening tempo loss:

- `trace3.txt:7-35`: turn 0 through 4 are spent waiting for a production 5 target before the first launch.
- `trace2.txt:135-175`: source repeatedly waits several turns for high-production targets instead of taking available lower-score captures.
- `trace1.txt:170-179`: source waits on `#22` over an actionable target for consecutive turns.

Mid/late collapse symptom:

- `trace1.txt:4179-5043`: from turn 165 onward the agent is in defend posture with very low advantage and many `score=-1000000000.0` target evaluations.
- This is downstream from early/mid tempo loss: the scorer is often looking at enemy targets that are not attainable solo, while coop also reports no viable strike group.

## Early Game Diagnosis

Main failure: the waiting branch starves expansion tempo.

What happens:

- High-production neutral targets get large scores.
- If those targets are within `EARLY_MAX_SOLO_WAIT_TURNS=5`, the source waits.
- Immediate lower-production captures are skipped when their score is lower.
- The source produces ships while idle, but the opponent keeps expanding and contesting the map.

Why the math points there:

- Early production exponent is `1.4`, which heavily favors production 3-5 planets.
- Early wait limit allows up to 5 idle turns.
- The score still grants nearly all long-term production value because `TOTAL_TURNS=500`; losing 3-5 early turns barely changes `useful_turns`.
- The distance discount half-life of 20 is also too gentle for "should I launch now?" decisions.

Layer verdict:

- Layer 1: acceptable but incomplete; wait is a feasibility field, not a plan.
- Layer 2: weak wait/opportunity-cost penalty.
- Layer 4: critical failure; direct waited-score vs actionable-score comparison idles sources.

## Mid Game Diagnosis

Main failure: early waiting leaves the agent behind, then mid-game scoring has too few viable solo options and coop rarely rescues it.

What happens:

- Many mid-game turns show `no fire` with negative-infinity enemy target scores.
- Negative infinity comes from `production_score(...)` when `metrics.needed <= 0` or `not metrics.attainable_solo`.
- Coop is frequently attempted but reports no viable strike group.
- Existing in-flight captures produce many `skip, already covered` lines, so several sources do not redirect effectively.

Why the math points there:

- Mid capture cost exponent is only `0.80`, which makes large captures less expensive in score than early, but unattainable solo targets still become hard rejects.
- The assignment layer only adds coop candidates from the limited `tried` list and only when there is no wait candidate.
- If a wait candidate exists, coop candidate collection is skipped for that source.

Layer verdict:

- Layer 2: mid scoring is not the original cause but becomes brittle under disadvantage.
- Layer 4: wait suppresses both immediate action and some coop discovery.
- Coop layer: no-group frequency suggests the target list and group feasibility checks are not aligned with the scoring layer under losing states.

## Late Game Diagnosis

Main failure: late-labeled scoring appears in two different meanings, and many late evaluations are impossible targets.

What happens:

- Some games enter `stage=late` very early by production share/owned ratio, not by turn count.
- In `trace1.txt`, turns 13-15 are labeled late after reaching `prod_share=0.67`, then the game returns to early at turn 16 when ownership changes.
- Late scoring often produces `-1000000000.0` because targets are not attainable or have no useful capture window.

Why this matters:

- Stage is not monotonic. The same game can jump early -> late -> early -> mid.
- Wait limits and capture cost exponents change with that stage.
- Diagnostic buckets should therefore be interpreted as "stage label used by the planner", not chronological early/mid/late.

Layer verdict:

- Stage routing is a secondary diagnostic confusion.
- The major late symptom is downstream collapse, not a late-specific ROI bug.

## Root Cause Ranking

1. Critical: `_solo_pass(...)` compares waited target score against actionable target score directly. Waiting can beat acting even though waiting creates no move.
2. Critical: waited targets do not reserve a source/target or become durable intents. They only cause this turn's source to idle.
3. High: active score is not true ROI. `target_roi(...)` is unused, and active scoring barely penalizes early waiting because useful-turn horizon is huge.
4. High: coop candidate discovery is skipped when a wait candidate exists, so waiting also blocks multi-source options.
5. Medium: `TARGET_CHECK_LIMIT=3` makes diagnostics and coop fallback sensitive to the first three score-ranked targets, which are often unaffordable high-production planets.
6. Medium: stage labels are non-monotonic, so stage-specific tuning can apply unexpectedly.

## Suggested Diagnostic Split For Next Trace

Add trace fields per scored candidate:

- Layer 1: `needed`, `available`, `wait`, `travel`, `effective_eta`, `affordable_now`, `attainable_solo`.
- Layer 2: `prod_value`, `useful_turns`, `dist_discount`, `owner_factor`, `pressure_factor`, `cost_divisor`, `base_score`.
- Layer 3: each strategic modifier separately.
- Layer 4: `candidate_kind=actionable|wait|coop|reject`, `decision_score`, `action_score`, `wait_score`, `reason`.

For early/mid/late report buckets, use both:

- chronological bucket: turn `0-99`, `100-349`, `350+`;
- planner stage label: `early`, `mid`, `late`.

This avoids hiding the early turn 13-15 `stage=late` jump in `trace1.txt`.

## Proposed Fix Direction

Do not start with broad scoring rewrites.

Smallest useful experiment:

- Keep `capture_metrics(...)` as the Layer 1 source of truth.
- Split assignment candidate scores into separate decision scores:
  - actionable targets use normal score;
  - wait targets use `score * wait_discount` or a separate ROI delta score;
  - wait can only beat action if the margin is very large and the wait is short.
- Do not allow `WAIT` to suppress coop candidate collection.
- Consider disallowing early wait on turn 0 unless no legal capture exists.
- Add trace output that prints both raw score and decision score.

Candidate wait gate:

```python
wait_discount = 1.0 / (1.0 + WAIT_OPPORTUNITY_COST * metrics.wait_turns)
wait_decision_score = raw_score * wait_discount
```

Better gate:

```python
wait_decision_score = raw_score - best_action_score - idle_turn_opportunity_cost
```

The important rule is that waited and actionable candidates should not share the same decision score without an explicit idle-turn opportunity cost.
