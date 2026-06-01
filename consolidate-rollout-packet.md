# Consolidate Posture Rollout Packet

- Type: task-packet
- Status: approval_pending
- Task ID: consolidate-posture-rollout
- Task Status: planned
- Revision: v1
- Created: 2026-06-01
- Context source: current `main_agent/` behavior and `trace.txt` loss analysis only

## Objective

Evaluate whether a losing-position posture can improve recovery odds without
building a large strategy subsystem upfront.

The immediate goal is to replace the contradictory parts of the current
`defend` behavior with a minimal `consolidate` posture, add enough visibility
to evaluate it, and proceed through conservative benchmark-gated phases.

The long-term goal is a recovery policy that compresses into a productive core,
preserves mobile ships, and waits for efficient counterattacks. That long-term
model is a direction, not the first implementation scope.

## Current Problem

The current `defend` posture is thin:

- reserve calculation is posture-independent;
- mid/late `defend` stops neutral targeting but ordinary enemy attacks continue;
- the proactive support funnel is disabled during `defend`;
- early assignment logic still performs unrestricted expansion even when the
  posture is defensive;
- posture can change turn-to-turn while the agent is losing territory.

The analyzed loss shows the practical failure mode:

- losing territory pushes the agent back into the early stage;
- early assignments spend large fleets on expansion during defensive pressure;
- ordinary counterattacks continue while planets are being lost;
- repeated abandoned-defense decisions leave no coherent recovery policy.

## Long-Term Consolidate Model

`consolidate` should eventually mean:

> Stop compounding losses, compress into a productive core, preserve mobile
> ships, and allow only efficient counterattacks until the position stabilizes.

### Eventual Responsibilities

The mature posture may own:

1. identifying planets worth preserving;
2. deliberately abandoning low-value or unsavable territory;
3. concentrating surplus ships toward a smaller productive core;
4. blocking unrestricted neutral expansion;
5. permitting only efficient, production-positive counterattacks;
6. preventing stage regression from silently restoring expansion behavior;
7. tracing why a planet was saved, abandoned, reinforced, or used to attack.

### Eventual Activation Direction

The mature posture should likely use persistent entry and exit signals:

```text
enter consolidate:
  advantage <= 0.42 for a short sustained window
  or defensive pressure while advantage is already weak

exit consolidate:
  advantage has recovered above a higher threshold
  and defensive pressure has cleared
  for multiple turns
```

Exact thresholds and hysteresis are intentionally deferred until traces show
how the minimal posture behaves.

### Eventual Planner Queue

The mature posture may eventually follow this queue:

1. classify owned planets as valuable core, salvageable, expendable, or doomed;
2. save valuable core planets first;
3. save salvageable planets within a bounded budget;
4. evacuate useful ships from expendable or doomed planets where feasible;
5. concentrate backline surplus toward the productive core;
6. allow selective nearby counterattacks;
7. hold when no efficient action exists.

This queue is a north star. It must not be implemented as one change.

## Boundaries

The rollout must not:

- add a broad supply or deficit-filling system;
- attempt to preserve every threatened planet;
- change `source_reserve()` during the first phases;
- react to speculative future danger with large direct reinforcements;
- modify `press` or `finish` behavior during the initial rollout;
- add anchor-region modeling, evacuation routing, or a general planet
  classifier before simpler phases show evidence that they are needed;
- change `TARGET_CHECK_LIMIT = 2`;
- treat longer losses as proof of improvement;
- combine multiple behavior-changing phases before evaluating each one.

## Allowed Implementation Area

Initial phases may inspect and edit only:

```text
main_agent/posture.py
main_agent/planning/stages.py
main_agent/trace.py
test_agent.py
```

Phase-specific expansion of this edit area requires explicit approval before
implementation.

Read-only inspection may include:

```text
main_agent/constants.py
main_agent/sources.py
main_agent/planning/assignments.py
main_agent/scoring.py
trace.txt
old_top_agent.py
```

## Conservative Rollout

### Phase 0: Diagnostic Baseline

Status: proposed

Do not change strategy behavior.

Add or extract posture-episode metrics:

```text
entry turn
entry posture
entry advantage
entry production share
entry ship share
exit posture and exit turn
production share after 10 and 20 turns
ship share after 10 and 20 turns
attacks launched
expansions launched
reinforcements launched
planets captured
planets lost
final result
```

Add explicit posture-transition traces:

```text
[posture] balanced -> defend reason=advantage value=0.40
```

Evaluation question:

> Does the current `defend` posture ever recover to `balanced`, or does it only
> extend losses?

Rollback boundary:

- trace and metric visibility only;
- no planner decision changes.

### Phase 1: Minimal Consolidate Replacement

Status: proposed

Replace the current losing-position posture name `defend` with `consolidate`
while keeping the existing `advantage <= 0.42` threshold.

Make only these behavior changes:

1. When posture is `consolidate`, early-stage planning must not run unrestricted
   expansion.
2. In mid/late planning, `consolidate` continues to target enemies only.

Do not add hysteresis, planet classification, evacuation, new funnel logic, new
reserve logic, or new scoring features.

Trace requirement:

```text
[consolidate] neutral expansion disabled
```

Evaluation question:

> How much of the collapse comes from stage regression silently re-enabling
> expansion while the agent is already losing?

Rollback boundary:

- posture naming and the early-stage consolidate branch only.

### Phase 2: Restrict Counterattacks

Status: deferred pending Phase 1 evaluation

Add a consolidate-only attack gate using existing signals.

Initial proposed rule:

```text
allow enemy attack only when:
  target ROI clears the existing floor
  and no immediately threatened owned planet remains unsatisfied
```

Do not invent new target scores in this phase.

Trace requirement:

```text
[consolidate hold] no eligible counterattack
```

Evaluation question:

> Do skipped attacks preserve enough fleet strength to stabilize production, or
> do they only make the agent passive?

### Phase 3: Evaluate Existing Funnel During Consolidate

Status: deferred pending Phase 2 evaluation

Test enabling the existing capped frontline funnel during `consolidate`.

Do not add anchors or a new routing system. Existing frontline defender and
local defender roles remain the receivers.

Evaluation question:

> Does existing surplus routing improve stabilization, or recreate the rejected
> pattern of low-value logistics competing with useful actions?

Reject the phase if it causes backline drain or repeated low-value trickle
sends without recovery improvement.

### Phase 4: Add Posture Hysteresis

Status: deferred pending Phase 3 evaluation

Prevent rapid posture oscillation.

Initial proposal:

```text
enter consolidate:
  advantage <= 0.42

exit consolidate:
  advantage >= 0.48 for 3 consecutive turns
```

Keep severe defensive pressure trace-visible before allowing it to force
transitions.

Evaluation question:

> Does persistence prevent contradictory turn-to-turn planning without trapping
> the agent in an unnecessarily passive mode?

### Phase 5: Add One Save-Priority Rule

Status: deferred pending Phase 4 evaluation

Do not build a general anchor classifier.

Test one small rule:

```text
when multiple planets need defense within a comparable ETA window:
  prefer the higher-production planet
```

Trace requirement:

```text
[consolidate defense] target=#20 prod=5 eta=7 need=22 reason=save-priority
```

Evaluation question:

> Does prioritizing productive planets improve recovery without sacrificing too
> many cheap saves?

## Deferred Advanced Work

Do not implement these unless the minimal rollout demonstrates recoverable
positions that still fail for a trace-visible reason:

- core-anchor classification;
- salvageable and expendable planet classes;
- evacuation routing;
- partial-save staging;
- neutral opportunism exceptions;
- consolidate-specific reserve formulas;
- new counterattack scoring features;
- new routing topology or anchor regions.

Each advanced mechanism requires its own packet revision or follow-up packet.

## Verification Loop

Evaluate every behavior-changing phase independently.

1. Run syntax checks for edited files.
2. Run a short single-game smoke with trace output.
3. Compare against `old_top_agent.py` on a fixed seed set.
4. Compare overall win rate.
5. Compare only games that enter the losing-position posture.
6. Inspect representative traces:
   - recovered game;
   - close loss;
   - clear collapse;
   - posture oscillation;
   - unexpected regression.
7. Keep, revise, or revert the phase before proceeding.

Suggested initial commands:

```bash
rtk python3 -m py_compile main_agent/posture.py main_agent/planning/stages.py main_agent/trace.py test_agent.py
rtk python3 test_agent.py --n 1 --baseline old_top_agent.py --workers 1 --debug
```

The fixed multi-seed benchmark command should be selected when Phase 0 is
implemented, based on the current harness interface.

## Acceptance Criteria

### Phase 0

- posture transitions are visible;
- losing-position episodes can be measured without manual trace reconstruction;
- planner behavior is unchanged.

### Phase 1

- losing-position posture is named `consolidate`;
- consolidate posture cannot silently fall into unrestricted early expansion;
- mid/late consolidate continues to target enemies only;
- compile and smoke checks pass;
- fixed-seed comparison is recorded;
- representative traces are inspected before Phase 2 is considered.

### Rollout-Level

A phase is worth keeping only if at least one recovery metric improves without
a meaningful overall regression:

- more consolidate entries return to `balanced`;
- 10-turn or 20-turn production share improves;
- 10-turn or 20-turn ship share stabilizes more often;
- fewer ships are spent on attacks or expansions immediately before losses;
- traces show fewer contradictory decisions.

Longer survival alone does not count as improvement.

## Risks And Open Questions

### Proposed

- The first threshold remains `advantage <= 0.42` to isolate behavioral changes
  from threshold tuning.
- Phase 1 disables unrestricted early expansion during consolidate but does not
  yet define a neutral opportunism exception.

### Unclear

- Whether the current `defend` posture ever produces measurable recoveries.
- Whether the existing funnel helps consolidation or recreates low-value
  logistics behavior.
- Whether attack restriction should use only current immediate threats or a
  short future-threat horizon.
- Whether `consolidate` should eventually replace `defend` completely or coexist
  with a narrower emergency-defense mode.

### Blocked

- No advanced mechanism should proceed until Phase 0 and Phase 1 results are
  available.

## Assumptions

- `old_top_agent.py` remains the default comparison baseline.
- The first implementation should optimize diagnosis quality and reversibility,
  not feature completeness.
- Current dirty worktree changes are unrelated and must be preserved.
- Existing source roles and reserve calculations are sufficient for the first
  evaluation.

## Confidence Assessment

Confidence: medium.

The Phase 0 and Phase 1 scope is narrow and directly supported by the observed
trace failure. Later phases are intentionally provisional because their value
depends on measured recovery behavior.

## Approval Status

Status: approval_pending.

This packet records the full direction and the conservative rollout. It does
not authorize implementation until the user explicitly approves a phase.

Recommended next approval boundary:

```text
Approve Phase 0 and Phase 1 only.
```
