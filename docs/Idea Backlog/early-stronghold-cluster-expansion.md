# Early Stronghold Cluster Expansion

Status: [[status-pending]]
Type: [[idea-note]]
Tags: [[strategy]], [[geometry]]
Related: [[../Durable Notes/Orbit Wars Improvement Pipeline Process]], [[../Durable Notes/Orbit Wars Stage Strategy And Target Selection]], [[../Durable Notes/Orbit Wars Game Rules Reference]], [[../Durable Notes/Experiment Log]]
Created: 2026-05-16
Last Reviewed: 2026-05-16
Priority: [[priority-high]]

---

## Hypothesis

Change early neutral target scoring to prefer nearby clusters that can become defensible strongholds because neutral planets do not grow while unowned, and one isolated capture often creates less compounding value than a connected local base.

## Source Observation

Early expansion should not treat every easy neutral planet as equally useful. Capturing one isolated planet can leave ships stranded, while a grouped set of nearby planets can create a stronger local foothold.

Static neutral planets are especially attractive when several are already grouped together. If only one or two static planets are isolated in a far corner, moving planets or closer mixed clusters may be better targets.

## Proposed Change

Add a dynamic cluster or stronghold term to early target scoring:

- reward targets near owned planets or near other feasible follow-up captures,
- reward dense groups of static neutral planets when they form a local expansion pocket,
- avoid making static-vs-moving target type a hard gate,
- reduce value for isolated captures that do not improve the next expansion step.

## Grounding

Decided:
- Neutral planets have owner `-1` and do not produce ships until owned.
- Owned planets generate ships each turn based on production.
- Static and orbiting planets have different movement properties, so cluster evaluation needs geometry awareness.

Proposed:
- Early game should value expansion pockets, not just individual capture ease.
- Cluster value should be dynamic and map-dependent.

Unclear:
- Whether the first implementation should score only neutral clusters or include enemy-adjacent risk.
- How far a follow-up capture can be before it stops contributing to the stronghold score.

## Experiment Boundary

One bounded strategy experiment: adjust early target scoring to include local cluster value and isolation penalty. Do not change retention floors, stage timing, launch sizing, or aiming mechanics in the same experiment.

## Comparison Plan

Baseline snapshot:

```bash
cp main.py old_top_agent.py
```

Comparison command:

```bash
conda run --no-capture-output -n base python test_agent.py
```

Record win percentage, average ship delta, errors, and interpretation in [[../Durable Notes/Experiment Log]].

## Result

Command:

```bash
conda run --no-capture-output -n base python test_agent.py
```

Result:
- 49W / 51L / 0D / 0E, win% = 49.0% over 100 games.
- Ship delta: +1 at turn 40, +28 at turn 100, -445 at turn 350, -315 final.
- Planet delta: -1 final.
- Accumulated advantage: -23452.

## Disposition

Blocked / pending. The cluster term improved the early snapshots slightly but converted into worse midgame and final margins. Do not promote this version as the current best agent.

Possible pivot: keep the idea of follow-up captures, but reduce the score weight or require the cluster bonus to account for midgame defensibility and enemy-adjacent risk before it can outweigh simple capture efficiency.
