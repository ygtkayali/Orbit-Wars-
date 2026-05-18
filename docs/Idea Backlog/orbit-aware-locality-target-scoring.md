# Orbit-Aware Locality Target Scoring

Status: [[status-draft]]
Type: [[idea-note]]
Tags: [[strategy]], [[geometry]]
Related: [[../Durable Notes/Orbit Wars Improvement Pipeline Process]], [[../Durable Notes/Orbit Wars Stage Strategy And Target Selection]], [[../Durable Notes/Orbit Wars Moving Target Geometry And Aiming]], [[../Durable Notes/Orbit Wars Game Rules Reference]], [[../Durable Notes/Experiment Log]]
Created: 2026-05-16
Last Reviewed: 2026-05-16
Priority: [[priority-high]]

---

## Hypothesis

Change target scoring to reward low-travel-time expansion from the closest owned planet because far easy captures consume early turns that could build production closer and safer.

## Source Observation

An agent may see a faraway planet that is easy to conquer, but the fleet travel time can waste important early turns. A closer capture can start producing sooner and create a better next launch point.

This should apply to static and moving planets. Travel-time estimates should account for orbit direction: a moving planet coming toward the source is not equivalent to one moving away.

## Proposed Change

Add an orbit-aware locality term to target scoring:

- evaluate targets relative to the closest viable owned source,
- prefer captures with shorter verified or estimated arrival time,
- use predicted orbit position when estimating travel time for moving planets,
- avoid overvaluing far low-garrison targets when closer safe growth is available.

## Grounding

Decided:
- Fleets travel in straight lines and larger fleets move faster on a logarithmic curve.
- Orbiting planets rotate around the sun and can be predicted from `initial_planets` and `angular_velocity`.
- Current scoring already includes travel turns, but the observed behavior suggests far easy captures may still be overvalued.

Proposed:
- Local expansion should be rewarded more strongly in early and maybe mid game.
- Moving target travel-time scoring should consider whether the orbit is improving or worsening reachability.

Unclear:
- Whether this should reuse current `aim_angle`/travel estimates directly or add a cheaper scoring approximation.
- Whether the locality reward should decay by stage.

## Experiment Boundary

One bounded strategy and geometry-informed scoring experiment: change the target score's travel/locality component. Do not change launch sizing, target cluster scoring, production value, or the geometry verifier in the same experiment.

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
