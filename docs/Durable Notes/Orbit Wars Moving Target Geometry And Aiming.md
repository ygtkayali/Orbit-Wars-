# Orbit Wars Moving Target Geometry And Aiming

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[geometry]]
Related: [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Hybrid Agent Architecture]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Improvement Pipeline Process]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Source: `main.py`
Priority: [[priority-high]]

---

## Subject

Current implemented geometry and aiming behavior for Orbit Wars fleets.

This note documents the geometry layer in the current best `main.py`. It is the source context for future ideas that affect movement, orbit prediction, sun avoidance, moving-target collision, launch angle selection, or travel-time estimation.

## Current Design

The geometry layer treats fleet targeting as a deterministic mechanics problem:

- compute fleet speed from ship count,
- estimate travel time from speed and distance,
- predict future orbiting planet positions,
- reject paths that cross the sun,
- simulate segment movement against a moving circular target,
- return an angle only when a hit is predicted.

Strategy chooses where and how many ships to send. Geometry decides whether the intended target can be aimed at mechanically.

## Core Mechanics

Fleet speed:
- `fleet_speed(num_ships)` uses the Orbit Wars logarithmic speed curve and caps speed at `MAX_FLEET_SPEED`.
- Single-ship fleets move at speed `1.0`.
- `travel_time(num_ships, dist)` rounds up distance divided by computed speed.

Orbit prediction:
- `orbit_position(...)` returns current coordinates for static planets.
- Orbiting planets rotate around the sun using the observation's `angular_velocity`.
- Orbiting status is derived from the initial planet positions and `ROTATION_RADIUS_LIMIT`.

Sun avoidance:
- `crosses_sun(...)` checks the closest point from the fleet segment to the sun center.
- A path is considered blocked when that segment passes inside `SUN_RADIUS`.

Moving target hit detection:
- `swept_circle_hit(...)` solves relative motion between the fleet segment and the target segment.
- This avoids relying only on endpoint distance, which can miss fast crossings.

## Aiming Flow

`aim_angle(...)` uses a two-pass approach.

First pass:
- estimate an initial arrival turn from current distance and fleet speed,
- predict the target position at that turn,
- compute the angle to the predicted position,
- verify the angle with `first_hit_turn(...)`,
- update the travel-turn estimate and repeat for a bounded number of iterations.

Fallback scan:
- scan a turn window around the estimated arrival turn,
- use a larger window for orbiting targets,
- return the first angle that produces a verified hit,
- return `None` when no verified angle is found.

`first_hit_turn(...)` is the verification loop. It advances the fleet one turn at a time, checks swept collision against the target's motion for that turn, and rejects the path if the fleet crosses the sun first.

## Current Parameters

- `SUN_X = CENTER`
- `SUN_Y = CENTER`
- `SUN_RADIUS = 10.0`
- `MAX_FLEET_SPEED = 6.0`
- `LAUNCH_CLEARANCE = 0.1`
- `AIM_ITERATIONS = 10`
- `AIM_TURN_WINDOW = 6`

The orbiting-target fallback window is currently widened to `AIM_TURN_WINDOW * 3`.

## Why This Matters

Orbit Wars planets can move, fleets move in straight lines, and fleets are destroyed when crossing the sun. A target that looks reachable by static distance can still be missed, blocked, or mistimed.

This layer prevents strategic code from needing to reason about low-level movement correctness. Future strategy experiments should assume this geometry behavior unless the experiment hypothesis specifically targets aiming or movement mechanics.

## Constraints

- Keep geometry free of strategic target selection.
- Keep raw observation parsing out of geometry.
- Keep execution responsible for dropping unaimable intents.
- Do not treat `aim_angle(...) is None` as a strategy decision by itself; it only means this mechanics layer could not verify a hit.
- Any changes to speed, orbit, sun checks, or swept collision should be tested as their own improvement-pipeline hypothesis.

## Known Limits

- The fallback scan returns the first verified angle, not necessarily the globally best or lowest-risk angle.
- `aim_angle(...)` does not report diagnostics about why an angle failed.
- Sun avoidance is checked along simulated fleet segments, but strategy does not yet learn from repeated sun-blocked assignments.
- The current iteration/window constants are heuristic and not separately benchmarked.

## Open Questions

- Should failed aim attempts produce diagnostics for the strategy layer?
- Should the aiming function prefer shorter verified hit times or safer sun clearance when multiple angles work?
- Should geometry expose a cheap reachability precheck before strategy scores a target?
- Are the current iteration and scan-window constants enough for all orbiting target cases?
