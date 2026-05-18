# Fleet Obstruction Handoff

## Problem

Fleets travel in a straight line from source to target. `aim_angle` correctly finds where an orbiting target *will be* at intercept time, but it does not check whether the straight-line path passes through any **intermediate planet** along the way — static or orbiting.

Two distinct cases:

1. **Static intermediate planet** — a stationary planet sits between source and target. The fleet's straight-line path always passes through it regardless of when it launches.
2. **Orbiting intermediate planet** — a planet on an orbital path is not in the way right now, but rotates into the fleet's trajectory during transit. This is turn-dependent: a launch that is clear on turn T may be blocked on turn T+1.

## Current Code State

### What exists

- `crosses_sun` (line 67) — segment-vs-circle test against the sun only. Static, no time dimension.
- `swept_circle_hit` (line 76) — checks whether a moving fleet segment hits a moving target circle over one turn. Used inside `first_hit_turn` to detect arrival at the *intended* target.
- `first_hit_turn` (line 95) — simulates the fleet step-by-step and calls `swept_circle_hit` against the target planet each turn. Also calls `crosses_sun`. Returns when the fleet hits the intended target or the sun.
- `aim_angle` (line 117) — iterates candidate intercept times and calls `first_hit_turn` to verify each angle.
- `intercept_travel_turns` (line 41) — estimates travel turns to an orbiting target by iterating orbit position. Used in scoring and planning.

### What is missing

`first_hit_turn` never calls `swept_circle_hit` against any planet *other than the intended target*. Intermediate planets are invisible to the path-finding. A fleet aimed past planet A at planet B will pass straight through A's radius with no detection.

## Proposed Approaches

### Option A — Feasibility filter in `score_target`

Add a `path_is_clear(src, target_id, num_ships, gs)` function that simulates the fleet trajectory (same step-by-step loop as `first_hit_turn`) and checks `swept_circle_hit` against every non-target planet at each turn. Return `False` if any hit is detected.

Call it inside `score_target` before computing the score:

```python
if not path_is_clear(src, target.id, available, gs):
    return -1e9
```

**Pros:**
- Simple. Blocked targets fall to the bottom of the scored list and get skipped.
- No changes to `aim_angle` or execution path.
- Feasibility is per-source, so different sources may still reach the same target from different angles.

**Cons:**
- `path_is_clear` is called for every source × target pair every turn. Cost = O(sources × targets × transit_turns × planets). Could be slow in dense games.
- Does not try to *route around* the obstacle — it just gives up.
- For orbiting obstructions the check must step through all transit turns (same loop as `first_hit_turn`), not just a static segment test.

**Implementation sketch:**

```python
def path_is_clear(src, target_id, num_ships, gs):
    target = gs.planet_by_id[target_id]
    angle = aim_angle(src.x, src.y, src.radius, target_id,
                      gs.planet_by_id, gs.orbiting_planet_ids,
                      gs.angular_velocity, num_ships)
    if angle is None:
        return False
    speed = fleet_speed(num_ships)
    dx, dy = math.cos(angle), math.sin(angle)
    fx = src.x + dx * (src.radius + LAUNCH_CLEARANCE)
    fy = src.y + dy * (src.radius + LAUNCH_CLEARANCE)
    max_turns = intercept_travel_turns(num_ships, src.x, src.y, target_id,
                                       gs.planet_by_id, gs.orbiting_planet_ids,
                                       gs.angular_velocity) + AIM_TURN_WINDOW
    for turn in range(1, max_turns + 1):
        old_fleet = (fx, fy)
        fx += dx * speed
        fy += dy * speed
        new_fleet = (fx, fy)
        for pid, planet in gs.planet_by_id.items():
            if pid == target_id:
                continue
            p_start = orbit_position(pid, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity, turn - 1)
            p_end   = orbit_position(pid, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity, turn)
            if swept_circle_hit(old_fleet, new_fleet, p_start, p_end, planet.radius):
                return False
    return True
```

Note: `aim_angle` is already called inside `aim_angle` verification — calling it again here is redundant. A cleaner version would refactor `first_hit_turn` to accept an optional `obstacle_ids` exclusion set, then call it once.

---

### Option B — Obstruction-aware `aim_angle`

Extend `first_hit_turn` to check all intermediate planets per turn step, and return `None` early if any non-target planet is hit. `aim_angle` would then naturally reject blocked angles and try adjacent intercept times.

```python
def first_hit_turn(from_x, from_y, source_radius, target_id, planet_by_id,
                   orbiting_planet_ids, angular_velocity, num_ships, angle, max_turns):
    ...
    for turn in range(1, max_turns + 1):
        ...
        # existing target hit check
        if swept_circle_hit(old_fleet, new_fleet, target_start, target_end, target.radius):
            return turn
        # NEW: intermediate planet obstruction
        for pid, obs in planet_by_id.items():
            if pid == target_id:
                continue
            obs_start = orbit_position(pid, planet_by_id, orbiting_planet_ids, angular_velocity, turn - 1)
            obs_end   = orbit_position(pid, planet_by_id, orbiting_planet_ids, angular_velocity, turn)
            if swept_circle_hit(old_fleet, new_fleet, obs_start, obs_end, obs.radius):
                return None  # blocked
        if crosses_sun(...):
            return None
```

`aim_angle` already iterates a window of candidate launch angles (via `AIM_TURN_WINDOW`). For some blocked paths, a slightly different intercept time avoids the obstruction naturally.

**Pros:**
- Fixes the root cause. Execution is correct, not just scored correctly.
- `aim_angle` returning `None` already causes `intents_to_moves` to skip the move — no scoring change needed.
- Handles the orbiting intermediate case correctly (turn-by-turn sweep).

**Cons:**
- More expensive per `aim_angle` call (already called at execution time; now O(planets) per step).
- If the only clear path requires a very different intercept time, `AIM_TURN_WINDOW` may not be wide enough to find it.
- Does not tell the scoring layer that the target is unreachable — the bot might commit ships in planning and then silently drop the move at execution.

---

### Option C — Adjacent planet barrage (attack plan idea)

If planet B is blocked, attack an adjacent planet A that *is* reachable. Once A is captured and used as a forward base, the launch angle to B from A may be unobstructed.

This is a higher-level strategic pattern rather than a geometry fix. It would require:
- Detecting that B is blocked from all current sources
- Scoring nearby planets for their *value as a forward base* toward B
- Reserving production from A explicitly for a follow-up strike on B

This could be built on top of either Option A (feasibility filter exposes which targets are blocked) or Option B (aim_angle returning None reliably). It is independent of the geometry fix and could be added later.

---

### Option D — Deferred launch (wait for the obstruction to rotate clear)

If the path to B is blocked this turn but the obstructing orbiting planet will have rotated out of the way in 1–2 turns, the optimal move is to **not launch this turn** and re-evaluate next turn on the clear window.

This is distinct from Option B. Option B finds a *longer intercept time* — the fleet launches now but aimed at where B will be many turns ahead, flying through a clear path. Option D delays the *launch itself*, keeping ships on the source planet and reconsidering next turn.

**Why this matters:**
- Launching now on a longer intercept wastes time in flight on a trajectory that may be suboptimal.
- Waiting 1–2 turns costs very little (ships keep accruing on source, target accrues slightly more garrison) but gets a shorter, direct flight path once the window opens.
- For orbiting obstructions the window recurs every orbital period, so the wait is bounded and predictable.

**How to detect the clear window:**
After determining the path is blocked this turn (via Option A's `path_is_clear`), probe ahead: check `path_is_clear` for launch at turn T+1, T+2, up to a small horizon (e.g. 5 turns). If a clear window exists within that horizon, return a `deferred` signal instead of `-1e9`.

**Interaction with `aim_angle` / Option B:**
`aim_angle` already iterates intercept times within `AIM_TURN_WINDOW`. When Option B is added, `aim_angle` naturally finds the *first clear intercept angle*, which could correspond to a slightly later arrival. This is not the same as deferring the launch — it is finding a longer flight path that avoids the obstacle. Both are valid but serve different scenarios:
- Short obstruction window (1–2 turns) → defer launch, take the short path later
- Long or permanent obstruction (static planet) → find alternate intercept angle or longer flight

**Implementation sketch:**

In `score_target`, after a blocked path is detected:

```python
# Check if a clear window opens within DEFER_HORIZON turns
DEFER_HORIZON = 5
for delay in range(1, DEFER_HORIZON + 1):
    if path_is_clear_at(src, target.id, num_ships, gs, launch_delay=delay):
        # Suppress this turn but keep score slightly positive to hold intent
        return DEFERRED_SCORE  # small positive constant, e.g. 0.001
return -1e9  # truly unreachable within horizon
```

The `DEFERRED_SCORE` keeps the target ranked above useless options but below genuinely free targets, so the source doesn't waste ships on something else while waiting.

A cleaner approach: have `path_is_clear` return `(is_clear: bool, turns_until_clear: int)` so the caller knows both whether to defer and for how long.

**Risk:** If many targets are deferred simultaneously, the bot may do nothing for 1–2 turns. Cap deferred targets per source to 1 to avoid stalling.

---

## Recommendation

**Short term:** Option A (feasibility filter in `score_target`) is the lowest-risk entry point. It is additive, does not touch `aim_angle` or `first_hit_turn`, and correctly prevents the bot from planning attacks it can't execute. Performance can be managed by caching `path_is_clear` results per (src.id, target.id) pair per turn.

**Option D** should be layered on top of Option A — once a blocked path is detected, probe the next few turns before giving up. This captures the orbiting-obstruction case where waiting 1–2 turns is clearly better than abandoning.

**Medium term:** Option B should replace the stop-gap — fixing the execution layer is more correct than filtering at the scoring layer.

**Long term:** Option C (adjacent planet barrage) is a genuine strategic improvement that becomes viable once obstruction is reliably detected.

## Key Files and Functions

| Symbol | File | Line | Role |
|---|---|---|---|
| `crosses_sun` | main.py | 67 | Static sun collision check |
| `swept_circle_hit` | main.py | 76 | Moving circle vs moving circle per turn |
| `first_hit_turn` | main.py | 95 | Step-by-step fleet simulation |
| `aim_angle` | main.py | 117 | Finds intercept angle, verifies with `first_hit_turn` |
| `intercept_travel_turns` | main.py | 41 | Orbit-aware travel time estimate |
| `orbit_position` | main.py | 58 | Planet position at future turn |
| `score_target` | main.py | 632 | Unified scoring function for all stages |
| `_capture_option` | main.py | ~480 | Plans capture commitment |
| `intents_to_moves` | main.py | ~850 | Converts intents to moves, calls `aim_angle` |

## State at Handoff

- `crosses_sun` is the only obstruction check that exists. It is used inside `first_hit_turn` (line 112).
- `swept_circle_hit` already handles the moving-circle geometry correctly. It just needs to be called for non-target planets.
- `aim_angle` returns `None` if no valid angle is found. `intents_to_moves` already handles `None` gracefully (skips the move).
- `score_target` is the right place for Option A's feasibility filter — it is the single unified scoring function for all stages.
