# Orbit Wars Game Rules Reference

Status: [[status-active]]
Type: [[design-note]]
Related: [[Orbit Wars Strategy And Feature Ideas]], [[Current Feature Families]], [[Data Inventory]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-high]]

---

## Subject

Compact rules reference for Orbit Wars strategy and implementation.

## Board And Win Condition

- Board is a continuous `100 x 100` space with origin at top-left.
- Sun is centered at `(50, 50)` with radius `10`.
- Fleets that cross the sun are destroyed.
- Planets and comets are placed with 4-fold mirror symmetry for fairness.
- Game lasts 500 turns unless elimination ends it earlier.
- Final score is total ships on owned planets plus owned fleets.
- Highest final ship count wins.

## Planets

Planets are represented as:

```text
[id, owner, x, y, radius, ships, production]
```

- `owner` is player id `0-3`, or `-1` for neutral.
- `radius = 1 + ln(production)`.
- `production` ranges from 1 to 5 and adds ships each turn when owned.
- Starting ships range from 5 to 99, skewed lower.
- Static planets are farther from center.
- Orbiting planets satisfy `orbital_radius + planet_radius < 50` and rotate around the sun at `0.025-0.05` radians per turn.
- Use `initial_planets` and `angular_velocity` from observations to predict orbiting planet positions.

## Home Planets

- A symmetric group is selected as the home-planet group.
- In 2-player games, players start diagonally opposite.
- In 4-player games, each player starts with one planet from the group.
- Home planets start with 10 ships.

## Fleets

Fleets are represented as:

```text
[id, owner, x, y, angle, from_planet_id, ships]
```

- Fleets travel in straight lines.
- Larger fleets move faster on a logarithmic speed curve.
- `1` ship moves at `1.0` unit per turn.
- Fleet speed approaches max speed, default `6.0`.
- A fleet is removed if it exits bounds, crosses the sun, or collides with a planet.
- Collision detection is continuous across the full movement segment.

## Comets

- Comets are temporary capturable planets.
- They spawn in symmetric groups of 4 at steps `50`, `150`, `250`, `350`, and `450`.
- Radius is `1.0`.
- Production is `1` ship per turn when owned.
- Comets leave the board and are removed with any garrisoned ships.
- Comets are removed before fleet launches, so a departing comet cannot launch.
- Observation fields include `comets` with full paths and `path_index`, plus `comet_planet_ids`.

## Turn Order

1. Comet expiration.
2. Comet spawning.
3. Fleet launch.
4. Production.
5. Fleet movement and collision checks.
6. Planet rotation and comet movement, including sweep collisions.
7. Combat resolution.

## Combat

- Arriving fleets are grouped by owner.
- The largest attacking force fights the second largest.
- If attackers tie, all attacking ships are destroyed.
- A surviving friendly attacker reinforces the planet.
- A surviving enemy attacker fights the garrison.
- If enemy attackers exceed garrison, the planet changes ownership and surplus becomes the new garrison.

## Strategy Consequences

- Launch calculations must consider moving targets and the sun.
- Production timing means launched ships leave before the planet produces that turn.
- Comets are valuable only if their remaining board lifetime and tactical position justify the capture cost.
- Endgame behavior should avoid fleets or comet garrisons that cannot contribute to final score.
