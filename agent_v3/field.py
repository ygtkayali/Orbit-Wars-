"""Influence field + spatial role derivation.

Every owned planet is labelled with exactly one role each turn, derived from
the geometry of the board rather than from per-source heuristics.

  BACKLINE  - deep in friendly territory, no enemy within FRONT_RADIUS.
              Pure producer; ships flow outward.
  MIDFIELD  - friendly side but touches contested space (neutral within reach
              or enemy within MID_RADIUS). Stages and reinforces.
  FRONTLINE - one of the closest allies to enemy mass (enemy within
              FRONT_RADIUS) and not isolated. Defends and pressures.
  OUTPOST   - has enemy within FRONT_RADIUS but is farther from any other
              ally than from that enemy. Hold or trade.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

# Tunable thresholds. Board is roughly 100x100 with the sun at (50,50).
FRONT_RADIUS = 30.0
MID_RADIUS = 55.0
NEUTRAL_REACH = 25.0
INFLUENCE_HALFLIFE = 30.0


class Role(str, Enum):
    BACKLINE = "backline"
    MIDFIELD = "midfield"
    FRONTLINE = "frontline"
    OUTPOST = "outpost"


@dataclass(frozen=True)
class PlanetField:
    planet_id: int
    role: Role
    ally_pressure: float
    enemy_pressure: float
    nearest_enemy_dist: float
    nearest_ally_dist: float
    nearest_neutral_dist: float

    @property
    def net_pressure(self) -> float:
        return self.ally_pressure - self.enemy_pressure


@dataclass(frozen=True)
class Field:
    by_planet: dict[int, PlanetField]
    ally_total_strength: float
    enemy_total_strength: float

    def role(self, planet_id: int) -> Role:
        return self.by_planet[planet_id].role


def _strength(planet) -> float:
    """One-number proxy for how much force a planet contributes.

    Ships plus a short-horizon production forecast. Production matters because
    a 0-ship backline with high production is still a strong supply node.
    """
    return float(planet.ships) + 5.0 * float(planet.production)


def _decay(dist: float) -> float:
    return math.exp(-math.log(2.0) * dist / INFLUENCE_HALFLIFE)


def _pressure(x: float, y: float, planets) -> float:
    total = 0.0
    for p in planets:
        d = math.hypot(p.x - x, p.y - y)
        total += _strength(p) * _decay(d)
    return total


def _nearest_distance(x: float, y: float, planets, exclude_id: int | None = None) -> float:
    best = math.inf
    for p in planets:
        if exclude_id is not None and p.id == exclude_id:
            continue
        d = math.hypot(p.x - x, p.y - y)
        if d < best:
            best = d
    return best


def _classify(d_enemy: float, d_ally_other: float, d_neutral: float) -> Role:
    if math.isinf(d_enemy):
        return Role.BACKLINE
    if d_enemy < FRONT_RADIUS:
        if d_ally_other > MID_RADIUS:
            return Role.OUTPOST
        return Role.FRONTLINE
    if d_neutral < NEUTRAL_REACH or d_enemy < MID_RADIUS:
        return Role.MIDFIELD
    return Role.BACKLINE


def compute_field(my_planets, enemy_planets, neutral_planets) -> Field:
    """Pure: build the influence field from raw planet lists."""
    ally_total = sum(_strength(p) for p in my_planets)
    enemy_total = sum(_strength(p) for p in enemy_planets)

    by_planet: dict[int, PlanetField] = {}
    for p in my_planets:
        d_e = _nearest_distance(p.x, p.y, enemy_planets)
        d_a = _nearest_distance(p.x, p.y, my_planets, exclude_id=p.id)
        d_n = _nearest_distance(p.x, p.y, neutral_planets)
        ally_p = _pressure(p.x, p.y, my_planets)
        enemy_p = _pressure(p.x, p.y, enemy_planets)
        by_planet[p.id] = PlanetField(
            planet_id=p.id,
            role=_classify(d_e, d_a, d_n),
            ally_pressure=ally_p,
            enemy_pressure=enemy_p,
            nearest_enemy_dist=d_e,
            nearest_ally_dist=d_a,
            nearest_neutral_dist=d_n,
        )
    return Field(
        by_planet=by_planet,
        ally_total_strength=ally_total,
        enemy_total_strength=enemy_total,
    )


def field_from_state(gs) -> Field:
    """Convenience wrapper for GameState."""
    return compute_field(gs.my_planets, gs.enemy_planets, gs.neutral_planets)
