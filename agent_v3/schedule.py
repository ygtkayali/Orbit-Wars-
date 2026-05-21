"""Per-target arrival schedule.

`ArrivalSchedule[target_id]` is the list of friendly ship arrivals at that
target — both *observed* (already in flight) and *planned* (new launches
this turn). The allocator reads this to size remaining demand and writes
back as it commits new launches.

Unifying observed and planned arrivals is the design payoff: friendly
inbound is no longer a separate side-channel that the allocator forgets
about. Defend and Capture demand are sized against the same combined
arrival total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import SUN_X, SUN_Y, SUN_RADIUS
from .geometry import (
    fleet_speed,
    orbit_position,
    swept_circle_hit,
)

_MAX_PREDICT_TURNS = 80


@dataclass(frozen=True)
class Arrival:
    source_id: int       # owning planet (-1 if unknown / synthetic)
    ships: int
    arrival_turn: int    # turns from now, not absolute game turn
    planned: bool        # True for new allocations, False for observed in-flight


class ArrivalSchedule:
    """target_id -> list[Arrival], grouped and chronologically sorted on read."""

    def __init__(self):
        self._by_target: dict[int, list[Arrival]] = {}

    def add(self, target_id: int, arrival: Arrival) -> None:
        self._by_target.setdefault(target_id, []).append(arrival)

    def arrivals(self, target_id: int) -> list[Arrival]:
        return sorted(self._by_target.get(target_id, []), key=lambda a: a.arrival_turn)

    def total_by(self, target_id: int, deadline: float) -> int:
        return sum(a.ships for a in self._by_target.get(target_id, [])
                   if a.arrival_turn <= deadline)

    def all_target_ids(self) -> list[int]:
        return list(self._by_target.keys())


def predict_fleet_target(fleet, planet_by_id, orbiting_planet_ids,
                         angular_velocity: float,
                         max_turns: int = _MAX_PREDICT_TURNS) -> tuple[int | None, int | None]:
    """Step a single in-flight fleet forward turn by turn; return the first
    planet it hits and the turn count, or (None, None) if it expires / hits the sun.
    """
    speed = fleet_speed(fleet.ships)
    dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
    fx, fy = fleet.x, fleet.y
    obstacle_ids = list(planet_by_id.keys())
    for turn in range(1, max_turns + 1):
        old = (fx, fy)
        fx += dx * speed
        fy += dy * speed
        new = (fx, fy)
        # Sun collision: dead fleet, no arrival.
        if _segment_hits_sun(old, new):
            return None, None
        for pid in obstacle_ids:
            p = planet_by_id[pid]
            os_ = orbit_position(pid, planet_by_id, orbiting_planet_ids, angular_velocity, turn - 1)
            oe_ = orbit_position(pid, planet_by_id, orbiting_planet_ids, angular_velocity, turn)
            if swept_circle_hit(old, new, os_, oe_, p.radius):
                return pid, turn
    return None, None


def _segment_hits_sun(a: tuple[float, float], b: tuple[float, float]) -> bool:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return math.hypot(a[0] - SUN_X, a[1] - SUN_Y) < SUN_RADIUS
    t = max(0.0, min(1.0, ((SUN_X - a[0]) * dx + (SUN_Y - a[1]) * dy) / l2))
    return math.hypot(a[0] + t * dx - SUN_X, a[1] + t * dy - SUN_Y) < SUN_RADIUS


def build_initial_schedule(gs) -> ArrivalSchedule:
    """Pre-populate from observed friendly fleets only.

    Enemy fleets are tracked separately by `threats.gather_threat_waves`
    (per-target, not in this schedule). Keeping enemy and friendly in
    distinct structures preserves clear demand vs supply semantics.
    """
    schedule = ArrivalSchedule()
    for fleet in gs.my_fleets:
        target_id, eta = predict_fleet_target(
            fleet, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
        )
        if target_id is None or eta is None:
            continue
        schedule.add(target_id, Arrival(
            source_id=int(getattr(fleet, "from_planet_id", -1)),
            ships=int(fleet.ships),
            arrival_turn=int(eta),
            planned=False,
        ))
    return schedule
