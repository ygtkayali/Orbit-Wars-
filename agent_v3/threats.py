"""Enemy fleet threat detection.

Ported from main.py:200-270. These functions are pure analysis primitives
used by objectives (to size Defend demand), allocator (to bound deadlines),
and schedule (to pre-populate enemy arrival entries).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import SUN_X, SUN_Y
from .geometry import fleet_speed


@dataclass(frozen=True)
class ThreatWave:
    eta: int
    ships: int


def gather_threat_waves(planet, enemy_fleets,
                        orbiting_planet_ids=None,
                        angular_velocity: float = 0.0) -> list[ThreatWave]:
    """Return enemy fleet arrivals targeting `planet`, sorted by ETA.

    Handles both straight-line interception and orbital-target interception
    (planets near the sun rotate; enemy fleets aim a lead angle).
    """
    is_orbiting = (orbiting_planet_ids is not None
                   and planet.id in orbiting_planet_ids
                   and angular_velocity != 0.0)
    waves: list[ThreatWave] = []
    for fleet in enemy_fleets:
        dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
        to_tx, to_ty = planet.x - fleet.x, planet.y - fleet.y
        fleet_eta = None
        if is_orbiting:
            orb_r = math.hypot(planet.x - SUN_X, planet.y - SUN_Y)
            ex, ey = fleet.x - SUN_X, fleet.y - SUN_Y
            b = 2.0 * (ex * dx + ey * dy)
            c = ex * ex + ey * ey - orb_r * orb_r
            disc = b * b - 4.0 * c
            if disc < 0.0:
                continue
            root = math.sqrt(disc)
            t_near = (-b - root) * 0.5
            t_far = (-b + root) * 0.5
            t_int = t_far if t_near < 0.0 else t_near
            if t_int <= 0.0:
                continue
            eta_f = t_int / fleet_speed(fleet.ships)
            theta = math.atan2(planet.y - SUN_Y, planet.x - SUN_X) + angular_velocity * eta_f
            to_tx = SUN_X + orb_r * math.cos(theta) - fleet.x
            to_ty = SUN_Y + orb_r * math.sin(theta) - fleet.y
            fleet_eta = math.ceil(eta_f)
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < planet.radius:
            if fleet_eta is None:
                fleet_eta = math.ceil(math.hypot(to_tx, to_ty) / fleet_speed(fleet.ships))
            waves.append(ThreatWave(eta=fleet_eta, ships=fleet.ships))
    waves.sort(key=lambda w: w.eta)
    return waves


def threat_deficit(planet, waves: list[ThreatWave]) -> tuple[float, float]:
    """How many ships the planet falls short by, and when it first dies.

    Returns (deficit, eta). deficit > 0 means the planet is captured at `eta`
    unless reinforced. deficit == 0 means it survives all queued waves.
    """
    if not waves:
        return 0.0, math.inf
    garrison = float(planet.ships)
    prev_tick = 0
    for w in waves:
        garrison += planet.production * (w.eta - prev_tick)
        garrison -= w.ships
        if garrison < 0:
            return -garrison, float(w.eta)
        prev_tick = w.eta
    return 0.0, math.inf


def required_garrison(planet, waves: list[ThreatWave]) -> float:
    """Minimum garrison now so the planet survives every wave."""
    if not waves:
        return 0.0
    required = 0.0
    cum_enemy = 0.0
    for w in waves:
        cum_enemy += w.ships
        needed = max(0.0, cum_enemy - planet.production * w.eta + 1)
        if needed > required:
            required = needed
    return required
