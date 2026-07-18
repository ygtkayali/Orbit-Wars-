"""Sensing helpers for the flow planner.

Two survivors of the old analysis layer:
  - `_inbound_fleet_waves` — orbital-aware (fleet, eta, ships) attribution of
    in-flight fleets to the planet they will hit; the input to `FlowSim`'s
    do-nothing projection.
  - `compute_exposure_pressure` — threat from enemy planets whose orbit is
    *closing* on a planet (future launches the projection cannot see); feeds
    the capture-score exposure penalty and the front objective's sustain term.
"""
import math

from .constants import (
    EXPOSURE_HORIZON,
    EXPOSURE_WEIGHT,
    MAX_INBOUND_ETA,
    SUN_X,
    SUN_Y,
)
from .geometry import distance, fleet_speed, orbit_position, travel_time


def compute_exposure_pressure(planet, enemy_planets, planet_by_id,
                              orbiting_planet_ids, angular_velocity,
                              horizon=EXPOSURE_HORIZON):
    """Sum of potential threat from enemy planets whose distance is closing.

    For each enemy planet, projects positions over `horizon` turns and
    checks if the distance is decreasing.  Closing enemies contribute
    `(enemy_strength_at_closest / travel_time_at_closest) * EXPOSURE_WEIGHT`,
    scaled so nearer + stronger enemies dominate.
    """
    total = 0.0
    for ep in enemy_planets:
        my_pos_now = orbit_position(planet.id, planet_by_id,
                                    orbiting_planet_ids, angular_velocity, 0)
        ep_pos_now = orbit_position(ep.id, planet_by_id,
                                    orbiting_planet_ids, angular_velocity, 0)
        dist_now = distance(my_pos_now[0], my_pos_now[1],
                            ep_pos_now[0], ep_pos_now[1])

        min_dist = dist_now
        min_t = 0
        closing = False
        for T in range(1, horizon + 1):
            my_pos = orbit_position(planet.id, planet_by_id,
                                    orbiting_planet_ids, angular_velocity, T)
            ep_pos = orbit_position(ep.id, planet_by_id,
                                    orbiting_planet_ids, angular_velocity, T)
            d = distance(my_pos[0], my_pos[1], ep_pos[0], ep_pos[1])
            if d < min_dist:
                min_dist = d
                min_t = T
                closing = True

        if not closing or min_dist < 1.0:
            continue

        enemy_strength = ep.ships + ep.production * min_t
        tt = travel_time(enemy_strength, min_dist)
        if tt <= 0:
            continue
        total += EXPOSURE_WEIGHT * enemy_strength / tt

    return total


def _inbound_fleet_waves(planet_id, fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    target = planet_by_id.get(planet_id)
    if target is None:
        return []
    is_orbiting = (orbiting_planet_ids is not None
                   and planet_id in orbiting_planet_ids
                   and angular_velocity != 0.0)
    waves = []
    for fleet in fleets:
        dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
        to_tx, to_ty = target.x - fleet.x, target.y - fleet.y
        if is_orbiting:
            # The fleet was aimed at the planet's future position, not its current
            # one.  Use the distance along the fleet's ray to the planet's orbital
            # circle (quadratic ray-circle intersection) as the ETA, then project
            # the planet forward by that many turns.
            orb_r = math.hypot(target.x - SUN_X, target.y - SUN_Y)
            ex, ey = fleet.x - SUN_X, fleet.y - SUN_Y
            b    = 2.0 * (ex * dx + ey * dy)
            c    = ex * ex + ey * ey - orb_r * orb_r
            disc = b * b - 4.0 * c          # a = dx²+dy² = 1
            if disc < 0.0:
                continue                    # ray misses the orbit entirely
            root = math.sqrt(disc)
            t_near = (-b - root) * 0.5
            t_far  = (-b + root) * 0.5
            if t_near < 0.0:
                if t_far <= 0.0:
                    continue                # orbit entirely behind the fleet
                # fleet inside orbital shell — project to where the planet will be
                # when the fleet's ray exits the orbital circle (t_far intercept).
                eta   = t_far / fleet_speed(fleet.ships)
                theta = math.atan2(target.y - SUN_Y, target.x - SUN_X) + angular_velocity * eta
                to_tx = SUN_X + orb_r * math.cos(theta) - fleet.x
                to_ty = SUN_Y + orb_r * math.sin(theta) - fleet.y
            else:
                if t_near <= 0.0:
                    continue
                eta   = t_near / fleet_speed(fleet.ships)
                theta = math.atan2(target.y - SUN_Y, target.x - SUN_X) + angular_velocity * eta
                to_tx = SUN_X + orb_r * math.cos(theta) - fleet.x
                to_ty = SUN_Y + orb_r * math.sin(theta) - fleet.y
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < target.radius:
            dist = math.hypot(to_tx, to_ty)
            if dist / fleet_speed(fleet.ships) > MAX_INBOUND_ETA:
                continue
            waves.append((fleet, math.ceil(dist / fleet_speed(fleet.ships)), fleet.ships))
    return waves
