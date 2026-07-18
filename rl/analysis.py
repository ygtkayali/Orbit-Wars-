import math

from .constants import *
from .geometry import distance, fleet_speed, orbit_position, travel_time


def effective_garrison(planet, travel_turns):
    return planet.ships + planet.production * travel_turns


def _gather_threat_waves(planet, enemy_fleets, planet_by_id,
                         orbiting_planet_ids=None, angular_velocity=0.0):
    is_orbiting = (orbiting_planet_ids is not None
                   and planet.id in orbiting_planet_ids
                   and angular_velocity != 0.0)
    waves = []
    for fleet in enemy_fleets:
        dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
        to_tx, to_ty = planet.x - fleet.x, planet.y - fleet.y
        fleet_eta = None
        if is_orbiting:
            orb_r = math.hypot(planet.x - SUN_X, planet.y - SUN_Y)
            ex, ey = fleet.x - SUN_X, fleet.y - SUN_Y
            b    = 2.0 * (ex * dx + ey * dy)
            c    = ex * ex + ey * ey - orb_r * orb_r
            disc = b * b - 4.0 * c
            if disc < 0.0:
                continue
            root  = math.sqrt(disc)
            t_near = (-b - root) * 0.5
            t_far  = (-b + root) * 0.5
            t_int  = t_far if t_near < 0.0 else t_near
            if t_int <= 0.0:
                continue
            eta_f  = t_int / fleet_speed(fleet.ships)
            theta  = math.atan2(planet.y - SUN_Y, planet.x - SUN_X) + angular_velocity * eta_f
            to_tx  = SUN_X + orb_r * math.cos(theta) - fleet.x
            to_ty  = SUN_Y + orb_r * math.sin(theta) - fleet.y
            fleet_eta = math.ceil(eta_f)
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < planet.radius:
            if fleet_eta is None:
                fleet_eta = math.ceil(math.hypot(to_tx, to_ty) / fleet_speed(fleet.ships))
            waves.append((fleet_eta, fleet.ships))
    waves.sort()
    return waves


def threat_info_from_waves(planet, waves):
    """threat_info given precomputed (sorted) enemy threat waves -- lets a caller
    that already gathered the waves avoid recomputing them. Bit-identical to
    threat_info's body."""
    if not waves:
        return 0.0, float("inf")
    garrison = float(planet.ships)
    prev_tick = 0
    for eta, ships in waves:
        garrison += planet.production * (eta - prev_tick)
        garrison -= ships
        if garrison < 0:
            return -garrison, eta
        prev_tick = eta
    return 0.0, float("inf")


def threat_info(planet, enemy_fleets, planet_by_id,
                orbiting_planet_ids=None, angular_velocity=0.0):
    return threat_info_from_waves(planet, _gather_threat_waves(
        planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity))


def required_garrison_from_waves(planet, waves):
    """_required_garrison given precomputed enemy threat waves. Bit-identical."""
    if not waves:
        return 0.0
    required = 0.0
    cum_enemy = 0.0
    for eta, ships in waves:
        cum_enemy += ships
        # garrison G survives this prefix if: G + production*eta >= cum_enemy + 1
        needed = max(0.0, cum_enemy - planet.production * eta + 1)
        required = max(required, needed)
    return required


def _required_garrison(planet, enemy_fleets, planet_by_id,
                        orbiting_planet_ids=None, angular_velocity=0.0):
    """Minimum ships needed NOW so the planet survives all incoming enemy waves."""
    return required_garrison_from_waves(planet, _gather_threat_waves(
        planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity))


def threat_level(planet, enemy_fleets, planet_by_id,
                 orbiting_planet_ids=None, angular_velocity=0.0):
    tl, _ = threat_info(planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    return tl


def anticipated_threat_gap(planet, enemy_fleets, my_fleets, planet_by_id,
                           orbiting_planet_ids=None, angular_velocity=0.0,
                           horizon=FUTURE_THREAT_HORIZON):
    """Largest projected garrison deficit within `horizon`, friendly-aware.

    Walks the combined enemy+friendly wave timeline and tracks the worst
    point at which `ships + production*T + friendly_cum - enemy_cum` goes
    negative. Returns (worst_gap, worst_eta), or (0, None) if no enemy
    waves are inbound or the planet stays solvent across the horizon.
    """
    enemy_waves = _gather_threat_waves(
        planet, enemy_fleets, planet_by_id,
        orbiting_planet_ids, angular_velocity,
    )
    friendly_waves = sorted(_inbound_waves(
        planet.id, my_fleets, planet_by_id,
        orbiting_planet_ids, angular_velocity,
    ))
    return anticipated_threat_gap_from_waves(planet, enemy_waves, friendly_waves, horizon)


def anticipated_threat_gap_from_waves(planet, enemy_waves, friendly_waves,
                                      horizon=FUTURE_THREAT_HORIZON):
    """anticipated_threat_gap given precomputed (sorted) enemy threat waves and
    (sorted) friendly inbound waves -- bit-identical to the gathered-then-walked
    body, so a caller holding the waves skips re-gathering them."""
    if not enemy_waves:
        return 0, None
    enemy_cum = 0
    friendly_cum = 0
    e_idx = f_idx = 0
    worst_gap = 0
    worst_eta = None
    for T in range(1, horizon + 1):
        while e_idx < len(enemy_waves) and enemy_waves[e_idx][0] <= T:
            enemy_cum += enemy_waves[e_idx][1]
            e_idx += 1
        while f_idx < len(friendly_waves) and friendly_waves[f_idx][0] <= T:
            friendly_cum += friendly_waves[f_idx][1]
            f_idx += 1
        garrison = planet.ships + planet.production * T + friendly_cum - enemy_cum
        gap = -garrison
        if gap > worst_gap:
            worst_gap = gap
            worst_eta = T
    return worst_gap, worst_eta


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
    # planet's own position over the horizon is independent of which enemy we
    # compare against -- compute it ONCE instead of per enemy (was the inner
    # redundancy). Bit-identical: same orbit_position values, same order.
    my_pos = [orbit_position(planet.id, planet_by_id,
                             orbiting_planet_ids, angular_velocity, T)
              for T in range(0, horizon + 1)]
    for ep in enemy_planets:
        ep_pos_now = orbit_position(ep.id, planet_by_id,
                                    orbiting_planet_ids, angular_velocity, 0)
        dist_now = distance(my_pos[0][0], my_pos[0][1],
                            ep_pos_now[0], ep_pos_now[1])

        min_dist = dist_now
        min_t = 0
        closing = False
        for T in range(1, horizon + 1):
            ep_pos = orbit_position(ep.id, planet_by_id,
                                    orbiting_planet_ids, angular_velocity, T)
            d = distance(my_pos[T][0], my_pos[T][1], ep_pos[0], ep_pos[1])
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


def compute_danger_zone_strength(planet, enemy_planets, planet_by_id,
                                 orbiting_planet_ids, angular_velocity):
    """Total ship count of enemy planets currently within DANGER_ZONE_RADIUS."""
    my_pos = orbit_position(planet.id, planet_by_id, orbiting_planet_ids, angular_velocity, 0)
    total = 0.0
    for ep in enemy_planets:
        ep_pos = orbit_position(ep.id, planet_by_id, orbiting_planet_ids, angular_velocity, 0)
        if distance(my_pos[0], my_pos[1], ep_pos[0], ep_pos[1]) <= DANGER_ZONE_RADIUS:
            total += ep.ships
    return total


def closing_threat_to(src, target, planet_by_id, orbiting_planet_ids, angular_velocity,
                      horizon=EXPOSURE_HORIZON):
    """Closing threat contribution of one enemy planet toward src over the horizon."""
    src_pos_now = orbit_position(src.id, planet_by_id, orbiting_planet_ids, angular_velocity, 0)
    ep_pos_now  = orbit_position(target.id, planet_by_id, orbiting_planet_ids, angular_velocity, 0)
    dist_now = distance(src_pos_now[0], src_pos_now[1], ep_pos_now[0], ep_pos_now[1])
    min_dist, min_t, closing = dist_now, 0, False
    for T in range(1, horizon + 1):
        src_pos = orbit_position(src.id, planet_by_id, orbiting_planet_ids, angular_velocity, T)
        ep_pos  = orbit_position(target.id, planet_by_id, orbiting_planet_ids, angular_velocity, T)
        d = distance(src_pos[0], src_pos[1], ep_pos[0], ep_pos[1])
        if d < min_dist:
            min_dist, min_t, closing = d, T, True
    if not closing or min_dist < 1.0:
        return 0.0
    strength = target.ships + target.production * min_t
    tt = travel_time(strength, min_dist)
    return strength / tt if tt > 0 else 0.0


def combat_readiness_target(planet, enemy_planets, eta_cap, fraction):
    """Ships this planet should keep stationed to be combat-ready: the enemy strike that
    could LAND here within `eta_cap` turns (each enemy planet's launchable garrison grown
    by its production over the travel), scaled by `fraction`. Naturally ~0 when no enemy
    is in range, so safe/early planets keep full expansion tempo -- the readiness reserve
    only bites where an enemy can actually reach."""
    reachable = 0.0
    for ep in enemy_planets:
        d = distance(ep.x, ep.y, planet.x, planet.y)
        tt = travel_time(max(1, int(ep.ships)), d)
        if tt <= eta_cap:
            reachable += ep.ships + ep.production * tt
    return fraction * reachable


def planet_value(planet, turns_remaining):
    return planet.production ** PROD_VALUE_EXP * turns_remaining



def _inbound_ships(planet_id, fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return sum(
        ships for _, ships in _inbound_waves(
            planet_id, fleets, planet_by_id, orbiting_planet_ids, angular_velocity
        )
    )


def inbound_owner_waves(planet_id, fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return [
        (eta, fleet.owner, ships)
        for fleet, eta, ships in _inbound_fleet_waves(
            planet_id, fleets, planet_by_id, orbiting_planet_ids, angular_velocity
        )
    ]


def _inbound_waves(planet_id, fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return [
        (eta, ships)
        for _, eta, ships in _inbound_fleet_waves(
            planet_id, fleets, planet_by_id, orbiting_planet_ids, angular_velocity
        )
    ]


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


def inbound_friendly_ships(planet_id, my_fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return _inbound_ships(planet_id, my_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)


def inbound_enemy_ships(planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return _inbound_ships(planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)


def inbound_enemy_pressure(planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    """ETA-weighted enemy threat: sum of ships/eta for each inbound fleet.

    Imminent fleets dominate; distant fleets contribute proportionally less.
    """
    return sum(
        ships / eta
        for eta, ships in _inbound_waves(
            planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity
        )
        if eta > 0
    )


def inbound_contest_fleet(planet_id, enemy_fleets, planet_by_id,
                          orbiting_planet_ids=None, angular_velocity=0.0):
    """Closest enemy fleet inbound to planet_id: returns (eta, ships) or None."""
    waves = _inbound_waves(planet_id, enemy_fleets, planet_by_id,
                           orbiting_planet_ids, angular_velocity)
    return min(waves, key=lambda w: w[0]) if waves else None


def inbound_friendly_ships_near_eta(planet_id, my_fleets, planet_by_id, arrival_eta,
                                    orbiting_planet_ids=None, angular_velocity=0.0,
                                    window=1):
    return sum(
        ships for eta, ships in _inbound_waves(
            planet_id, my_fleets, planet_by_id, orbiting_planet_ids, angular_velocity
        )
        if abs(eta - arrival_eta) <= window
    )
