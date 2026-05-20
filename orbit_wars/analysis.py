import math

from .constants import MAX_INBOUND_ETA, PROD_VALUE_EXP, SECURITY_HALFLIFE, SUN_X, SUN_Y
from .geometry import distance, fleet_speed

_target_ledger: dict[int, int] = {}
_target_ledger_grace_until: dict[int, int] = {}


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


def threat_info(planet, enemy_fleets, planet_by_id,
                orbiting_planet_ids=None, angular_velocity=0.0):
    waves = _gather_threat_waves(planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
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


def _required_garrison(planet, enemy_fleets, planet_by_id,
                        orbiting_planet_ids=None, angular_velocity=0.0):
    """Minimum ships needed NOW so the planet survives all incoming enemy waves."""
    waves = _gather_threat_waves(planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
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


def threat_level(planet, enemy_fleets, planet_by_id,
                 orbiting_planet_ids=None, angular_velocity=0.0):
    tl, _ = threat_info(planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    return tl




def planet_value(planet, turns_remaining):
    return planet.production ** PROD_VALUE_EXP * turns_remaining


def surplus_ships(planet, retention_floor):
    return max(0, planet.ships - retention_floor)


def _inbound_ships(planet_id, fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    target = planet_by_id.get(planet_id)
    if target is None:
        return 0
    is_orbiting = (orbiting_planet_ids is not None
                   and planet_id in orbiting_planet_ids
                   and angular_velocity != 0.0)
    total = 0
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
                # fleet inside orbital shell — use current planet position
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
            total += fleet.ships
    return total


def inbound_friendly_ships(planet_id, my_fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return _inbound_ships(planet_id, my_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)


def inbound_enemy_ships(planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return _inbound_ships(planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)


def _refresh_target_ledger(gs):
    for tid in list(_target_ledger_grace_until):
        if tid not in _target_ledger:
            del _target_ledger_grace_until[tid]

    for tid in list(_target_ledger):
        planet = gs.planet_by_id.get(tid)
        if planet is None or planet.owner == gs.player:
            del _target_ledger[tid]
            _target_ledger_grace_until.pop(tid, None)
            continue
        if inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id,
                                  gs.orbiting_planet_ids, gs.angular_velocity) == 0:
            if gs.turn <= _target_ledger_grace_until.get(tid, -1):
                continue
            del _target_ledger[tid]
            _target_ledger_grace_until.pop(tid, None)


def _target_security(target, gs):
    """Fraction of nearby planet influence that is allied: 1 = all allies, 0 = all enemies."""
    ally_w = sum(
        math.exp(-distance(p.x, p.y, target.x, target.y) / SECURITY_HALFLIFE)
        for p in gs.my_planets
    )
    enemy_w = sum(
        math.exp(-distance(p.x, p.y, target.x, target.y) / SECURITY_HALFLIFE)
        for p in gs.enemy_planets if p.id != target.id
    )
    total = ally_w + enemy_w
    return ally_w / total if total > 0 else 0.5


