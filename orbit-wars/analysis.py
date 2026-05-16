import math

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet
from geometry import fleet_speed


def effective_garrison(planet: Planet, travel_turns: int) -> int:
    return planet.ships + planet.production * travel_turns


def threat_level(planet: Planet, enemy_fleets: list[Fleet], planet_by_id: dict) -> float:
    total_inbound = 0
    earliest_eta = float("inf")
    for fleet in enemy_fleets:
        dx = math.cos(fleet.angle)
        dy = math.sin(fleet.angle)
        to_tx = planet.x - fleet.x
        to_ty = planet.y - fleet.y
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < planet.radius:
            eta = math.ceil(math.hypot(to_tx, to_ty) / fleet_speed(fleet.ships))
            earliest_eta = min(earliest_eta, eta)
            total_inbound += fleet.ships
    if total_inbound == 0:
        return 0.0
    projected_garrison = planet.ships + planet.production * earliest_eta
    return total_inbound - projected_garrison


PROD_VALUE_EXP = 1.5


def planet_value(planet: Planet, turns_remaining: int) -> float:
    return planet.production ** PROD_VALUE_EXP * turns_remaining


def surplus_ships(planet: Planet, retention_floor: int) -> int:
    return max(0, planet.ships - retention_floor)


def _inbound_ships(planet_id: int, fleets: list[Fleet], planet_by_id: dict) -> int:
    target = planet_by_id.get(planet_id)
    if target is None:
        return 0
    total = 0
    for fleet in fleets:
        dx = math.cos(fleet.angle)
        dy = math.sin(fleet.angle)
        to_tx = target.x - fleet.x
        to_ty = target.y - fleet.y
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < target.radius:
            total += fleet.ships
    return total


def inbound_friendly_ships(planet_id: int, my_fleets: list[Fleet], planet_by_id: dict) -> int:
    return _inbound_ships(planet_id, my_fleets, planet_by_id)


def inbound_enemy_ships(planet_id: int, enemy_fleets: list[Fleet], planet_by_id: dict) -> int:
    return _inbound_ships(planet_id, enemy_fleets, planet_by_id)
