from dataclasses import dataclass

from .analysis import inbound_friendly_ships, threat_info
from .constants import *
from .sources import source_reserve


@dataclass
class Posture:
    mode: str
    retention_mult: float
    enemy_only: bool
    prod_share: float
    ship_share: float
    available_ratio: float
    advantage: float


def _my_prod_ratio(gs):
    total_prod = sum(p.production for p in gs.planets if p.id not in gs.comet_planet_ids)
    return sum(p.production for p in gs.my_planets) / max(1, total_prod)


def _prod_share_vs_enemy(gs):
    my_prod = sum(p.production for p in gs.my_planets)
    enemy_prod = sum(p.production for p in gs.enemy_planets)
    return my_prod / max(1, my_prod + enemy_prod)


def _ship_total(planets, fleets):
    return sum(p.ships for p in planets) + sum(f.ships for f in fleets)


def _available_attack_ships(gs, retention_floor=RETENTION_LATE, retention_mult=1.0):
    total = 0.0
    for planet in gs.my_planets:
        reserve = source_reserve(planet, retention_floor, retention_mult, gs)
        total += max(0.0, planet.ships - reserve)
    return total


def advantage_metrics(gs):
    my_total = _ship_total(gs.my_planets, gs.my_fleets)
    enemy_total = _ship_total(gs.enemy_planets, gs.enemy_fleets)
    prod_share = _prod_share_vs_enemy(gs)
    ship_share = my_total / max(1, my_total + enemy_total)
    total_planets = len(gs.my_planets) + len(gs.enemy_planets)
    planet_share = len(gs.my_planets) / max(1, total_planets)
    available_ratio = _available_attack_ships(gs) / max(1, enemy_total)
    available_score = min(1.0, available_ratio / 1.5)
    advantage = (
        0.40 * prod_share
        + 0.25 * ship_share
        + 0.20 * available_score
        + 0.15 * planet_share
    )
    return prod_share, ship_share, available_ratio, advantage


def game_stage(gs):
    total_planets = [p for p in gs.planets if p.id not in gs.comet_planet_ids]
    owned_ratio   = len(gs.my_planets) / max(1, len(total_planets))
    prod_share    = _prod_share_vs_enemy(gs)
    if gs.turn >= MID_END or owned_ratio >= 0.60 or prod_share >= 0.60:
        return "late"
    if gs.turn < EARLY_END and owned_ratio < 0.35:
        return "early"
    return "mid"


def combat_posture(gs):
    prod_share, ship_share, available_ratio, advantage = advantage_metrics(gs)
    winning = prod_share >= FINISH_PROD_SHARE and (
        ship_share >= FINISH_SHIP_SHARE or available_ratio >= FINISH_AVAILABLE_RATIO
    )
    if winning or advantage >= FINISH_ADVANTAGE_SCORE:
        return Posture("finish", 0.45, True,  prod_share, ship_share, available_ratio, advantage)
    if advantage >= PRESS_ADVANTAGE_SCORE:
        return Posture("press",  0.7,  False, prod_share, ship_share, available_ratio, advantage)
    if advantage <= DEFEND_ADVANTAGE_SCORE:
        return Posture("defend", 1.5,  True,  prod_share, ship_share, available_ratio, advantage)
    return Posture("balanced",   1.0,  False, prod_share, ship_share, available_ratio, advantage)


def defensive_pressure(gs):
    threatened = 0
    for planet in gs.my_planets:
        tl, _ = threat_info(planet, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        if tl - already > 0:
            threatened += 1

    enemy_fleet_ships = sum(f.ships for f in gs.enemy_fleets)
    my_fleet_ships = sum(f.ships for f in gs.my_fleets)
    return threatened >= DEFENSIVE_HARD_THREAT_COUNT or (
        threatened >= DEFENSIVE_THREAT_COUNT
        and enemy_fleet_ships > my_fleet_ships * DEFENSIVE_ENEMY_FLEET_RATIO
    )
