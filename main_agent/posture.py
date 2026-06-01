from dataclasses import dataclass

from .constants import *
from .sources import source_reserve

CONSOLIDATE_EXIT_ADVANTAGE = 0.48
CONSOLIDATE_EXIT_TURNS = 3

_consolidating = False
_consolidate_recovery_turns = 0


@dataclass
class Posture:
    mode: str
    enemy_only: bool
    prod_share: float
    ship_share: float
    available_ratio: float
    advantage: float


def reset_combat_posture_state():
    global _consolidating, _consolidate_recovery_turns
    _consolidating = False
    _consolidate_recovery_turns = 0


def _my_prod_ratio(gs):
    total_prod = sum(p.production for p in gs.planets if p.id not in gs.comet_planet_ids)
    return sum(p.production for p in gs.my_planets) / max(1, total_prod)


def _prod_share_vs_enemy(gs):
    my_prod = sum(p.production for p in gs.my_planets)
    enemy_prod = sum(p.production for p in gs.enemy_planets)
    return my_prod / max(1, my_prod + enemy_prod)


def _ship_total(planets, fleets):
    return sum(p.ships for p in planets) + sum(f.ships for f in fleets)


def _available_attack_ships(gs, view):
    total = 0.0
    for planet in gs.my_planets:
        reserve = source_reserve(planet, gs, view)
        total += max(0.0, planet.ships - reserve)
    return total


def advantage_metrics(gs, view):
    my_total = _ship_total(gs.my_planets, gs.my_fleets)
    enemy_total = _ship_total(gs.enemy_planets, gs.enemy_fleets)
    prod_share = _prod_share_vs_enemy(gs)
    ship_share = my_total / max(1, my_total + enemy_total)
    total_planets = len(gs.my_planets) + len(gs.enemy_planets)
    planet_share = len(gs.my_planets) / max(1, total_planets)
    available_ratio = _available_attack_ships(gs, view) / max(1, enemy_total)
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
    if gs.turn >= MID_END or (gs.turn >= EARLY_END and (owned_ratio >= 0.60 or prod_share >= 0.60)):
        return "late"
    if gs.turn < EARLY_END and owned_ratio < 0.35:
        return "early"
    return "mid"


def _battle_royale_posture(gs, view, prod_share, ship_share, available_ratio, advantage):
    if not getattr(gs, "is_four_player", False):
        return None
    if gs.turn < BR_POSTURE_MIN_TURN:
        return None
    weakest = getattr(gs, "weakest_enemy", None)
    weakest_strength = getattr(gs, "weakest_enemy_strength", 0)
    if weakest is None or weakest_strength <= 0:
        return None
    if defensive_pressure(gs, view):
        return None

    my_total = getattr(gs, "my_total", 0)
    if my_total >= weakest_strength * BR_FINISH_WEAKEST_RATIO:
        return Posture("finish", True,
                       prod_share, ship_share, available_ratio, advantage)

    weakest_prod = getattr(gs, "owner_production", {}).get(weakest, 0)
    my_prod = getattr(gs, "my_prod", 0)
    if (
        my_total >= weakest_strength * BR_PRESS_WEAKEST_RATIO
        and my_prod >= weakest_prod
    ):
        return Posture("press", False,
                       prod_share, ship_share, available_ratio, advantage)

    return None


def combat_posture(gs, view):
    global _consolidating, _consolidate_recovery_turns
    prod_share, ship_share, available_ratio, advantage = advantage_metrics(gs, view)
    battle_royale = _battle_royale_posture(
        gs, view, prod_share, ship_share, available_ratio, advantage
    )
    if battle_royale is not None:
        return battle_royale

    winning = prod_share >= FINISH_PROD_SHARE and (
        ship_share >= FINISH_SHIP_SHARE or available_ratio >= FINISH_AVAILABLE_RATIO
    )
    if winning or advantage >= FINISH_ADVANTAGE_SCORE:
        reset_combat_posture_state()
        return Posture("finish", True,  prod_share, ship_share, available_ratio, advantage)
    if advantage >= PRESS_ADVANTAGE_SCORE:
        reset_combat_posture_state()
        return Posture("press",  False, prod_share, ship_share, available_ratio, advantage)

    if _consolidating:
        if advantage >= CONSOLIDATE_EXIT_ADVANTAGE:
            _consolidate_recovery_turns += 1
        else:
            _consolidate_recovery_turns = 0
        if _consolidate_recovery_turns < CONSOLIDATE_EXIT_TURNS:
            return Posture("consolidate", False, prod_share, ship_share, available_ratio, advantage)
        reset_combat_posture_state()

    if game_stage(gs) == "early" and not defensive_pressure(gs, view):
        return Posture("balanced", False, prod_share, ship_share, available_ratio, advantage)
    if advantage <= DEFEND_ADVANTAGE_SCORE:
        _consolidating = True
        _consolidate_recovery_turns = 0
        return Posture("consolidate", False,  prod_share, ship_share, available_ratio, advantage)
    return Posture("balanced", False, prod_share, ship_share, available_ratio, advantage)


def defensive_pressure(gs, view):
    threatened = 0
    for planet in gs.my_planets:
        tl, _ = view.threat[planet.id]
        already = view.inbound_friendly[planet.id]
        if tl - already > 0:
            threatened += 1

    enemy_fleet_ships = sum(f.ships for f in gs.enemy_fleets)
    my_fleet_ships = sum(f.ships for f in gs.my_fleets)
    return threatened >= DEFENSIVE_HARD_THREAT_COUNT or (
        threatened >= DEFENSIVE_THREAT_COUNT
        and enemy_fleet_ships > my_fleet_ships * DEFENSIVE_ENEMY_FLEET_RATIO
    )
