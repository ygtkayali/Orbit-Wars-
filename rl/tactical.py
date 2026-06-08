"""Single sensed-state snapshot computed once per turn.

Replaces the pattern where `inbound_friendly_ships`, `inbound_enemy_ships`,
`threat_info`, `_required_garrison`, and `_security_at` were called repeatedly
from many sites with the same arguments. Built once in `agent.py`; all
planner/scoring callsites read from this object instead of re-invoking
the analysis layer.
"""
from dataclasses import dataclass

from .analysis import (
    _gather_threat_waves,
    _inbound_fleet_waves,
    anticipated_threat_gap_from_waves,
    combat_readiness_target,
    compute_danger_zone_strength,
    compute_exposure_pressure,
    inbound_owner_waves,
    required_garrison_from_waves,
    threat_info_from_waves,
)
from .constants import (BR_ENEMY_BATTLE_MAX_ETA, BR_ENEMY_BATTLE_WEAK_SHIPS, DANGER_ZONE_RADIUS,
                        EXPOSURE_HORIZON, FUTURE_THREAT_HORIZON, READINESS_ETA, READINESS_FRACTION)
from .geometry import distance
from .sources import _security_at


@dataclass(frozen=True)
class EnemyBattleOpportunity:
    target_id: int
    battle_eta: int
    attacker_owner: int
    defender_owner: int
    projected_owner: int
    projected_ships: int


@dataclass
class TacticalView:
    inbound_friendly:        dict   # planet_id -> ships count
    inbound_enemy:           dict   # planet_id -> ships count
    inbound_enemy_pressure:  dict   # planet_id -> ETA-weighted enemy threat (ships/eta sum)
    threat:            dict   # planet_id -> (level, eta), my_planets only
    required_garrison: dict   # planet_id -> float, my_planets only
    future_gap:               dict   # planet_id -> (gap, eta), my_planets only — friendly-aware horizon projection
    future_required_garrison: dict   # planet_id -> float, my_planets only — friendly-aware parallel to required_garrison
    exposure:                 dict   # planet_id -> float, my_planets only — proximity threat from closing enemies
    security:                 dict   # planet_id -> ally share in [0,1], my_planets only
    target_security:   dict   # planet_id -> ally share in [0,1], ALL planets
    enemy_battles:     dict   # planet_id -> EnemyBattleOpportunity
    exposure_danger_zone: dict   # planet_id -> float, my_planets only — enemy ship strength within DANGER_ZONE_RADIUS
    in_my_danger_zone: dict   # enemy planet_id -> bool — enemy planet sitting within DANGER_ZONE_RADIUS of any of my planets
    combat_readiness: dict   # planet_id -> float, my_planets only — ships to keep stationed vs reachable enemy strike

    @classmethod
    def from_gamestate(cls, gs):
        pids = [p.id for p in gs.planets]
        pbi, opi, av = gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity

        # Each wave list is a pure function of (planet, fleet group) within the
        # turn, but the inbound_* / threat / required / future_gap features used
        # to re-gather them several times per planet. Gather once, derive all.
        iw_my = {pid: _inbound_fleet_waves(pid, gs.my_fleets, pbi, opi, av) for pid in pids}
        iw_en = {pid: _inbound_fleet_waves(pid, gs.enemy_fleets, pbi, opi, av) for pid in pids}
        tw_en = {p.id: _gather_threat_waves(p, gs.enemy_fleets, pbi, opi, av)
                 for p in gs.my_planets}

        inbound_friendly = {pid: sum(s for _, _, s in iw_my[pid]) for pid in pids}
        inbound_enemy = {pid: sum(s for _, _, s in iw_en[pid]) for pid in pids}
        inbound_enemy_pressure_map = {
            pid: sum(s / e for _, e, s in iw_en[pid] if e > 0) for pid in pids
        }
        threat = {p.id: threat_info_from_waves(p, tw_en[p.id]) for p in gs.my_planets}
        required_garrison = {
            p.id: required_garrison_from_waves(p, tw_en[p.id]) for p in gs.my_planets
        }
        future_gap = {
            p.id: anticipated_threat_gap_from_waves(
                p, tw_en[p.id],
                sorted((e, s) for _, e, s in iw_my[p.id]),
                FUTURE_THREAT_HORIZON,
            )
            for p in gs.my_planets
        }
        future_required_garrison = {
            p.id: (p.ships + future_gap[p.id][0] if future_gap[p.id][0] > 0 else 0.0)
            for p in gs.my_planets
        }
        exposure = {
            p.id: compute_exposure_pressure(
                p, gs.enemy_planets, gs.planet_by_id,
                gs.orbiting_planet_ids, gs.angular_velocity, EXPOSURE_HORIZON,
            )
            for p in gs.my_planets
        }
        security = {p.id: _security_at(p.x, p.y, gs) for p in gs.my_planets}
        target_security = {p.id: _security_at(p.x, p.y, gs) for p in gs.planets}
        enemy_battles = _enemy_battle_opportunities(gs)
        exposure_danger_zone = {
            p.id: compute_danger_zone_strength(
                p, gs.enemy_planets, gs.planet_by_id,
                gs.orbiting_planet_ids, gs.angular_velocity,
            )
            for p in gs.my_planets
        }
        in_my_danger_zone = {
            ep.id: any(
                distance(ep.x, ep.y, m.x, m.y) <= DANGER_ZONE_RADIUS
                for m in gs.my_planets
            )
            for ep in gs.enemy_planets
        }
        combat_readiness = {
            p.id: combat_readiness_target(
                p, gs.enemy_planets, READINESS_ETA, READINESS_FRACTION)
            for p in gs.my_planets
        }
        return cls(inbound_friendly, inbound_enemy, inbound_enemy_pressure_map, threat, required_garrison,
                   future_gap, future_required_garrison, exposure, security, target_security, enemy_battles,
                   exposure_danger_zone, in_my_danger_zone, combat_readiness)


def _enemy_battle_opportunities(gs):
    if not getattr(gs, "is_four_player", False):
        return {}

    opportunities = {}
    for target in gs.enemy_planets:
        waves = inbound_owner_waves(
            target.id, gs.enemy_fleets, gs.planet_by_id,
            gs.orbiting_planet_ids, gs.angular_velocity
        )
        candidates = []
        for eta, owner, ships in waves:
            if eta > BR_ENEMY_BATTLE_MAX_ETA:
                continue
            if owner == gs.player or owner == target.owner:
                continue

            garrison = int(target.ships + target.production * eta)
            if ships > garrison:
                projected_owner = owner
                projected_ships = int(ships - garrison)
            else:
                projected_owner = target.owner
                projected_ships = int(garrison - ships)
            if projected_ships > BR_ENEMY_BATTLE_WEAK_SHIPS:
                continue

            candidates.append(EnemyBattleOpportunity(
                target_id=target.id,
                battle_eta=int(eta),
                attacker_owner=int(owner),
                defender_owner=int(target.owner),
                projected_owner=int(projected_owner),
                projected_ships=projected_ships,
            ))

        if candidates:
            opportunities[target.id] = min(
                candidates,
                key=lambda opp: (opp.projected_ships, opp.battle_eta),
            )

    return opportunities
