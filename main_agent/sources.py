import math
from dataclasses import dataclass

from .analysis import (
    _required_garrison,
    inbound_enemy_ships,
    inbound_friendly_ships,
    threat_info,
)
from .constants import *
from .geometry import distance


class SourceRole:
    LOCAL_DEFENDER = "local_defender"
    FRONT_DEFENDER = "front_defender"
    SUPPORT = "support"
    EXPANDER = "expander"
    FRONT_ATTACKER = "front_attacker"
    BALANCED = "balanced"


@dataclass
class SourceContext:
    planet_id: int
    role: str
    allowed_priorities: tuple
    reserve_mult: float
    is_orbiting: bool
    is_threatened: bool
    is_exposed: bool
    is_critical: bool
    security: float
    net_threat: float
    reason: str


def _security_at(x, y, gs):
    ally_w = sum(
        (p.production + 0.05 * p.ships) * math.exp(-distance(p.x, p.y, x, y) / SECURITY_HALFLIFE)
        for p in gs.my_planets
    )
    enemy_w = sum(
        (p.production + 0.05 * p.ships) * math.exp(-distance(p.x, p.y, x, y) / SECURITY_HALFLIFE)
        for p in gs.enemy_planets
    )
    enemy_w += sum(
        0.05 * f.ships * math.exp(-distance(f.x, f.y, x, y) / SECURITY_HALFLIFE)
        for f in gs.enemy_fleets
    )
    total = ally_w + enemy_w
    return ally_w / total if total > 1e-9 else 0.5


def source_reserve(src, retention_floor, retention_mult, gs, src_ctx=None):
    req = _required_garrison(src, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    already = inbound_friendly_ships(src.id, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    garrison_reserve = max(0.0, req - already)
    enemy_in = inbound_enemy_ships(src.id, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    garrison_reserve = max(garrison_reserve, max(0.0, enemy_in - already))
    if gs.turn < OPENING_SAFE_END:
        prod_factor = RETENTION_PROD_FACTOR_SAFE
    elif gs.turn < OPENING_END:
        prod_factor = RETENTION_PROD_FACTOR_OPENING
    else:
        prod_factor = RETENTION_PROD_FACTOR
    local_mult = src_ctx.reserve_mult if src_ctx is not None else 1.0
    base = max(
        retention_floor * min(retention_mult, 1.0) * local_mult,
        src.production * prod_factor * local_mult,
    )
    return max(base, garrison_reserve)


def _classify_source(src, gs, stage, posture, any_exposed_orbiting):
    tl, _ = threat_info(src, gs.enemy_fleets, gs.planet_by_id,
                        gs.orbiting_planet_ids, gs.angular_velocity)
    already = inbound_friendly_ships(src.id, gs.my_fleets, gs.planet_by_id,
                                     gs.orbiting_planet_ids, gs.angular_velocity)
    net_threat = max(0.0, tl - already)
    is_orbiting = src.id in gs.orbiting_planet_ids
    security = _security_at(src.x, src.y, gs)
    is_exposed = is_orbiting and security < EXPOSED_SECURITY_THRESHOLD
    is_threatened = net_threat > 0

    is_critical = False
    if is_threatened:
        req = _required_garrison(src, gs.enemy_fleets, gs.planet_by_id,
                                 gs.orbiting_planet_ids, gs.angular_velocity)
        is_critical = req > (src.ships + already)

    if is_threatened:
        role = SourceRole.FRONT_DEFENDER if is_orbiting else SourceRole.LOCAL_DEFENDER
        if is_critical:
            return SourceContext(src.id, role, (), 1.25,
                                 is_orbiting, True, is_exposed, True, security, net_threat,
                                 f"critical net_threat={net_threat:.0f} req>{src.ships}+{already}")
        return SourceContext(src.id, role, ("attack", "expand", "reinforce"), 1.10,
                             is_orbiting, True, is_exposed, False, security, net_threat,
                             f"threatened net={net_threat:.0f} survivable")
    if is_exposed:
        return SourceContext(src.id, SourceRole.FRONT_DEFENDER,
                             ("expand", "attack", "reinforce"), 1.15,
                             True, False, True, False, security, 0.0,
                             f"orbiting exposed security={security:.2f}")
    if (not is_orbiting) and any_exposed_orbiting and posture.mode not in ("finish", "press"):
        return SourceContext(src.id, SourceRole.SUPPORT,
                             ("reinforce", "expand", "attack"), 1.05,
                             False, False, False, False, security, 0.0,
                             "safe back source near exposed orbiting front")
    if stage == "early":
        return SourceContext(src.id, SourceRole.EXPANDER,
                             ("expand", "attack"), 1.0,
                             is_orbiting, False, False, False, security, 0.0,
                             "early expansion")
    if posture.mode in ("finish", "press"):
        role = SourceRole.FRONT_ATTACKER if is_orbiting else SourceRole.BALANCED
        return SourceContext(src.id, role, ("attack", "expand"), 1.0,
                             is_orbiting, False, False, False, security, 0.0,
                             f"posture={posture.mode}")
    return SourceContext(src.id, SourceRole.BALANCED,
                         ("attack", "expand", "reinforce"), 1.0,
                         is_orbiting, False, False, False, security, 0.0,
                         "default")


def build_source_contexts(gs, stage, posture):
    any_exposed_orbiting = any(
        (p.id in gs.orbiting_planet_ids)
        and _security_at(p.x, p.y, gs) < EXPOSED_SECURITY_THRESHOLD
        for p in gs.my_planets
    )
    return {
        p.id: _classify_source(p, gs, stage, posture, any_exposed_orbiting)
        for p in gs.my_planets
    }
