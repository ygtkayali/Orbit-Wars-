import math
from dataclasses import dataclass

from .analysis import (
    _required_garrison,
    inbound_enemy_ships,
    inbound_friendly_ships,
    threat_info,
)
from .constants import *
from .geometry import distance, intercept_travel_turns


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


def source_reserve(src, retention_floor, retention_mult, gs, view, src_ctx=None):
    req = view.future_required_garrison[src.id]
    already = view.inbound_friendly[src.id]
    garrison_reserve = max(0.0, req - already)
    enemy_in = view.inbound_enemy[src.id]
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


def _classify_source(src, gs, view, stage, posture, any_exposed_orbiting):
    tl, _ = view.threat[src.id]
    already = view.inbound_friendly[src.id]
    net_threat = max(0.0, tl - already)
    is_orbiting = src.id in gs.orbiting_planet_ids
    security = view.security[src.id]
    is_exposed = is_orbiting and security < EXPOSED_SECURITY_THRESHOLD
    is_threatened = net_threat > 0

    is_critical = False
    if is_threatened:
        req = view.future_required_garrison[src.id]
        is_critical = req > (src.ships + already)

    if is_threatened:
        role = SourceRole.FRONT_DEFENDER if is_orbiting else SourceRole.LOCAL_DEFENDER
        if is_critical:
            _, gap_eta = view.future_gap[src.id]
            attack_out = False
            if gap_eta is not None:
                for ep in gs.enemy_planets:
                    tt = intercept_travel_turns(src.ships, src.x, src.y, ep.id,
                                                gs.planet_by_id, gs.orbiting_planet_ids,
                                                gs.angular_velocity)
                    garrison_cost = ep.ships + ep.production * tt + 1
                    if tt <= gap_eta and src.ships > garrison_cost and gap_eta - tt <= CRITICAL_FIRE_BUFFER and ep.production >= CRITICAL_ATTACK_MIN_PROD:
                        attack_out = True
                        break
            priorities = ("attack",) if attack_out else ()
            return SourceContext(src.id, role, priorities, 1.25,
                                 is_orbiting, True, is_exposed, True, security, net_threat,
                                 f"critical {'evac-attack' if attack_out else 'tank'} net_threat={net_threat:.0f}")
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
    # Early expansion: only when we're not on the back foot. In defend posture
    # even during early stage, fall through to the posture-aware default so we
    # don't lock outgoing into ("expand", "attack") while losing.
    if stage == "early" and posture.mode != "defend":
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


def build_source_contexts(gs, view, stage, posture):
    any_exposed_orbiting = any(
        (p.id in gs.orbiting_planet_ids)
        and view.security[p.id] < EXPOSED_SECURITY_THRESHOLD
        for p in gs.my_planets
    )
    return {
        p.id: _classify_source(p, gs, view, stage, posture, any_exposed_orbiting)
        for p in gs.my_planets
    }
