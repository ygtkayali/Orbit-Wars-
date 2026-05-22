from ..analysis import inbound_friendly_ships, threat_info
from ..constants import (
    RETENTION_EARLY, RETENTION_LATE, RETENTION_MID,
)
from ..geometry import distance, travel_time
from ..posture import combat_posture, game_stage
from ..sources import build_source_contexts, source_reserve
from ..trace import _trace_sources, _trace_threats
from .assignments import source_first_assignments
from .types import Intent


def plan_assignments(gs, pending, trace=None):
    posture = combat_posture(gs)
    stage   = game_stage(gs)
    source_contexts = build_source_contexts(gs, stage, posture)
    if trace is not None:
        trace.append(
            f"[plan] turn={gs.turn} stage={stage} posture={posture.mode}"
            f" retention_mult={posture.retention_mult:.2f} enemy_only={posture.enemy_only}"
            f" advantage={posture.advantage:.2f} prod_share={posture.prod_share:.2f}"
            f" ship_share={posture.ship_share:.2f} available_ratio={posture.available_ratio:.2f}"
            f" my={len(gs.my_planets)}p enemy={len(gs.enemy_planets)}p"
            f" neutral={len(gs.neutral_planets)}p"
        )
        _trace_threats(gs, trace)
        _trace_sources(source_contexts, trace)
    if stage == "early": return _assignments_early(gs, pending, trace, source_contexts)
    if stage == "mid":   return _assignments_mid(gs, pending, posture, trace, source_contexts)
    return _assignments_late(gs, pending, posture, trace, source_contexts)


def _assignments_early(gs, pending, trace=None, source_contexts=None):
    committed = {p.id: 0 for p in gs.my_planets}
    targets = gs.neutral_planets + gs.enemy_planets
    return source_first_assignments(gs, targets, RETENTION_EARLY, 1.0, "expand", 0.25,
                                    pending, committed, trace=trace, source_contexts=source_contexts)


def _defense_pass(gs, retention_floor, retention_mult, committed, trace=None,
                  source_contexts=None):
    intents = []
    for planet in gs.my_planets:
        tl, enemy_eta = threat_info(planet, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        net = tl - already
        if net <= 0: continue
        needed = int(net) + 1
        if planet.production == 0 or needed > planet.production * gs.turns_remaining:
            if trace is not None:
                trace.append(
                    f"[defense] #{planet.id}: not worth defending"
                    f" (prod={planet.production}, needed={needed})"
                )
            continue
        sent_total = 0
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0: break
            src_ctx = source_contexts.get(src.id) if source_contexts else None
            reserve = source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
            available = src.ships - committed[src.id] - reserve
            send = min(available, needed)
            if send <= 0: continue
            dist = distance(src.x, src.y, planet.x, planet.y)
            if travel_time(send, dist) > enemy_eta:
                break
            intents.append(Intent(src.id, planet.id, send, "reinforce"))
            committed[src.id] += send
            needed -= send
            sent_total += send
        if trace is not None:
            if sent_total > 0:
                trace.append(
                    f"[defense] #{planet.id}: sent {sent_total}"
                    f" (net_threat={net:.0f}, enemy_eta={enemy_eta})"
                )
            else:
                trace.append(
                    f"[defense] #{planet.id}: threatened (net={net:.0f})"
                    " but no source available in time"
                )
    return intents


def _assignments_mid(gs, pending, posture, trace=None, source_contexts=None):
    retention_mult, enemy_only = posture.retention_mult, posture.enemy_only
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, RETENTION_MID, retention_mult, committed, trace,
                            source_contexts)

    targets = gs.enemy_planets if enemy_only else gs.enemy_planets + gs.neutral_planets
    intents.extend(source_first_assignments(gs, targets, RETENTION_MID, retention_mult,
                                            "attack", 0.5, pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts))
    return intents


def _assignments_late(gs, pending, posture, trace=None, source_contexts=None):
    retention_mult = posture.retention_mult
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, RETENTION_LATE, retention_mult, committed, trace,
                            source_contexts)

    retention_floor = RETENTION_MID if posture.mode == "finish" else RETENTION_LATE
    intents.extend(source_first_assignments(gs, gs.enemy_planets, retention_floor, retention_mult,
                                            "attack", 1.0, pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts))

    return intents
