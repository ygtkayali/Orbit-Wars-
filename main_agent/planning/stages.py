from ..analysis import _gather_threat_waves, _inbound_waves
from ..constants import (
    FUTURE_THREAT_HORIZON,
    RETENTION_EARLY, RETENTION_LATE, RETENTION_MID,
)
from ..geometry import distance, travel_time
from ..posture import combat_posture, game_stage
from ..sources import build_source_contexts, source_reserve
from ..trace import _trace_sources, _trace_threats
from .assignments import source_first_assignments
from .types import Intent

DOOMED_THREAT_WINDOW = 2


def plan_assignments(gs, view, pending, trace=None):
    posture = combat_posture(gs, view)
    stage   = game_stage(gs)
    source_contexts = build_source_contexts(gs, view, stage, posture)
    if trace is not None:
        trace.append(
            f"[plan] turn={gs.turn} stage={stage} posture={posture.mode}"
            f" retention_mult={posture.retention_mult:.2f} enemy_only={posture.enemy_only}"
            f" advantage={posture.advantage:.2f} prod_share={posture.prod_share:.2f}"
            f" ship_share={posture.ship_share:.2f} available_ratio={posture.available_ratio:.2f}"
            f" my={len(gs.my_planets)}p enemy={len(gs.enemy_planets)}p"
            f" neutral={len(gs.neutral_planets)}p"
        )
        _trace_threats(gs, view, trace)
        _trace_sources(source_contexts, trace)
    if stage == "early": return _assignments_early(gs, view, pending, trace, source_contexts)
    if stage == "mid":   return _assignments_mid(gs, view, pending, posture, trace, source_contexts)
    return _assignments_late(gs, view, pending, posture, trace, source_contexts)


def _assignments_early(gs, view, pending, trace=None, source_contexts=None):
    committed = {p.id: 0 for p in gs.my_planets}
    targets = gs.neutral_planets + gs.enemy_planets
    return source_first_assignments(gs, view, targets, RETENTION_EARLY, 1.0, "expand", 0.25,
                                    pending, committed, trace=trace, source_contexts=source_contexts)


def _future_threat_gap(planet, gs, view, horizon):
    """Return the largest projected garrison deficit within the horizon."""
    enemy_waves = _gather_threat_waves(
        planet, gs.enemy_fleets, gs.planet_by_id,
        gs.orbiting_planet_ids, gs.angular_velocity,
    )
    if not enemy_waves:
        return 0, None
    friendly_waves = sorted(_inbound_waves(
        planet.id, gs.my_fleets, gs.planet_by_id,
        gs.orbiting_planet_ids, gs.angular_velocity,
    ))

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


def _defense_pass(gs, view, retention_floor, retention_mult, committed, trace=None,
                  source_contexts=None):
    intents = []
    doomed = set()
    abandoned = set()
    for planet in gs.my_planets:
        tl, enemy_eta = view.threat[planet.id]
        already = view.inbound_friendly[planet.id]
        net = tl - already
        if net > 0:
            needed = int(net) + 1
            if planet.production == 0 or needed > planet.production * gs.turns_remaining:
                if enemy_eta <= FUTURE_THREAT_HORIZON:
                    abandoned.add(planet.id)
                if planet.id in abandoned and enemy_eta <= DOOMED_THREAT_WINDOW:
                    doomed.add(planet.id)
                if trace is not None:
                    if planet.id in doomed:
                        trace.append(
                            f"[doomed] #{planet.id}: threat_eta={enemy_eta}"
                            f" short_window={DOOMED_THREAT_WINDOW} not worth defending"
                        )
                    elif planet.id in abandoned:
                        trace.append(
                            f"[abandon] #{planet.id}: threat_eta={enemy_eta}"
                            f" horizon={FUTURE_THREAT_HORIZON} not worth defending; hold"
                        )
                    else:
                        trace.append(
                            f"[defense] #{planet.id}: not worth defending"
                            f" (prod={planet.production}, needed={needed})"
                        )
                continue
            sent_total = 0
            trial_intents = []
            trial_commits = []
            for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                              key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
                if needed <= 0: break
                src_ctx = source_contexts.get(src.id) if source_contexts else None
                reserve = source_reserve(src, retention_floor, retention_mult, gs, view, src_ctx)
                available = src.ships - committed[src.id] - reserve
                send = min(available, needed)
                if send <= 0: continue
                dist = distance(src.x, src.y, planet.x, planet.y)
                if travel_time(send, dist) > enemy_eta:
                    break
                trial_intents.append(Intent(src.id, planet.id, send, "reinforce"))
                trial_commits.append((src.id, send))
                needed -= send
                sent_total += send
            if needed <= 0:
                intents.extend(trial_intents)
                for src_id, send in trial_commits:
                    committed[src_id] += send
            elif enemy_eta <= DOOMED_THREAT_WINDOW:
                abandoned.add(planet.id)
                doomed.add(planet.id)
                sent_total = 0
            elif enemy_eta <= FUTURE_THREAT_HORIZON:
                abandoned.add(planet.id)
                sent_total = 0
            else:
                intents.extend(trial_intents)
                for src_id, send in trial_commits:
                    committed[src_id] += send
            if trace is not None:
                if planet.id in doomed:
                    trace.append(
                        f"[doomed] #{planet.id}: threat_eta={enemy_eta}"
                        f" short_window={DOOMED_THREAT_WINDOW} no full save"
                    )
                elif planet.id in abandoned:
                    trace.append(
                        f"[abandon] #{planet.id}: threat_eta={enemy_eta}"
                        f" horizon={FUTURE_THREAT_HORIZON} no full save; hold"
                    )
                elif sent_total > 0:
                    trace.append(
                        f"[defense] #{planet.id}: sent {sent_total}"
                        f" (net_threat={net:.0f}, enemy_eta={enemy_eta})"
                    )
                else:
                    trace.append(
                        f"[defense] #{planet.id}: threatened (net={net:.0f})"
                        " but no source available in time"
                    )
            continue

        gap, gap_eta = _future_threat_gap(planet, gs, view, FUTURE_THREAT_HORIZON)
        if gap <= 0:
            continue
        needed = int(gap)
        if planet.production == 0 or needed > planet.production * gs.turns_remaining:
            if gap_eta <= FUTURE_THREAT_HORIZON:
                abandoned.add(planet.id)
            if planet.id in abandoned and gap_eta <= DOOMED_THREAT_WINDOW:
                doomed.add(planet.id)
            if trace is not None:
                if planet.id in doomed:
                    trace.append(
                        f"[doomed] #{planet.id}: future_gap={gap:.0f} eta={gap_eta}"
                        f" short_window={DOOMED_THREAT_WINDOW} not worth defending"
                    )
                elif planet.id in abandoned:
                    trace.append(
                        f"[abandon] #{planet.id}: future_gap={gap:.0f} eta={gap_eta}"
                        f" horizon={FUTURE_THREAT_HORIZON} not worth defending; hold"
                    )
                else:
                    trace.append(
                        f"[defense_future] #{planet.id}: not worth defending"
                        f" (prod={planet.production}, gap={needed}, eta={gap_eta})"
                    )
            continue
        sent_total = 0
        trial_intents = []
        trial_commits = []
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0: break
            src_ctx = source_contexts.get(src.id) if source_contexts else None
            reserve = source_reserve(src, retention_floor, retention_mult, gs, view, src_ctx)
            available = src.ships - committed[src.id] - reserve
            send = min(available, needed)
            if send <= 0: continue
            dist = distance(src.x, src.y, planet.x, planet.y)
            if travel_time(send, dist) > gap_eta:
                break
            trial_intents.append(Intent(src.id, planet.id, send, "reinforce"))
            trial_commits.append((src.id, send))
            needed -= send
            sent_total += send
        if needed <= 0:
            intents.extend(trial_intents)
            for src_id, send in trial_commits:
                committed[src_id] += send
        elif gap_eta <= DOOMED_THREAT_WINDOW:
            abandoned.add(planet.id)
            doomed.add(planet.id)
            sent_total = 0
        elif gap_eta <= FUTURE_THREAT_HORIZON:
            abandoned.add(planet.id)
            sent_total = 0
        else:
            intents.extend(trial_intents)
            for src_id, send in trial_commits:
                committed[src_id] += send
        if trace is not None:
            if planet.id in doomed:
                trace.append(
                    f"[doomed] #{planet.id}: future_gap={gap:.0f} eta={gap_eta}"
                    f" short_window={DOOMED_THREAT_WINDOW} no full save"
                )
            elif planet.id in abandoned:
                trace.append(
                    f"[abandon] #{planet.id}: future_gap={gap:.0f} eta={gap_eta}"
                    f" horizon={FUTURE_THREAT_HORIZON} no full save; hold"
                )
            elif sent_total > 0:
                trace.append(
                    f"[defense_future] #{planet.id}: sent {sent_total}"
                    f" (gap={gap:.0f}, eta={gap_eta})"
                )
            else:
                trace.append(
                    f"[defense_future] #{planet.id}: future_gap={gap:.0f} eta={gap_eta}"
                    " no source in time"
                )
    if abandoned:
        intents = [
            intent for intent in intents
            if intent.target_planet_id not in abandoned
            and intent.from_planet_id not in abandoned
        ]
        for src in gs.my_planets:
            if src.id in abandoned:
                committed[src.id] = max(committed.get(src.id, 0), src.ships)
    return intents


def _assignments_mid(gs, view, pending, posture, trace=None, source_contexts=None):
    retention_mult, enemy_only = posture.retention_mult, posture.enemy_only
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, view, RETENTION_MID, retention_mult,
                            committed, trace, source_contexts)

    targets = gs.enemy_planets if enemy_only else gs.enemy_planets + gs.neutral_planets
    intents.extend(source_first_assignments(gs, view, targets, RETENTION_MID, retention_mult,
                                            "attack", 0.5, pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts))
    return intents


def _assignments_late(gs, view, pending, posture, trace=None, source_contexts=None):
    retention_mult = posture.retention_mult
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, view, RETENTION_LATE, retention_mult,
                            committed, trace, source_contexts)

    retention_floor = RETENTION_MID if posture.mode == "finish" else RETENTION_LATE
    intents.extend(source_first_assignments(gs, view, gs.enemy_planets, retention_floor, retention_mult,
                                            "attack", 1.0, pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts))

    return intents
