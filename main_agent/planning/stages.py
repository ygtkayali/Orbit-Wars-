import math

from ..constants import (
    FUNNEL_MAX_ETA, FUNNEL_MIN_SEND, FUNNEL_SEND_FRAC,
    OFFENSIVE_FUNNEL_SEND_FRAC,
    FUTURE_THREAT_HORIZON,
    MIN_SHIPS_REINFORCE,
    RECENT_FOOTHOLD_WINDOW,
    FOOTHOLD_MIN_SEND,
)
from ..geometry import aim_angle, distance, intercept_travel_turns, travel_time
from ..posture import combat_posture, game_stage
from ..scoring import prospective_retention_need
from ..sources import build_source_contexts, source_reserve
from ..trace import _trace_sources, _trace_threats
from .assignments import source_first_assignments
from .types import Intent

DOOMED_THREAT_WINDOW = 2


def _reinforcement_send(src, target, needed, available, deadline, gs):
    """Smallest executable reinforcement that reaches target by deadline."""
    max_send = int(available)
    base_send = min(max_send, math.ceil(needed))
    if base_send <= 0 or (base_send < MIN_SHIPS_REINFORCE and base_send < needed):
        return None

    for send in range(base_send, max_send + 1):
        eta = intercept_travel_turns(
            send, src.x, src.y, target.id,
            gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
        )
        if eta > deadline:
            continue
        if aim_angle(src.x, src.y, src.radius, target.id,
                     gs.planet_by_id, gs.orbiting_planet_ids,
                     gs.angular_velocity, send,
                     gs.comet_groups, gs.comet_planet_ids, gs.turn) is None:
            continue
        return send
    return None


def _defense_priority(planet, view):
    threat, threat_eta = view.threat[planet.id]
    net_threat = threat - view.inbound_friendly[planet.id]
    if net_threat > 0:
        return (0, threat_eta, -planet.production, net_threat, planet.id)

    gap, gap_eta = view.future_gap[planet.id]
    if gap > 0:
        return (1, gap_eta, -planet.production, gap, planet.id)

    return (2, float("inf"), -planet.production, 0, planet.id)


def plan_assignments(gs, view, pending, trace=None):
    posture = combat_posture(gs, view)
    stage   = game_stage(gs)
    source_contexts = build_source_contexts(gs, view, stage, posture)
    if trace is not None:
        trace.append(
            f"[plan] turn={gs.turn} stage={stage} posture={posture.mode}"
            f" enemy_only={posture.enemy_only}"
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
    intents, _ = _defense_pass(gs, view, committed, trace, source_contexts)
    targets = gs.neutral_planets + gs.enemy_planets
    intents.extend(source_first_assignments(gs, view, targets, "expand", 1.0,
                                            pending, committed, trace=trace, source_contexts=source_contexts))
    return intents


def _defense_pass(gs, view, committed, trace=None, source_contexts=None):
    intents = []
    doomed = set()
    abandoned = set()
    planets = sorted(gs.my_planets, key=lambda p: _defense_priority(p, view))
    if trace is not None:
        active = [
            f"#{planet.id}:{'immediate' if priority[0] == 0 else 'future'}"
            f"(eta={priority[1]},need={priority[3]:.0f},prod={planet.production})"
            for planet in planets
            if (priority := _defense_priority(planet, view))[0] < 2
        ]
        if active:
            trace.append(f"[defense order] {', '.join(active)}")
    for planet in planets:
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
                reserve = source_reserve(src, gs, view, src_ctx)
                available = src.ships - committed[src.id] - reserve
                send = _reinforcement_send(src, planet, needed, available, enemy_eta, gs)
                if send is None: continue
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

        gap, gap_eta = view.future_gap[planet.id]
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
            reserve = source_reserve(src, gs, view, src_ctx)
            available = src.ships - committed[src.id] - reserve
            send = _reinforcement_send(src, planet, needed, available, gap_eta, gs)
            if send is None: continue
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
    return intents, doomed


def _push_support_surplus(gs, view, committed, source_contexts,
                          src_eligible, send_frac, pick_receiver,
                          travel_eta, label, trace=None):
    """Shared skeleton for SUPPORT-surplus routing passes.

    Iterate eligible sources, size a fractional surplus send, pick a receiver,
    gate on travel eta + aim feasibility, and push. Callers supply the source
    eligibility test, send fraction, receiver-selection strategy, travel-time
    function, and trace label.
    """
    intents = []
    for src in gs.my_planets:
        src_ctx = source_contexts.get(src.id)
        if not src_eligible(src, src_ctx):
            continue
        reserve = source_reserve(src, gs, view, src_ctx)
        surplus = src.ships - committed.get(src.id, 0) - reserve
        send = int(surplus * send_frac)
        if send < FUNNEL_MIN_SEND:
            continue

        receiver = pick_receiver(src, send)
        if receiver is None:
            continue
        if travel_eta(src, receiver, send) > FUNNEL_MAX_ETA:
            continue
        if aim_angle(src.x, src.y, src.radius, receiver.id,
                     gs.planet_by_id, gs.orbiting_planet_ids,
                     gs.angular_velocity, send,
                     gs.comet_groups, gs.comet_planet_ids, gs.turn) is None:
            if trace is not None:
                trace.append(
                    f"  [{label} #{src.id}->{receiver.id}]: SKIP aim_angle failed"
                    f" (send={send})"
                )
            continue

        intents.append(Intent(src.id, receiver.id, send, "reinforce"))
        committed[src.id] = committed.get(src.id, 0) + send
        if trace is not None:
            trace.append(
                f"  [{label} #{src.id}->{receiver.id}]: PUSH {send}"
                f" (surplus={surplus:.0f})"
            )
    return intents


def _funnel_pass(gs, view, committed, source_contexts, posture, doomed=None, trace=None):
    """Proactive support pass: backline SUPPORT planets push surplus ships
    toward frontline FRONT_DEFENDER / LOCAL_DEFENDER planets."""
    from ..sources import SourceRole
    doomed = doomed or set()

    receivers = []
    for planet in gs.my_planets:
        ctx = source_contexts.get(planet.id)
        if (
            ctx is None
            or ctx.role not in (SourceRole.FRONT_DEFENDER, SourceRole.LOCAL_DEFENDER)
            or ctx.is_critical
        ):
            continue
        if planet.id in doomed:
            if trace is not None:
                trace.append(f"  [funnel receiver #{planet.id}]: SKIP doomed")
            continue
        receivers.append(planet)
    if not receivers:
        return []

    def pick_receiver(src, send):
        return min(receivers, key=lambda p: distance(src.x, src.y, p.x, p.y))

    return _push_support_surplus(
        gs, view, committed, source_contexts,
        src_eligible=lambda src, ctx: ctx is not None and ctx.role == SourceRole.SUPPORT,
        send_frac=FUNNEL_SEND_FRAC,
        pick_receiver=pick_receiver,
        travel_eta=lambda src, recv, send: travel_time(
            send, distance(src.x, src.y, recv.x, recv.y)),
        label="funnel",
        trace=trace,
    )

    return intents


def _recent_foothold_pass(gs, view, pending, committed, source_contexts,
                          stage, existing_intents, doomed=None, trace=None):
    """Use spare SUPPORT ships to fill retention shortfalls on recent captures."""
    from ..sources import SourceRole
    intents = []
    doomed = doomed or set()
    recent = pending.recent_footholds(gs, RECENT_FOOTHOLD_WINDOW)

    receivers = []
    for planet in gs.my_planets:
        if planet.id not in recent or planet.id in doomed:
            continue
        retain = prospective_retention_need(planet, gs, view, stage)
        inbound = view.inbound_friendly[planet.id] + sum(
            intent.num_ships for intent in existing_intents
            if intent.target_planet_id == planet.id and intent.priority == "reinforce"
        )
        shortfall = max(0, retain - planet.ships - inbound)
        if shortfall > 0:
            receivers.append((planet, recent[planet.id], retain, shortfall, inbound))

    receivers.sort(key=lambda item: (-item[3], item[1], -item[0].production))
    for target, captured_turn, retain, shortfall, inbound in receivers:
        sent_so_far = 0
        for src in sorted(gs.my_planets,
                          key=lambda p: distance(p.x, p.y, target.x, target.y)):
            src_ctx = source_contexts.get(src.id)
            if src.id == target.id or src_ctx is None or src_ctx.role != SourceRole.SUPPORT:
                continue
            reserve = source_reserve(src, gs, view, src_ctx)
            available = int(src.ships - committed.get(src.id, 0) - reserve)
            if available <= 0:
                continue
            eta = intercept_travel_turns(
                min(available, shortfall), src.x, src.y, target.id,
                gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
            )
            if eta > FUNNEL_MAX_ETA:
                continue
            # Credit production the planet accrues before this fleet lands, so we
            # only top up the residual need rather than the eta=0 upper bound.
            need = max(0, retain - target.ships - inbound
                       - int(target.production * eta) - sent_so_far)
            if need <= 0:
                break
            send = min(available, need)
            if send < FOOTHOLD_MIN_SEND:
                continue
            if aim_angle(src.x, src.y, src.radius, target.id,
                         gs.planet_by_id, gs.orbiting_planet_ids,
                         gs.angular_velocity, send,
                         gs.comet_groups, gs.comet_planet_ids, gs.turn) is None:
                if trace is not None:
                    trace.append(
                        f"  [foothold #{src.id}->{target.id}]: SKIP aim_angle failed"
                        f" (send={send})"
                    )
                continue
            intents.append(Intent(src.id, target.id, send, "reinforce"))
            committed[src.id] = committed.get(src.id, 0) + send
            sent_so_far += send
            if trace is not None:
                trace.append(
                    f"  [foothold #{src.id}->{target.id}]: PUSH {send}"
                    f" (age={gs.turn - captured_turn}, retain={retain},"
                    f" need={need}, eta={eta})"
                )
    return intents


def _offensive_funnel_pass(gs, view, committed, source_contexts, posture, doomed=None, trace=None):
    """Press-only staging pass: safe backline planets feed forward attackers."""
    from ..sources import SourceRole
    intents = []
    doomed = doomed or set()
    if posture.mode != "press" or not gs.enemy_planets:
        return intents

    receivers = [
        p for p in gs.my_planets
        if source_contexts.get(p.id) is not None
        and source_contexts[p.id].role == SourceRole.FRONT_ATTACKER
        and not source_contexts[p.id].is_critical
        and p.id not in doomed
    ]
    if not receivers:
        return intents

    def _enemy_dist(planet):
        return min(
            distance(planet.x, planet.y, enemy.x, enemy.y)
            for enemy in gs.enemy_planets
        )

    def pick_receiver(src, send):
        src_enemy_dist = _enemy_dist(src)
        forward_receivers = [
            receiver for receiver in receivers
            if _enemy_dist(receiver) < src_enemy_dist
        ]
        if not forward_receivers:
            return None
        return min(forward_receivers, key=_enemy_dist)

    return _push_support_surplus(
        gs, view, committed, source_contexts,
        src_eligible=lambda src, ctx: not (
            ctx is None or ctx.is_orbiting or ctx.is_threatened or ctx.is_critical),
        send_frac=OFFENSIVE_FUNNEL_SEND_FRAC,
        pick_receiver=pick_receiver,
        travel_eta=lambda src, recv, send: intercept_travel_turns(
            send, src.x, src.y, recv.id,
            gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity),
        label="offensive funnel",
        trace=trace,
    )


def _assignments_mid(gs, view, pending, posture, trace=None, source_contexts=None):
    enemy_only = posture.enemy_only
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents, doomed = _defense_pass(gs, view, committed, trace, source_contexts)
    if posture.mode != "defend":
        intents.extend(_recent_foothold_pass(
            gs, view, pending, committed, source_contexts, "mid", intents, doomed, trace
        ))
        intents.extend(_funnel_pass(gs, view, committed, source_contexts, posture, doomed, trace))
    intents.extend(_offensive_funnel_pass(gs, view, committed, source_contexts, posture, doomed, trace))

    targets = gs.enemy_planets if enemy_only else gs.enemy_planets + gs.neutral_planets
    intents.extend(source_first_assignments(gs, view, targets, "attack", 1.0,
                                            pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts))
    return intents


def _assignments_late(gs, view, pending, posture, trace=None, source_contexts=None):
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents, doomed = _defense_pass(gs, view, committed, trace, source_contexts)
    if posture.mode != "defend":
        intents.extend(_recent_foothold_pass(
            gs, view, pending, committed, source_contexts, "late", intents, doomed, trace
        ))
        intents.extend(_funnel_pass(gs, view, committed, source_contexts, posture, doomed, trace))
    intents.extend(_offensive_funnel_pass(gs, view, committed, source_contexts, posture, doomed, trace))

    intents.extend(source_first_assignments(gs, view, gs.enemy_planets, "attack", 1.0,
                                            pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts))
    return intents
