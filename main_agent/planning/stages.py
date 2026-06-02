import math

from ..constants import (
    FUNNEL_MAX_ETA, FUNNEL_MIN_SEND, FUNNEL_SEND_FRAC,
    COOP_MAX_ETA,
    FUTURE_THREAT_HORIZON,
    MIN_SHIPS_REINFORCE,
)
from ..geometry import aim_angle, distance, intercept_travel_turns, travel_time
from ..posture import combat_posture, game_stage
from ..sources import build_source_contexts, source_reserve
from .capture import capture_need, race_adjusted_garrison
from ..trace import (
    _trace_sources,
    _trace_threats,
    trace_intent_context,
    trace_posture_transition,
)
from .assignments import source_first_assignments
from .objective import select_front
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
        trace_posture_transition(posture, trace)
        _trace_threats(gs, view, trace)
        _trace_sources(source_contexts, trace)
    # Front objective (relay-front plan). Phase 3: routes the press-gated attack relay
    # to a single anchor (see _offensive_funnel_pass).
    objective = select_front(gs, view, source_contexts, trace)
    if stage == "early":
        intents = _assignments_early(gs, view, pending, posture, trace, source_contexts)
    elif stage == "mid":
        intents = _assignments_mid(gs, view, pending, posture, trace, source_contexts, objective)
    else:
        intents = _assignments_late(gs, view, pending, posture, trace, source_contexts, objective)
    trace_intent_context(intents, gs, posture, trace)
    return intents


def _assignments_early(gs, view, pending, posture, trace=None, source_contexts=None):
    committed = {p.id: 0 for p in gs.my_planets}
    intents, _ = _defense_pass(
        gs, view, committed, posture, trace, source_contexts
    )
    targets = gs.neutral_planets + gs.enemy_planets
    intents.extend(source_first_assignments(gs, view, targets, "expand", 1.0,
                                            pending, committed, trace=trace, source_contexts=source_contexts))
    return intents


def _trace_consolidate_defense(posture, trace, planet, classification, funded, reason, eta):
    if posture.mode != "consolidate" or trace is None:
        return
    trace.append(
        f"[consolidate defense] #{planet.id}"
        f" class={classification} funded={funded}"
        f" prod={planet.production} eta={eta} reason={reason}"
    )


def _defense_pass(gs, view, committed, posture, trace=None, source_contexts=None):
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
                _trace_consolidate_defense(
                    posture, trace, planet, "doomed", False, "not-worth-saving", enemy_eta
                )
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
                _trace_consolidate_defense(
                    posture, trace, planet, "salvageable", True, "fully-funded", enemy_eta
                )
                intents.extend(trial_intents)
                for src_id, send in trial_commits:
                    committed[src_id] += send
            elif enemy_eta <= DOOMED_THREAT_WINDOW:
                _trace_consolidate_defense(
                    posture, trace, planet, "doomed", False, "no-full-save", enemy_eta
                )
                abandoned.add(planet.id)
                doomed.add(planet.id)
                sent_total = 0
            elif enemy_eta <= FUTURE_THREAT_HORIZON:
                _trace_consolidate_defense(
                    posture, trace, planet, "doomed", False, "no-full-save", enemy_eta
                )
                abandoned.add(planet.id)
                sent_total = 0
            else:
                _trace_consolidate_defense(
                    posture, trace, planet, "salvageable", False, "partially-funded", enemy_eta
                )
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


def _planned_inbound(intents, committed):
    """Ships already planned to arrive at each friendly planet this turn (e.g. the
    reinforcements _defense_pass just queued), keyed by target planet id."""
    planned = {}
    for intent in intents:
        if intent.target_planet_id in committed:
            planned[intent.target_planet_id] = (
                planned.get(intent.target_planet_id, 0) + intent.num_ships)
    return planned


def _relay_next_hop(src, dest, gs, doomed):
    """Closest friendly planet strictly closer to `dest` than `src` is (possibly
    `dest` itself) -- routes a relay one hop toward the demanding planet."""
    src_to_dest = distance(src.x, src.y, dest.x, dest.y)
    candidates = [
        p for p in gs.my_planets
        if p.id != src.id and p.id not in doomed
        and distance(p.x, p.y, dest.x, dest.y) < src_to_dest
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda p: distance(src.x, src.y, p.x, p.y))


def _offensive_funnel_pass(gs, view, committed, source_contexts, posture, doomed=None,
                           trace=None, planned_inbound=None, extra_postures=(), objective=None):
    """Demand-pull attack relay routed to ONE front anchor (Phase 3 of the relay-front
    plan). Runs in press, plus any postures in `extra_postures`.

    Previously this generated attack demand at *every* reachable enemy, which sprayed
    surplus across many staging planets and funded none to threshold. Now all attack
    demand is concentrated at the current front objective's anchor (`select_front`),
    sized to take the cheapest still-uncovered wedge target. Per-planet defensive
    headroom demand is unchanged. Demands are funded LARGEST-first so the decisive
    concentration fills before small top-ups, via the same next-hop relay routing.
    """
    intents = []
    doomed = doomed or set()
    planned_inbound = planned_inbound or {}
    if (posture.mode != "press" and posture.mode not in extra_postures) or not gs.enemy_planets:
        return intents

    def avail(planet):
        ctx = source_contexts.get(planet.id) if source_contexts else None
        return planet.ships - committed.get(planet.id, 0) - source_reserve(planet, gs, view, ctx)

    my_ids = {p.id for p in gs.my_planets}
    enemy_ids = {p.id for p in gs.enemy_planets}

    # Single-anchor ATTACK demand from the front objective: pile EXTERNAL ships at the
    # anchor until it can take the cheapest still-uncovered wedge enemy. One stream, not
    # one-per-enemy -- so surplus converges instead of scattering.
    attack_anchor = None
    attack_need = 0.0
    if (objective is not None and objective.get("anchor_id") in my_ids
            and objective["anchor_id"] not in doomed):
        anchor = gs.planet_by_id[objective["anchor_id"]]
        best = None  # (need, target_id)
        for eid in objective["wedge_ids"]:
            if eid not in enemy_ids:
                continue
            enemy = gs.planet_by_id[eid]
            eta = intercept_travel_turns(
                max(1, int(avail(anchor))), anchor.x, anchor.y, enemy.id,
                gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
            adj = race_adjusted_garrison(enemy, eta, gs.enemy_fleets, gs.planet_by_id,
                                         gs.orbiting_planet_ids, gs.angular_velocity)
            need = capture_need(enemy, eta, view.inbound_friendly, view.inbound_enemy,
                                {}, 1.0, adj_garrison=adj)
            if best is None or need < best[0]:
                best = (need, enemy.id)
        if best is not None:
            local = (avail(anchor) + view.inbound_friendly.get(anchor.id, 0)
                     + planned_inbound.get(anchor.id, 0))
            # Reachability gate: only raise demand if the WHOLE reachable force (anchor +
            # planets within COOP_MAX_ETA of it) could actually fund the strike. Otherwise
            # we'd dribble defensive surplus toward an anchor that never reaches threshold
            # ("demand left 109 forever") -- a drain with no payoff.
            reachable_surplus = sum(
                avail(p) for p in gs.my_planets
                if p.id == anchor.id or intercept_travel_turns(
                    max(1, int(avail(p))), p.x, p.y, anchor.id, gs.planet_by_id,
                    gs.orbiting_planet_ids, gs.angular_velocity) <= COOP_MAX_ETA)
            if best[0] <= reachable_surplus:
                attack_need = best[0] - local
                attack_anchor = anchor.id
            if trace is not None:
                gated = "" if attack_anchor is not None else " GATED(unfundable)"
                trace.append(
                    f"  [relay objective] anchor=#{anchor.id} target=#{best[1]}"
                    f" need={best[0]:.0f} local={local:.0f} reach={reachable_surplus:.0f}"
                    f" demand={max(0.0, attack_need):.0f}{gated}")

    # Per-planet defensive headroom (top up to required garrison) -- unchanged. The
    # anchor's demand is max(its defensive headroom, the single attack need).
    demand = {}
    for p in gs.my_planets:
        if p.id in doomed:
            continue
        a = avail(p)
        inbound = view.inbound_friendly.get(p.id, 0)
        defense_need = (view.required_garrison.get(p.id, 0.0) - a - inbound
                        - planned_inbound.get(p.id, 0))
        dem = max(defense_need, attack_need) if p.id == attack_anchor else defense_need
        if dem > 0:
            demand[p.id] = dem

    if not demand:
        return intents

    planet_by_id = {p.id: p for p in gs.my_planets}
    # Fund the LARGEST demand first: the decisive concentration before small top-ups.
    for did in sorted(demand, key=lambda pid: -demand[pid]):
        dest = planet_by_id[did]
        remaining = demand[did]
        suppliers = sorted(
            (s for s in gs.my_planets
             if s.id != did and s.id not in demand and s.id not in doomed
             and avail(s) > 0),
            key=lambda s: distance(s.x, s.y, dest.x, dest.y))
        for s in suppliers:
            if remaining <= 0:
                break
            send = int(min(avail(s), remaining))
            if send < MIN_SHIPS_REINFORCE:
                continue
            hop = _relay_next_hop(s, dest, gs, doomed)
            if hop is None:
                continue
            if intercept_travel_turns(send, s.x, s.y, hop.id, gs.planet_by_id,
                                      gs.orbiting_planet_ids, gs.angular_velocity) > FUNNEL_MAX_ETA:
                continue
            if aim_angle(s.x, s.y, s.radius, hop.id,
                         gs.planet_by_id, gs.orbiting_planet_ids,
                         gs.angular_velocity, send,
                         gs.comet_groups, gs.comet_planet_ids, gs.turn) is None:
                continue
            intents.append(Intent(s.id, hop.id, send, "reinforce"))
            committed[s.id] = committed.get(s.id, 0) + send
            remaining -= send
            if trace is not None:
                trace.append(
                    f"  [attack relay #{s.id}->{hop.id}]: {send}"
                    f" toward #{did} (demand left {max(0, int(remaining))})")
    return intents


def _assignments_mid(gs, view, pending, posture, trace=None, source_contexts=None,
                     objective=None):
    enemy_only = posture.enemy_only
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents, doomed = _defense_pass(
        gs, view, committed, posture, trace, source_contexts
    )
    if posture.mode not in ("consolidate", "press"):
        intents.extend(_funnel_pass(gs, view, committed, source_contexts, posture, doomed, trace))
    # Single front-anchor relay, press-only in mid. Tested with a reachability gate:
    # balanced enablement recovered 54%->62% (un-gated drain was ~8pp) but stayed below
    # the 78% press-only baseline (~16pp is the front concept itself), so mid stays
    # press-only. The gate is kept -- it only prevents unfundable forward drains.
    intents.extend(_offensive_funnel_pass(
        gs, view, committed, source_contexts, posture, doomed, trace,
        planned_inbound=_planned_inbound(intents, committed), objective=objective))

    targets = gs.enemy_planets if enemy_only else gs.enemy_planets + gs.neutral_planets
    intents.extend(source_first_assignments(gs, view, targets, "attack", 1.0,
                                            pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts,
                                            objective=objective))
    return intents


def _assignments_late(gs, view, pending, posture, trace=None, source_contexts=None,
                      objective=None):
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents, doomed = _defense_pass(
        gs, view, committed, posture, trace, source_contexts
    )
    if posture.mode not in ("consolidate", "press"):
        intents.extend(_funnel_pass(gs, view, committed, source_contexts, posture, doomed, trace))
    # Single front-anchor relay. Late keeps balanced (the 78% baseline); consolidate
    # stays off (the Phase 6 preview regressed it badly).
    intents.extend(_offensive_funnel_pass(
        gs, view, committed, source_contexts, posture, doomed, trace,
        planned_inbound=_planned_inbound(intents, committed), objective=objective,
        extra_postures=("balanced",)))

    intents.extend(source_first_assignments(gs, view, gs.enemy_planets, "attack", 1.0,
                                            pending, committed, targeted, posture,
                                            trace=trace, source_contexts=source_contexts,
                                            objective=objective))
    return intents
