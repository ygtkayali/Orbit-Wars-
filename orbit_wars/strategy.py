import math
from dataclasses import dataclass
from itertools import combinations

from .analysis import (
    _gather_threat_waves,
    _required_garrison,
    _target_ledger,
    _target_security,
    effective_garrison,
    inbound_enemy_ships,
    inbound_friendly_ships,
    threat_info,
)
from .assessment import (
    SituationReport,
    assess_situation,
)
from .constants import (
    COUNTER_ATTACK_FACTOR,
    COUNTER_ATTACK_RADIUS,
    EARLY_DEFENSE_NET_THRESHOLD,
    EARLY_PROD_VALUE_EXP,
    HOLD_HALFLIFE,
    HOLD_HALFLIFE_EARLY,
    HOLD_MARGIN,
    HOLD_MAX_WAIT,
    HOLD_MIN_PRODUCTION,
    LOCAL_STRIKE_CANDIDATES,
    LOCAL_STRIKE_GROUP_SIZE,
    OPENING_END,
    OPENING_SAFE_END,
    ORBITAL_BUFFER_AV_REF,
    ORBITAL_BUFFER_MULT_EARLY,
    ORBITAL_BUFFER_MULT_LATE,
    ORBITAL_BUFFER_MULT_MID,
    PROD_VALUE_EXP,
    RETENTION_EARLY,
    RETENTION_LATE,
    RETENTION_MID,
    RETENTION_PROD_FACTOR,
    RETENTION_PROD_FACTOR_OPENING,
    RETENTION_PROD_FACTOR_SAFE,
    SECURITY_EXPONENT,
    STATIC_BUFFER_MULT_EARLY,
    STATIC_BUFFER_PROD_THRESHOLD,
    TARGET_CHECK_LIMIT,
)
from .geometry import aim_angle, crosses_sun, distance, intercept_travel_turns, orbit_position, travel_time

# -- strategy -------------------------------------------------------------------

class ActionType:
    EXPAND_NEUTRAL = "expand_neutral"
    STRIKE_ENEMY = "strike_enemy"
    REINFORCE_ALLY = "reinforce_ally"
    SUPPORT_ALLY = "support_ally"
    INTERDICT_SOURCE = "interdict_source"
    SNIPE_RESOURCE = "snipe_resource"
    SNEAK_ATTACK = "sneak_attack"
    # Consolidation may become an army-level rule, like finish mode, rather
    # than only a local planet role.
    CONSOLIDATE = "consolidate"
    HOLD = "hold"


class SourceRole:
    LOCAL_DEFENDER = "local_defender"
    FRONT_DEFENDER = "front_defender"
    SUPPORT = "support"
    SNIPER = "sniper"
    SNEAK_ATTACKER = "sneak_attacker"
    EXPANDER = "expander"
    CONSOLIDATOR = "consolidator"
    FRONT_ATTACKER = "front_attacker"
    BALANCED = "balanced"


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    action_type:      str


@dataclass
class DecisionContext:
    stage: str
    directive: SituationReport
    retention_floor: int
    retention_mult: float
    enemy_awareness: float
    priorities: list
    target_pools: dict
    source_contexts: dict | None = None


@dataclass
class SourceContext:
    planet_id: int
    is_orbiting: bool
    is_threatened: bool
    is_exposed: bool
    role: str
    allowed_actions: tuple
    defensive_pressure: float
    local_priority: str
    reserve_mult: float
    reason: str

def _my_prod_ratio(gs):
    total_prod = sum(p.production for p in gs.planets if p.id not in gs.comet_planet_ids)
    return sum(p.production for p in gs.my_planets) / max(1, total_prod)


def _prod_share_vs_enemy(gs):
    my_prod = sum(p.production for p in gs.my_planets)
    enemy_prod = sum(p.production for p in gs.enemy_planets)
    return my_prod / max(1, my_prod + enemy_prod)


def game_stage(gs):
    total_non_comet  = [p for p in gs.planets if p.id not in gs.comet_planet_ids]
    neutral_fraction = len(gs.neutral_planets) / max(1, len(total_non_comet))
    prod_share       = _prod_share_vs_enemy(gs)
    if neutral_fraction < 0.12 or (prod_share >= 0.60 and neutral_fraction < 0.35):
        return "late"
    if neutral_fraction > 0.45 and prod_share < 0.55:
        return "early"
    return "mid"


def _ranked_planets(gs, opportunities):
    result = []
    for opp in opportunities:
        planet = gs.planet_by_id.get(opp.planet_id)
        if planet is not None:
            result.append(planet)
    return result

def build_decision_context(gs, report: "SituationReport | None" = None) -> DecisionContext:
    """Synthesize assessments into planner priorities.

    This first version intentionally mirrors the old stage config behavior so
    later decision-rule changes can be measured against a stable baseline.
    """
    report = report if report is not None else assess_situation(gs)
    stage = report.stage
    directive = report
    neutral_targets = _ranked_planets(gs, report.neutral_opps)
    enemy_targets = _ranked_planets(gs, report.enemy_opps)
    if stage == "early":
        ctx = DecisionContext(
            stage="early", directive=directive,
            retention_floor=RETENTION_EARLY, retention_mult=1.0,
            enemy_awareness=0.25,
            priorities=["defend", "expand"],
            target_pools={"expand": neutral_targets + enemy_targets},
        )
        ctx.source_contexts = build_source_contexts(report, ctx)
        return ctx
    if stage == "mid":
        pool = enemy_targets if directive.enemy_only else enemy_targets + neutral_targets
        ctx = DecisionContext(
            stage="mid", directive=directive,
            retention_floor=RETENTION_MID, retention_mult=directive.retention_mult,
            enemy_awareness=0.5,
            priorities=["defend", "attack"],
            target_pools={"attack": pool},
        )
        ctx.source_contexts = build_source_contexts(report, ctx)
        return ctx
    ctx = DecisionContext(
        stage="late", directive=directive,
        retention_floor=RETENTION_MID if directive.mode == "finish" else RETENTION_LATE,
        retention_mult=directive.retention_mult,
        enemy_awareness=1.0,
        priorities=["defend", "attack"],
        target_pools={"attack": enemy_targets},
    )
    ctx.source_contexts = build_source_contexts(report, ctx)
    return ctx


def build_source_contexts(report: SituationReport, ctx: DecisionContext) -> dict:
    exposed_orbiting = any(src.is_exposed for src in report.sources)
    result = {}
    for src in report.sources:
        source_pressure = defensive_pressure(src)
        if src.is_threatened:
            role = SourceRole.FRONT_DEFENDER if src.is_orbiting else SourceRole.LOCAL_DEFENDER
            allowed_actions = (ActionType.REINFORCE_ALLY, ActionType.SUPPORT_ALLY)
            local_priority = "defend"
            reserve_mult = 1.8
            reason = f"net_threat={src.net_threat:.0f}"
        elif src.is_exposed:
            role = SourceRole.FRONT_DEFENDER
            allowed_actions = (
                ActionType.REINFORCE_ALLY,
                ActionType.SUPPORT_ALLY,
                ActionType.STRIKE_ENEMY,
                ActionType.EXPAND_NEUTRAL,
            )
            local_priority = "hold"
            reserve_mult = 1.4
            reason = f"orbiting security={src.security:.2f}"
        elif not src.is_orbiting and exposed_orbiting and ctx.directive.mode not in ("finish", "press"):
            role = SourceRole.SUPPORT
            allowed_actions = (
                ActionType.SUPPORT_ALLY,
                ActionType.EXPAND_NEUTRAL,
                ActionType.STRIKE_ENEMY,
            )
            local_priority = "support" 
            reserve_mult = 1.2
            reason = "safe source near exposed orbiting front"
        elif "expand" in ctx.priorities:
            role = SourceRole.EXPANDER if not src.is_orbiting else SourceRole.BALANCED
            allowed_actions = (
                ActionType.EXPAND_NEUTRAL,
                ActionType.STRIKE_ENEMY,
                ActionType.SUPPORT_ALLY,
            )
            local_priority = "expand"
            reserve_mult = 1.0
            reason = "global expansion priority"
        elif ctx.directive.mode in ("finish", "press"):
            role = SourceRole.FRONT_ATTACKER if src.is_orbiting else SourceRole.BALANCED
            allowed_actions = (
                ActionType.STRIKE_ENEMY,
                ActionType.EXPAND_NEUTRAL,
                ActionType.SUPPORT_ALLY,
            )
            local_priority = "attack"
            reserve_mult = 0.8
            reason = f"directive={ctx.directive.mode}"
        else:
            role = SourceRole.BALANCED
            allowed_actions = (
                ActionType.STRIKE_ENEMY,
                ActionType.EXPAND_NEUTRAL,
                ActionType.SUPPORT_ALLY,
            )
            local_priority = "attack"
            reserve_mult = 1.0
            reason = "global attack priority"

        result[src.planet_id] = SourceContext(
            planet_id=src.planet_id,
            is_orbiting=src.is_orbiting,
            is_threatened=src.is_threatened,
            is_exposed=src.is_exposed,
            role=role,
            allowed_actions=allowed_actions,
            defensive_pressure=source_pressure,
            local_priority=local_priority,
            reserve_mult=reserve_mult,
            reason=reason,
        )
    return result


def _trace_sources(source_contexts: dict | None, trace: list) -> None:
    if not source_contexts:
        return
    for src in sorted(source_contexts.values(), key=lambda item: item.planet_id):
        trace.append(
            f"  [source] #{src.planet_id}: role={src.role}"
            f" local={src.local_priority}"
            f" allowed={','.join(src.allowed_actions)}"
            f" pressure={src.defensive_pressure:.2f}"
            f" reserve_mult={src.reserve_mult:.1f}"
            f" orbiting={src.is_orbiting} exposed={src.is_exposed}"
            f" threatened={src.is_threatened} ({src.reason})"
        )


def _source_priority_allows(src_ctx: SourceContext | None, priority: str,
                            directive: SituationReport | None) -> bool:
    if src_ctx is None:
        return True
    if priority == "expand":
        return (
            ActionType.EXPAND_NEUTRAL in src_ctx.allowed_actions
            or ActionType.STRIKE_ENEMY in src_ctx.allowed_actions
        )
    if priority == "attack":
        return (
            ActionType.STRIKE_ENEMY in src_ctx.allowed_actions
            or ActionType.EXPAND_NEUTRAL in src_ctx.allowed_actions
        )
    if priority == "reinforce":
        return (
            ActionType.REINFORCE_ALLY in src_ctx.allowed_actions
            or ActionType.SUPPORT_ALLY in src_ctx.allowed_actions
        )
    return True


def _action_type_for_target(priority: str, target) -> str:
    if priority == "reinforce":
        return ActionType.REINFORCE_ALLY
    if target.owner == -1:
        return ActionType.EXPAND_NEUTRAL
    return ActionType.STRIKE_ENEMY


def plan_defense(gs, cfg: DecisionContext, report: SituationReport,
                 committed: dict, trace: list) -> list:
    intents = []
    for threat in report.threats:
        planet = gs.planet_by_id.get(threat.planet_id)
        if planet is None:
            continue
        net = threat.net_threat
        enemy_eta = threat.enemy_eta
        if net <= 0:
            continue
        if cfg.stage == "early" and net < EARLY_DEFENSE_NET_THRESHOLD:
            trace.append(f"[defense] #{planet.id}: threat too small (net={net:.0f} < {EARLY_DEFENSE_NET_THRESHOLD})")
            continue
        needed = int(net) + 1
        if planet.production == 0 or needed > planet.production * gs.turns_remaining:
            trace.append(f"[defense] #{planet.id}: not worth defending (prod={planet.production}, needed={needed})")
            continue
        sent_total = 0
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0:
                break
            src_ctx = cfg.source_contexts.get(src.id) if cfg.source_contexts else None
            if not _source_priority_allows(src_ctx, "reinforce", cfg.directive):
                if src_ctx is not None:
                    trace.append(f"[defense] #{planet.id}: src #{src.id} cannot support"
                                 f" (role={src_ctx.role}, allowed={','.join(src_ctx.allowed_actions)})")
                continue
            reserve   = _source_reserve(src, cfg.retention_floor, cfg.retention_mult, gs, src_ctx)
            available = src.ships - committed[src.id] - reserve
            send      = min(available, needed)
            if send <= 0:
                continue
            dist = distance(src.x, src.y, planet.x, planet.y)
            if travel_time(send, dist) > enemy_eta:
                trace.append(f"[defense] #{planet.id}: src #{src.id} too slow"
                              f" (eta={travel_time(send, dist)} > threat_eta={enemy_eta})")
                break
            intents.append(Intent(src.id, planet.id, send, ActionType.REINFORCE_ALLY))
            committed[src.id] += send
            needed -= send
            sent_total += send
        if sent_total > 0:
            trace.append(f"[defense] #{planet.id}: sent {sent_total}"
                         f" (net_threat={net:.0f}, enemy_eta={enemy_eta})")
        else:
            trace.append(f"[defense] #{planet.id}: threatened (net={net:.0f}) but no sources available in time")
    return intents


def plan_expand(gs, cfg: DecisionContext, committed: dict, targeted: set, trace: list,
                neutral_opps=None) -> list:
    target_pool = cfg.target_pools.get("expand", [])
    trace.append(f"[expand] pool={len(target_pool)}"
                 f" ({len(gs.neutral_planets)} neutral, {len(gs.enemy_planets)} enemy),"
                 f" enemy_awareness={cfg.enemy_awareness}")
    return _source_first_assignments(
        gs, target_pool, cfg.retention_floor, cfg.retention_mult,
        "expand", cfg.enemy_awareness, committed, targeted, cfg.directive,
        source_contexts=cfg.source_contexts,
        trace=trace,
        neutral_opps=neutral_opps,
        enemy_opps=cfg.directive.enemy_opps,
    )


def plan_attack(gs, cfg: DecisionContext, committed: dict, targeted: set, trace: list) -> list:
    target_pool = cfg.target_pools.get("attack", [])
    trace.append(f"[attack] directive={cfg.directive.mode} (adv={cfg.directive.advantage:.2f},"
                 f" prod_share={cfg.directive.prod_share:.2f}, ship_share={cfg.directive.ship_share:.2f}),"
                 f" pool={len(target_pool)} targets"
                 f" ({sum(1 for t in target_pool if t.owner != -1)} enemy,"
                 f" {sum(1 for t in target_pool if t.owner == -1)} neutral)")
    return _source_first_assignments(
        gs, target_pool, cfg.retention_floor, cfg.retention_mult,
        "attack", cfg.enemy_awareness, committed, targeted, cfg.directive,
        source_contexts=cfg.source_contexts,
        trace=trace,
        neutral_opps=cfg.directive.neutral_opps,
        enemy_opps=cfg.directive.enemy_opps,
    )


def _trace_situation(report: SituationReport, trace: list) -> None:
    t = report.tempo
    trace.append(
        f"[situation] stage={report.stage}  prod={t.my_prod} vs {t.enemy_prod}"
        f" (prod_share={t.prod_share:.2f} delta={t.prod_delta:+d})"
        f"  ship_share={t.ship_share:.2f}  exchange_tempo={t.exchange_tempo:+.2f}"
        f"  neutral_frac={t.neutral_fraction:.2f} contested={t.contested_neutrals}"
        f"  dominant={t.dominant_tempo}"
        + (" PROD_BEHIND" if t.prod_behind else "")
        + (" EXCHANGE_BEHIND" if t.exchange_behind else "")
    )
    if report.threats:
        for th in report.threats:
            tag = " CRITICAL" if th.is_critical else ""
            trace.append(
                f"  [threat] #{th.planet_id}(prod={th.production}):"
                f" net={th.net_threat:.0f} eta={th.enemy_eta}{tag}"
            )
    else:
        trace.append("  [threat] none")

    for opp in report.neutral_opps[:3]:
        trace.append(
            f"  [neutral] #{opp.planet_id}(prod={opp.production}):"
            f" score={opp.score:.1f}  chain={opp.chain_value:.1f}"
            f"  posture={opp.posture} req={opp.required_ships}"
            f"  eta={opp.my_eta:.0f}/{opp.enemy_eta:.0f}"
            f"  race_delta={opp.race_delta:+.0f}  contested={opp.contested}"
            f"  garrison={opp.garrison:+.0f} "
        )
    for opp in report.enemy_opps[:3]:
        trace.append(
            f"  [enemy]   #{opp.planet_id}(prod={opp.production}):"
            f" score={opp.score:.1f}  vuln={opp.vulnerability:.2f}"
            f"  reinforce={opp.reinforce_capacity:.0f}  hold={opp.hold_score:.2f}"
            f"  exploit={opp.exploit_type}"
            f" x{opp.exploit_mult:.2f}"
            f" launch={opp.recent_launch_ships}@{opp.turns_since_launch}"
            f" conf={opp.launch_confidence:.2f}"
        )


def plan_assignments(gs, trace: list | None = None) -> list:
    if trace is None:
        trace = []

    report             = assess_situation(gs)
    ctx                = build_decision_context(gs, report)
    trace.append(
        f"[plan] turn={gs.turn} stage={report.stage} directive={ctx.directive.mode}"
        f" weights=g{ctx.directive.growth_weight:.2f}/d{ctx.directive.defense_weight:.2f}"
        f"/a{ctx.directive.attack_weight:.2f}/s{ctx.directive.support_weight:.2f}"
        f" risk={ctx.directive.risk_tolerance:.2f}"
        f" priorities={ctx.priorities}"
        f" my={len(gs.my_planets)}p enemy={len(gs.enemy_planets)}p neutral={len(gs.neutral_planets)}p"
    )
    _trace_situation(report, trace)
    _trace_sources(ctx.source_contexts, trace)

    committed = {p.id: 0 for p in gs.my_planets}
    targeted  = set()
    intents   = []

    defense_intents = []
    for priority in ctx.priorities:
        if priority == "defend":
            defense_intents = plan_defense(gs, ctx, report, committed, trace)
            intents.extend(defense_intents)
        elif priority == "expand":
            intents.extend(plan_expand(gs, ctx, committed, targeted, trace, neutral_opps=report.neutral_opps))
        elif priority == "attack":
            intents.extend(plan_attack(gs, ctx, committed, targeted, trace))

    return intents


def defensive_pressure(src) -> float:
    return src.net_threat


def _target_future_strength(target, travel_turns):
    if target.owner == -1:
        return target.ships
    return effective_garrison(target, travel_turns)


def _target_help(target_id, friendly_inbound, planned_support):
    return friendly_inbound.get(target_id, 0) + planned_support.get(target_id, 0)


def _target_enemy_pressure(target_id, enemy_inbound, enemy_awareness):
    if enemy_awareness <= 0.0:
        return 0
    return int(enemy_inbound.get(target_id, 0) * enemy_awareness)


def _race_adjusted_garrison(target, our_travel_turns, enemy_fleets, planet_by_id,
                             orbiting_planet_ids, angular_velocity):
    """
    For neutral targets: simulate enemy fleet waves up to our arrival and return
    the garrison we will actually face. Returns None when no enemy fleet arrives
    before us (fall back to standard calculation).
    """
    if target.owner != -1:
        return None
    waves = _gather_threat_waves(target, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    if not waves or waves[0][0] >= our_travel_turns:
        return None
    garrison = float(target.ships)
    enemy_captured = False
    prev_turn = 0
    for eta, ships in waves:
        if eta >= our_travel_turns:
            break
        if enemy_captured:
            garrison += target.production * (eta - prev_turn)
        garrison -= ships
        if garrison < 0:
            enemy_captured = True
            garrison = -garrison
        prev_turn = eta
    if enemy_captured:
        garrison += target.production * (our_travel_turns - prev_turn)
    return max(0.0, garrison)


def _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                  enemy_awareness, adj_garrison=None):
    if adj_garrison is not None:
        future_strength = adj_garrison
        enemy_pressure  = 0  # baked into adj_garrison; skip to avoid double-counting
    else:
        future_strength = _target_future_strength(target, travel_turns)
        enemy_pressure  = _target_enemy_pressure(target.id, enemy_inbound, enemy_awareness)
    friendly_help = _target_help(target.id, friendly_inbound, planned_support)
    return max(0, future_strength + enemy_pressure - friendly_help + 1)


def _orbital_buffer_mult(stage, angular_velocity):
    base = {"early": ORBITAL_BUFFER_MULT_EARLY,
            "mid":   ORBITAL_BUFFER_MULT_MID}.get(stage, ORBITAL_BUFFER_MULT_LATE)
    av_scale = min(1.0, abs(angular_velocity) / ORBITAL_BUFFER_AV_REF)
    return 1.0 + (base - 1.0) * av_scale


def _capture_option(target, src, available, friendly_inbound, enemy_inbound, planned_support, enemy_awareness, gs):
    travel_turns = intercept_travel_turns(available, src.x, src.y, target.id,
                                          gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    adj = _race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                  gs.orbiting_planet_ids, gs.angular_velocity)
    needed = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                           enemy_awareness, adj)
    if needed == 0:
        return None
    for _ in range(8):
        if needed > available:
            return None
        travel_turns = intercept_travel_turns(needed, src.x, src.y, target.id,
                                              gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        adj = _race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                      gs.orbiting_planet_ids, gs.angular_velocity)
        updated = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                                enemy_awareness, adj)
        if updated == needed:
            break
        needed = updated
    if needed > available:
        return None
    return needed, travel_turns


def _source_reserve(src, retention_floor, retention_mult, gs, src_ctx: SourceContext | None = None):
    req = _required_garrison(src, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    already = inbound_friendly_ships(src.id, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    garrison_reserve = max(0.0, req - already)
    # Fallback: if threat-wave detection missed a fleet, raw inbound count is the safety net
    enemy_in = inbound_enemy_ships(src.id, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    garrison_reserve = max(garrison_reserve, max(0.0, enemy_in - already))
    if gs.turn < OPENING_SAFE_END:
        prod_factor = RETENTION_PROD_FACTOR_SAFE
    elif gs.turn < OPENING_END:
        prod_factor = RETENTION_PROD_FACTOR_OPENING
    else:
        prod_factor = RETENTION_PROD_FACTOR
    local_mult = src_ctx.reserve_mult if src_ctx is not None else 1.0
    effective_mult = retention_mult * local_mult
    base = max(retention_floor * min(effective_mult, 1.0), src.production * prod_factor * local_mult)
    return max(base, garrison_reserve)


def _local_group_sources(target, gs, committed, retention_floor, retention_mult,
                         source_contexts=None, priority="attack", directive=None):
    nearby = sorted(
        gs.my_planets,
        key=lambda p: distance(p.x, p.y, target.x, target.y),
    )[:LOCAL_STRIKE_CANDIDATES]
    strongest = sorted(
        gs.my_planets,
        key=lambda p: p.ships - committed.get(p.id, 0),
        reverse=True,
    )[:LOCAL_STRIKE_CANDIDATES]

    candidates = []
    for src in nearby + strongest:
        if any(existing.id == src.id for existing, _, _ in candidates):
            continue
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        if not _source_priority_allows(src_ctx, priority, directive):
            continue
        if crosses_sun(src.x, src.y, target.x, target.y):
            continue
        reserve = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            continue
        dist = distance(src.x, src.y, target.x, target.y)
        candidates.append((src, available, dist))
    return candidates


def _local_strike_group(target, gs, committed, retention_floor, retention_mult,
                        friendly_inbound, enemy_inbound, planned_support, enemy_awareness,
                        max_group_size=LOCAL_STRIKE_GROUP_SIZE, source_contexts=None,
                        priority="attack", directive=None):
    candidates = _local_group_sources(
        target, gs, committed, retention_floor, retention_mult,
        source_contexts, priority, directive,
    )
    if len(candidates) < 2:
        return None

    for group_size in range(2, min(max_group_size, len(candidates)) + 1):
        valid = []
        for group in combinations(candidates, group_size):
            slowest_turns = max(
                intercept_travel_turns(max(1, int(available)), src.x, src.y, target.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
                for src, available, _ in group
            )
            adj = _race_adjusted_garrison(target, slowest_turns, gs.enemy_fleets, gs.planet_by_id,
                                          gs.orbiting_planet_ids, gs.angular_velocity)
            needed = _capture_need(target, slowest_turns, friendly_inbound, enemy_inbound,
                                   planned_support, enemy_awareness, adj)
            if needed <= 0:
                continue
            total_available = sum(available for _, available, _ in group)
            if total_available < needed:
                continue

            remaining = math.ceil(needed)
            allocation = []
            for src, available, _ in sorted(group, key=lambda item: (
                intercept_travel_turns(max(1, int(item[1])), item[0].x, item[0].y, target.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity),
                -item[1]
            )):
                send = min(math.ceil(available), remaining)
                if send <= 0:
                    continue
                allocation.append((src, send))
                remaining -= send
                if remaining <= 0:
                    break
            if remaining > 0 or len(allocation) < 2:
                continue

            arrival_times = [
                intercept_travel_turns(ships, src.x, src.y, target.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
                for src, ships in allocation
            ]
            actual_slowest = max(arrival_times)
            if target.owner != -1 and actual_slowest - min(arrival_times) > 1:
                continue  # enemy planet: garrison regrows between waves; wait for tighter window
            adj2 = _race_adjusted_garrison(target, actual_slowest, gs.enemy_fleets, gs.planet_by_id,
                                           gs.orbiting_planet_ids, gs.angular_velocity)
            updated_need = _capture_need(target, actual_slowest, friendly_inbound, enemy_inbound,
                                         planned_support, enemy_awareness, adj2)
            if sum(ships for _, ships in allocation) < updated_need:
                continue
            valid.append((actual_slowest, sum(ships for _, ships in allocation), allocation))

        if valid:
            valid.sort(key=lambda item: (item[0], item[1]))
            return valid[0][2]
    return None


def _use_local_strike_group(target, gs, stage, directive=None):
    if stage == "early":
        if target.owner == -1 and target.production >= 2:
            return 2
        return 0
    if stage == "mid":
        if target.owner != -1 or target.production >= 3:
            return 3
        return 0
    if stage != "late":
        return 0
    if directive is not None and directive.mode in ("finish", "press"):
        return LOCAL_STRIKE_GROUP_SIZE
    return 3


def _local_neutral_score(src, target, available, opp_by_id, gs):
    """Adjust the global assessment score by this source's actual ETA."""
    opp = opp_by_id.get(target.id)
    if opp is None or opp.score <= 0:
        return -1e9
    src_eta = intercept_travel_turns(
        max(1, int(available)), src.x, src.y, target.id,
        gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
    )
    return opp.score * math.exp(-(src_eta - opp.my_eta) / HOLD_HALFLIFE_EARLY)


def _local_enemy_score(src, target, available, opp_by_id, gs):
    """Adjust the global enemy opportunity score by this source's actual ETA."""
    opp = opp_by_id.get(target.id)
    if opp is None or opp.score <= 0:
        return -1e9
    src_eta = intercept_travel_turns(
        max(1, int(available)), src.x, src.y, target.id,
        gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
    )
    return opp.score * math.exp(-(src_eta - opp.my_eta) / HOLD_HALFLIFE)


def _local_assessed_score(src, target, available, neutral_by_id, enemy_by_id, gs, stage):
    if target.owner == -1 and target.id in neutral_by_id:
        return _local_neutral_score(src, target, available, neutral_by_id, gs)
    if target.owner != -1 and target.id in enemy_by_id:
        return _local_enemy_score(src, target, available, enemy_by_id, gs)

def _should_hold(src, available, neutral_opps, gs):
    """Hold this source to accumulate ships for a better neutral next turn."""
    if src.production <= 0 or not neutral_opps:
        return False, None

    def _local_score(opp):
        if opp.score <= 0:
            return -1e9
        src_eta = intercept_travel_turns(
            max(1, int(available)), src.x, src.y, opp.planet_id,
            gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
        )
        return opp.score * math.exp(-(src_eta - opp.my_eta) / HOLD_HALFLIFE_EARLY)

    best_now_score = max(
        (_local_score(opp) for opp in neutral_opps if opp.garrison + 1 <= available),
        default=-1e9,
    )
    if best_now_score <= 0:
        return False, None

    for opp in neutral_opps:  # sorted by score desc
        if opp.production < HOLD_MIN_PRODUCTION:
            continue
        if opp.contested:
            continue
        needed = opp.garrison + 1
        if needed <= available:
            continue
        for wait in range(1, HOLD_MAX_WAIT + 1):
            if available + src.production * wait >= needed:
                future_score = _local_score(opp) * math.exp(-wait / HOLD_HALFLIFE_EARLY)
                if future_score > best_now_score * HOLD_MARGIN:
                    return True, opp
                break
    return False, None



def _build_inbound_maps(gs, target_ids):
    friendly = {
        tid: max(
            inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id,
                                   gs.orbiting_planet_ids, gs.angular_velocity),
            _target_ledger.get(tid, 0),
        )
        for tid in target_ids
    }
    enemy = {
        tid: inbound_enemy_ships(tid, gs.enemy_fleets, gs.planet_by_id,
                                 gs.orbiting_planet_ids, gs.angular_velocity)
        for tid in target_ids
    }
    return friendly, enemy


def _run_coop_pass(coop_needed, targeted, gs, committed, retention_floor, retention_mult,
                   fi, enemy_inbound, planned_support, enemy_awareness,
                   stage, source_contexts, priority, directive, trace):
    intents = []
    for target in coop_needed:
        if target.id in targeted:
            continue
        group_cap = _use_local_strike_group(target, gs, stage, directive)
        if group_cap <= 0:
            continue
        selected = _local_strike_group(
            target, gs, committed, retention_floor, retention_mult,
            fi, enemy_inbound, planned_support, enemy_awareness,
            max_group_size=group_cap, source_contexts=source_contexts,
            priority=priority, directive=directive,
        )
        if selected is None:
            trace.append(f"  [coop #{target.id}]: no viable strike group (cap={group_cap})")
            continue
        group_ships = sum(ships for _, ships in selected)
        for src, ships in selected:
            intents.append(Intent(src.id, target.id, ships, _action_type_for_target(priority, target)))
            committed[src.id] = committed.get(src.id, 0) + ships
        planned_support[target.id] = planned_support.get(target.id, 0) + group_ships
        targeted.add(target.id)
        trace.append(f"  [coop #{target.id}]: FIRE group {[(s.id, n) for s, n in selected]}")
    return intents


def _source_first_assignments(gs, target_pool, retention_floor, retention_mult, priority,
                               enemy_awareness, committed=None, targeted=None, directive=None,
                               source_contexts=None, trace=None, neutral_opps=None,
                               enemy_opps=None):
    if committed is None:
        committed = {p.id: 0 for p in gs.my_planets}
    if targeted is None:
        targeted = set()
    if trace is None:
        trace = []
    neutral_by_id = {opp.planet_id: opp for opp in (neutral_opps or [])}
    enemy_by_id   = {opp.planet_id: opp for opp in (enemy_opps or [])}
    stage       = directive.stage if directive is not None else game_stage(gs)
    finish_mode = directive is not None and directive.mode in ("finish", "press")

    target_ids = [t.id for t in target_pool]
    friendly_inbound, enemy_inbound = _build_inbound_maps(gs, target_ids)
    planned_support = {}
    intents         = []
    coop_needed     = []
    seen_coop       = set()

    def source_sort_key(planet):
        src_ctx = source_contexts.get(planet.id) if source_contexts else None
        allowed = _source_priority_allows(src_ctx, priority, directive)
        return (allowed, planet.ships - committed.get(planet.id, 0))

    sources = sorted(gs.my_planets, key=source_sort_key, reverse=True)

    # ── Solo assignment pass ───────────────────────────────────────────────
    for src in sources:
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        if not _source_priority_allows(src_ctx, priority, directive):
            if src_ctx is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (local={src_ctx.local_priority})")
            continue
        reserve   = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            continue

        fi = {} if finish_mode else friendly_inbound

        if priority == "expand" and stage == "early":
            best_enemy_score = max(
                (
                    _local_assessed_score(src, t, available, neutral_by_id, enemy_by_id, gs, stage)
                    for t in target_pool if t.owner != -1
                ),
                default=-1e9,
            )
            if best_enemy_score <= 0:
                hold, opp = _should_hold(src, available, neutral_opps or [], gs)
                if hold:
                    trace.append(
                        f"  [#{src.id}]: HOLD for #{opp.planet_id}(prod={opp.production})"
                        f" score={opp.score:.1f} > best_now×{HOLD_MARGIN}"
                    )
                    continue

        scored = sorted(
            [
                (t, _local_assessed_score(src, t, available, neutral_by_id, enemy_by_id, gs, stage))
                for t in target_pool if t.id not in targeted
            ],
            key=lambda x: x[1],
            reverse=True,
        )

        def try_target(target, score):
            option = _capture_option(target, src, available, fi, enemy_inbound,
                                     planned_support, enemy_awareness, gs)
            if option is None:
                if target.id not in targeted and target.id not in seen_coop:
                    coop_needed.append(target)
                    seen_coop.add(target.id)
                return None
            needed, _ = option
            if aim_angle(src.x, src.y, src.radius, target.id,
                         gs.planet_by_id, gs.orbiting_planet_ids,
                         gs.angular_velocity, needed) is None:
                trace.append(f"  [#{src.id}→#{target.id}]: aim_angle failed"
                             f" (orbiting={target.id in gs.orbiting_planet_ids},"
                             f" needed={needed}, score={score:.1f})")
                return None
            return target, needed, score

        result = None
        for target, score in scored[:TARGET_CHECK_LIMIT]:
            result = try_target(target, score)
            if result is not None:
                break

        if result is not None:
            target, needed, score = result
            intents.append(Intent(src.id, target.id, needed, _action_type_for_target(priority, target)))
            committed[src.id]  = committed.get(src.id, 0) + needed
            planned_support[target.id] = planned_support.get(target.id, 0) + needed
            targeted.add(target.id)
            trace.append(f"  [#{src.id}→#{target.id}]: FIRE {needed}"
                         f" (avail={available:.0f}, score={score:.1f})")

    # ── Cooperative assignment pass ────────────────────────────────────────
    fi_for_coop = {} if finish_mode else friendly_inbound
    intents.extend(_run_coop_pass(
        coop_needed, targeted, gs, committed, retention_floor, retention_mult,
        fi_for_coop, enemy_inbound, planned_support, enemy_awareness,
        stage, source_contexts, priority, directive, trace,
    ))

    return intents
