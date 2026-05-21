import math
from dataclasses import dataclass
from itertools import combinations

from .analysis import (
    _gather_threat_waves,
    _required_garrison,
    effective_garrison,
    inbound_enemy_ships,
    inbound_friendly_ships,
    threat_info,
)
from .constants import *
from .geometry import (
    aim_angle,
    crosses_sun,
    distance,
    intercept_travel_turns,
    travel_time,
)
from .ledger import _target_ledger
from .trace import _trace_sources, _trace_threats


class SourceRole:
    LOCAL_DEFENDER = "local_defender"
    FRONT_DEFENDER = "front_defender"
    SUPPORT = "support"
    EXPANDER = "expander"
    FRONT_ATTACKER = "front_attacker"
    BALANCED = "balanced"


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    priority:         str  # "expand" | "attack" | "reinforce"


@dataclass
class Posture:
    mode: str
    retention_mult: float
    enemy_only: bool
    prod_share: float
    ship_share: float
    available_ratio: float
    advantage: float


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
        reserve = _source_reserve(planet, retention_floor, retention_mult, gs)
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


def _build_source_contexts(gs, stage, posture):
    any_exposed_orbiting = any(
        (p.id in gs.orbiting_planet_ids)
        and _security_at(p.x, p.y, gs) < EXPOSED_SECURITY_THRESHOLD
        for p in gs.my_planets
    )
    return {
        p.id: _classify_source(p, gs, stage, posture, any_exposed_orbiting)
        for p in gs.my_planets
    }


def _role_target_score(raw_score, src_ctx, target, src):
    if raw_score <= 0 or src_ctx is None:
        return raw_score, ""
    if src_ctx.role == SourceRole.SUPPORT:
        d = distance(src.x, src.y, target.x, target.y)
        if d >= ROLE_BIAS_SUPPORT_CLOSE_RADIUS:
            return raw_score, ""
        nudge = min(ROLE_BIAS_SUPPORT_CLOSE_MAX,
                    raw_score * ROLE_BIAS_SUPPORT_CLOSE_FRAC)
        return raw_score + nudge, f" support raw={raw_score:.1f} +{nudge:.1f}"
    if src_ctx.role == SourceRole.LOCAL_DEFENDER:
        d = distance(src.x, src.y, target.x, target.y)
        if d >= ROLE_BIAS_LOCAL_DEFENDER_CLOSE_RADIUS:
            return raw_score, ""
        nudge = min(ROLE_BIAS_LOCAL_DEFENDER_CLOSE_MAX,
                    raw_score * ROLE_BIAS_LOCAL_DEFENDER_CLOSE_FRAC)
        return raw_score + nudge, f" local raw={raw_score:.1f} +{nudge:.1f}"
    if src_ctx.role == SourceRole.EXPANDER and target.owner == -1:
        d = distance(src.x, src.y, target.x, target.y)
        if d >= ROLE_BIAS_EXPANDER_NEUTRAL_RADIUS:
            return raw_score, ""
        nudge = min(
            ROLE_BIAS_EXPANDER_NEUTRAL_MAX,
            raw_score * ROLE_BIAS_EXPANDER_NEUTRAL_FRAC
            + target.production * ROLE_BIAS_EXPANDER_PROD_BONUS,
        )
        return raw_score + nudge, f" exp raw={raw_score:.1f} +{nudge:.1f}"
    if src_ctx.role != SourceRole.FRONT_DEFENDER or not src_ctx.is_exposed:
        return raw_score, ""
    d = distance(src.x, src.y, target.x, target.y)
    if d >= ROLE_BIAS_CLOSE_RADIUS:
        return raw_score, ""
    nudge = min(ROLE_BIAS_FRONT_DEFENDER_CLOSE_MAX,
                raw_score * ROLE_BIAS_FRONT_DEFENDER_CLOSE_FRAC)
    return raw_score + nudge, f" front raw={raw_score:.1f} +{nudge:.1f}"


def plan_assignments(gs, trace=None):
    posture = combat_posture(gs)
    stage   = game_stage(gs)
    source_contexts = _build_source_contexts(gs, stage, posture)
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
    if stage == "early": return _assignments_early(gs, trace, source_contexts)
    if stage == "mid":   return _assignments_mid(gs, posture, trace, source_contexts)
    return _assignments_late(gs, posture, trace, source_contexts)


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


def _source_reserve(src, retention_floor, retention_mult, gs, src_ctx=None):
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
    base = max(
        retention_floor * min(retention_mult, 1.0) * local_mult,
        src.production * prod_factor * local_mult,
    )
    return max(base, garrison_reserve)


def _local_group_sources(target, gs, committed, retention_floor, retention_mult,
                         source_contexts=None):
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
        if crosses_sun(src.x, src.y, target.x, target.y):
            continue
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        reserve = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            continue
        dist = distance(src.x, src.y, target.x, target.y)
        candidates.append((src, available, dist))
    return candidates


def _local_strike_group(target, gs, committed, retention_floor, retention_mult,
                        friendly_inbound, enemy_inbound, planned_support, enemy_awareness,
                        max_group_size=LOCAL_STRIKE_GROUP_SIZE,
                        source_contexts=None):
    candidates = _local_group_sources(target, gs, committed, retention_floor, retention_mult,
                                      source_contexts)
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


def _use_local_strike_group(target, gs, stage, posture=None):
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
    if posture is not None and posture.mode in ("finish", "press"):
        return LOCAL_STRIKE_GROUP_SIZE
    return 3


def score_target(target, src, available, gs, stage):
    travel_turns  = intercept_travel_turns(available, src.x, src.y, target.id,
                                           gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    useful_turns  = max(0, gs.turns_remaining - travel_turns)
    if stage == "late" and useful_turns <= 0:
        return -1e9
    halflife      = HOLD_HALFLIFE_EARLY if stage == "early" else HOLD_HALFLIFE
    dist_discount = math.exp(-travel_turns / halflife)
    owner_factor  = 1.5 if target.owner != -1 else 1.0
    enemy_pressure  = inbound_enemy_ships(target.id, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    pressure_factor = 1.0 / (1.0 + 0.05 * enemy_pressure)
    recently_launched = (target.owner != -1 and any(
        distance(f.x, f.y, target.x, target.y) < COUNTER_ATTACK_RADIUS
        for f in gs.enemy_fleets
    ))
    counter_factor = COUNTER_ATTACK_FACTOR if recently_launched else 1.0
    garrison_cost = target.ships + 1 + (target.production * travel_turns if target.owner != -1 else 0)
    if stage == "early":
        gross = target.production ** EARLY_PROD_VALUE_EXP * useful_turns * dist_discount * owner_factor * pressure_factor * counter_factor
        score = gross / max(1, garrison_cost)
    else:
        gross = target.production ** PROD_VALUE_EXP * useful_turns * dist_discount * owner_factor * pressure_factor * counter_factor
        score = gross - garrison_cost
    return score


def _source_first_assignments(gs, target_pool, retention_floor, retention_mult, priority,
                               enemy_awareness, committed=None, targeted=None, posture=None,
                               trace=None, source_contexts=None):
    if committed is None:
        committed = {p.id: 0 for p in gs.my_planets}
    if targeted is None:
        targeted = set()

    stage       = game_stage(gs)
    finish_mode = posture is not None and posture.mode in ("finish", "press")

    if trace is not None:
        trace.append(
            f"[{priority}] pool={len(target_pool)}"
            f" ({sum(1 for t in target_pool if t.owner == -1)} neutral,"
            f" {sum(1 for t in target_pool if t.owner != -1)} enemy)"
            f" retention_floor={retention_floor} retention_mult={retention_mult:.2f}"
            f" enemy_awareness={enemy_awareness}"
        )

    target_ids = [t.id for t in target_pool]
    friendly_inbound = {
        tid: max(
            inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity),
            _target_ledger.get(tid, 0),
        )
        for tid in target_ids
    }
    enemy_inbound = {
        tid: inbound_enemy_ships(tid, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        for tid in target_ids
    }
    planned_support = {}
    intents = []
    coop_needed = []  # targets that couldn't be solo-captured
    seen_coop = set()

    sources = sorted(gs.my_planets,
                     key=lambda p: p.ships - committed.get(p.id, 0),
                     reverse=True)

    for src in sources:
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        # Source eligibility: skip sources whose role does not allow this priority
        if src_ctx is not None and src_ctx.allowed_priorities and priority not in src_ctx.allowed_priorities:
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (role={src_ctx.role} allowed={','.join(src_ctx.allowed_priorities)})")
            continue
        if src_ctx is not None and not src_ctx.allowed_priorities:
            # critical source: no outgoing allowed
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (CRITICAL, no outgoing)")
            continue
        reserve   = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            continue

        fi = {} if finish_mode else friendly_inbound

        def _biased_score(t):
            raw = score_target(t, src, available, gs, stage)
            return _role_target_score(raw, src_ctx, t, src)

        scored = sorted(
            [(t, score, bias_note)
             for t in target_pool
             if t.id not in targeted
             for score, bias_note in [_biased_score(t)]],
            key=lambda x: x[1],
            reverse=True,
        )

        fired = False
        for target, score, bias_note in scored[:TARGET_CHECK_LIMIT]:
            option = _capture_option(target, src, available, fi, enemy_inbound,
                                     planned_support, enemy_awareness, gs)
            if option is None:
                if target.id not in targeted and target.id not in seen_coop:
                    coop_needed.append(target)
                    seen_coop.add(target.id)
                if trace is not None:
                    trace.append(
                        f"  [#{src.id}->{target.id}]: capture_option failed -> coop"
                        f" (avail={available:.0f}, score={score:.1f},"
                        f" target_ships={target.ships}, target_prod={target.production}"
                        f"{bias_note})"
                    )
                continue
            needed, _ = option
            if aim_angle(src.x, src.y, src.radius, target.id,
                         gs.planet_by_id, gs.orbiting_planet_ids,
                         gs.angular_velocity, needed) is None:
                if trace is not None:
                    trace.append(
                        f"  [#{src.id}->{target.id}]: aim_angle failed"
                        f" (needed={needed}, score={score:.1f}{bias_note})"
                    )
                continue
            intents.append(Intent(src.id, target.id, needed, priority))
            committed[src.id] = committed.get(src.id, 0) + needed
            planned_support[target.id] = planned_support.get(target.id, 0) + needed
            targeted.add(target.id)
            if trace is not None:
                trace.append(
                    f"  [#{src.id}->{target.id}]: FIRE {needed}"
                    f" (avail={available:.0f}, score={score:.1f},"
                    f" target_ships={target.ships}, target_prod={target.production}"
                    f"{bias_note})"
                )
            fired = True
            break
        if trace is not None and not fired and scored:
            tried = ",".join(f"#{t.id}({s:.1f}{b})" for t, s, b in scored[:TARGET_CHECK_LIMIT])
            trace.append(
                f"  [#{src.id}]: no fire"
                f" (avail={available:.0f}, reserve={reserve:.0f}, tried {tried})"
            )

    # Cooperative pass for targets that couldn't be solo-captured
    for target in coop_needed:
        if target.id in targeted:
            continue
        group_cap = _use_local_strike_group(target, gs, stage, posture)
        if group_cap <= 0:
            if trace is not None:
                trace.append(f"  [coop #{target.id}]: skipped (group_cap=0 for stage={stage})")
            continue
        fi = {} if finish_mode else friendly_inbound
        selected = _local_strike_group(target, gs, committed, retention_floor, retention_mult,
                                       fi, enemy_inbound, planned_support, enemy_awareness,
                                       max_group_size=group_cap,
                                       source_contexts=source_contexts)
        if selected is None:
            if trace is not None:
                trace.append(f"  [coop #{target.id}]: no viable strike group (cap={group_cap})")
            continue
        for src, ships in selected:
            intents.append(Intent(src.id, target.id, ships, priority))
            committed[src.id] = committed.get(src.id, 0) + ships
        planned_support[target.id] = planned_support.get(target.id, 0) + sum(ships for _, ships in selected)
        targeted.add(target.id)
        if trace is not None:
            trace.append(
                f"  [coop #{target.id}]: FIRE group"
                f" {[(src.id, ships) for src, ships in selected]}"
                f" total={sum(ships for _, ships in selected)}"
            )

    return intents


def _assignments_early(gs, trace=None, source_contexts=None):
    committed = {p.id: 0 for p in gs.my_planets}
    targets = gs.neutral_planets + gs.enemy_planets
    return _source_first_assignments(gs, targets, RETENTION_EARLY, 1.0, "expand", 0.25,
                                     committed, trace=trace, source_contexts=source_contexts)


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
            reserve = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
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


def _assignments_mid(gs, posture, trace=None, source_contexts=None):
    retention_mult, enemy_only = posture.retention_mult, posture.enemy_only
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, RETENTION_MID, retention_mult, committed, trace,
                            source_contexts)

    targets = gs.enemy_planets if enemy_only else gs.enemy_planets + gs.neutral_planets
    intents.extend(_source_first_assignments(gs, targets, RETENTION_MID, retention_mult,
                                             "attack", 0.5, committed, targeted, posture,
                                             trace=trace, source_contexts=source_contexts))
    return intents


def _assignments_late(gs, posture, trace=None, source_contexts=None):
    retention_mult = posture.retention_mult
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, RETENTION_LATE, retention_mult, committed, trace,
                            source_contexts)

    retention_floor = RETENTION_MID if posture.mode == "finish" else RETENTION_LATE
    intents.extend(_source_first_assignments(gs, gs.enemy_planets, retention_floor, retention_mult,
                                             "attack", 1.0, committed, targeted, posture,
                                             trace=trace, source_contexts=source_contexts))

    return intents
