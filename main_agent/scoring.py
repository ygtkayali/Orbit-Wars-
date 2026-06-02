import math

from .analysis import (
    closing_threat_to,
    compute_danger_zone_strength,
    compute_exposure_pressure,
)
from .constants import *
from .geometry import distance, intercept_travel_turns
from .sources import SourceRole


def score_target(target, src, available, gs, view, stage):
    travel_turns  = intercept_travel_turns(available, src.x, src.y, target.id,
                                           gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    useful_turns  = max(0, gs.turns_remaining - travel_turns)
    if stage == "late" and useful_turns <= 0:
        return -1e9
    halflife      = HOLD_HALFLIFE_EARLY if stage == "early" else HOLD_HALFLIFE
    dist_discount = math.exp(-travel_turns / halflife)
    owner_factor  = 1.5 if target.owner != -1 else 1.0
    enemy_pressure  = view.inbound_enemy_pressure[target.id]
    pressure_factor = 1.0 / (1.0 + INBOUND_THREAT_WEIGHT * enemy_pressure)
    closing = closing_threat_to(src, target, gs.planet_by_id, gs.orbiting_planet_ids,
                                gs.angular_velocity) if target.owner != -1 else 0.0
    closing_factor  = 1.0 + CLOSING_THREAT_WEIGHT * closing / (1.0 + closing)
    recently_launched = (target.owner != -1 and any(
        distance(f.x, f.y, target.x, target.y) < COUNTER_ATTACK_RADIUS
        for f in gs.enemy_fleets
    ))
    counter_factor = COUNTER_ATTACK_FACTOR if recently_launched else 1.0

    target_sec = view.target_security.get(target.id, 0.5)
    security_factor = max(TARGET_SECURITY_MIN,
                          1.0 + TARGET_SECURITY_SLOPE * (target_sec - 0.5))

    garrison_cost = target.ships + 1 + (target.production * travel_turns if target.owner != -1 else 0)
    if target.owner != -1 and view.in_my_danger_zone.get(target.id, False):
        garrison_cost *= SMOTHER_COST_DISCOUNT
    if stage == "early":
        gross = target.production ** EARLY_PROD_VALUE_EXP * useful_turns * dist_discount * owner_factor * pressure_factor * counter_factor * closing_factor * security_factor
        score = gross / max(1, garrison_cost)
    else:
        gross = target.production ** PROD_VALUE_EXP * useful_turns * dist_discount * owner_factor * pressure_factor * counter_factor * closing_factor * security_factor
        score = gross - garrison_cost
    return score


def _weakest_enemy_score(raw_score, target, gs):
    if raw_score <= 0:
        return raw_score, ""
    if not getattr(gs, "is_four_player", False):
        return raw_score, ""
    if target.owner == -1 or target.owner == gs.player:
        return raw_score, ""
    if target.owner != getattr(gs, "weakest_enemy", None):
        return raw_score, ""
    boosted = raw_score * WEAKEST_ENEMY_SCORE_MULT_4P
    return boosted, f" weak_enemy x{WEAKEST_ENEMY_SCORE_MULT_4P:.2f}"


def _enemy_battle_score(raw_score, target, gs, view):
    if raw_score <= 0:
        return raw_score, ""
    if not getattr(gs, "is_four_player", False):
        return raw_score, ""
    opportunity = getattr(view, "enemy_battles", {}).get(target.id)
    if opportunity is None:
        return raw_score, ""
    boosted = raw_score * BR_ENEMY_BATTLE_SCORE_MULT
    return (
        boosted,
        f" enemy_battle eta={opportunity.battle_eta} post={opportunity.projected_ships}"
        f" x{BR_ENEMY_BATTLE_SCORE_MULT:.2f}",
    )


def _opening_rotating_neutral_score(raw_score, target, src, available, gs, view, stage):
    if raw_score <= 0:
        return raw_score, ""
    if stage != "early" or gs.turn >= BR_OPENING_NEUTRAL_TURN_LIMIT:
        return raw_score, ""
    if not getattr(gs, "is_four_player", False):
        return raw_score, ""
    if target.owner != -1 or target.id not in gs.orbiting_planet_ids:
        return raw_score, ""

    travel_turns = intercept_travel_turns(
        available, src.x, src.y, target.id,
        gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity
    )
    send_proxy = target.ships + 1
    risk_flags = 0
    if travel_turns >= BR_ROTATING_NEUTRAL_LONG_TRAVEL:
        risk_flags += 1
    if send_proxy > available * BR_ROTATING_NEUTRAL_SEND_FRAC:
        risk_flags += 1
    if view.target_security[target.id] < BR_ROTATING_NEUTRAL_SECURITY:
        risk_flags += 1
    if view.inbound_enemy[target.id] > 0:
        risk_flags += 1

    if risk_flags < 2:
        return raw_score, ""

    penalized = raw_score * BR_ROTATING_NEUTRAL_SCORE_MULT
    return (
        penalized,
        f" rotating_neutral risk={risk_flags} x{BR_ROTATING_NEUTRAL_SCORE_MULT:.2f}",
    )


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


def _objective_target_score(raw_score, target, objective_ids):
    """Boost targets on the committed front objective so the single attack-selection
    pass naturally fires at the front (and stays above the ROI floor). One selection
    surface: the relay only hauls ships; scoring decides what gets struck."""
    if raw_score <= 0 or not objective_ids or target.id not in objective_ids:
        return raw_score, ""
    return raw_score * OBJECTIVE_SCORE_MULT, f" objective x{OBJECTIVE_SCORE_MULT:.2f}"


def biased_score(target, src, available, gs, view, stage, src_ctx, objective_ids=None):
    """Canonical target score: base score_target + role-aware bias + front objective.

    Returns (score, bias_note). Callers should sort by score descending.
    """
    raw = score_target(target, src, available, gs, view, stage)
    boosted, neutral_note = _opening_rotating_neutral_score(
        raw, target, src, available, gs, view, stage
    )
    boosted, weak_note = _weakest_enemy_score(boosted, target, gs)
    boosted, battle_note = _enemy_battle_score(boosted, target, gs, view)
    boosted, role_note = _role_target_score(boosted, src_ctx, target, src)
    score, obj_note = _objective_target_score(boosted, target, objective_ids)
    return score, neutral_note + weak_note + battle_note + role_note + obj_note


def prospective_retention_need(target, gs, view, stage):
    """Extra ships a mid/late enemy capture should carry to survive its weak turn."""
    if stage == "early" or target.owner == -1:
        return 0
    remaining_enemies = [p for p in gs.enemy_planets if p.id != target.id]
    exposure = compute_exposure_pressure(
        target, remaining_enemies, gs.planet_by_id,
        gs.orbiting_planet_ids, gs.angular_velocity,
    )
    danger = compute_danger_zone_strength(
        target, remaining_enemies, gs.planet_by_id,
        gs.orbiting_planet_ids, gs.angular_velocity,
    )
    security = view.target_security.get(target.id, 0.5)
    security_scale = 1.0 + FOOTHOLD_SECURITY_MULT * max(0.0, 0.5 - security)
    reserve = (FOOTHOLD_EXPOSURE_MULT * exposure
               + FOOTHOLD_DANGER_MULT * danger) * security_scale
    return min(FOOTHOLD_RETENTION_CAP, math.ceil(reserve))


def target_roi(target, src, available, gs, view, stage, planned_support,
               objective_ids=None):
    """Per-ship expected return of capturing `target` from `src`.

    Cheap proxy: uses (target.ships + prod*travel for enemies) - friendly_help
    as the cost denominator (no convergence). Enemy targets double the numerator
    to credit the production we deny them ("ship change").
    Returns 0 when the play can't pay back (no useful turns left).

    Targets on the committed front objective are boosted by OBJECTIVE_SCORE_MULT so
    the mid/late firing order (keyed on this ROI) prefers cracking the front.
    """
    travel_turns = intercept_travel_turns(available, src.x, src.y, target.id,
                                          gs.planet_by_id, gs.orbiting_planet_ids,
                                          gs.angular_velocity)
    useful_turns = max(0, gs.turns_remaining - travel_turns)
    if useful_turns <= 0:
        return 0.0
    friendly_help = view.inbound_friendly[target.id] + planned_support.get(target.id, 0)
    if target.owner == -1:
        needed_proxy = max(1, target.ships + 1 - friendly_help)
        roi = (target.production * useful_turns) / needed_proxy
    else:
        retention = prospective_retention_need(target, gs, view, stage)
        needed_proxy = max(1, target.ships + target.production * travel_turns + 1
                           + retention - friendly_help)
        roi = (2 * target.production * useful_turns) / needed_proxy
    if objective_ids and target.id in objective_ids:
        roi *= OBJECTIVE_SCORE_MULT
    return roi
