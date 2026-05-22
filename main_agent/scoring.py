import math

from .analysis import inbound_enemy_ships
from .constants import *
from .geometry import distance, intercept_travel_turns
from .sources import SourceRole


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


def biased_score(target, src, available, gs, stage, src_ctx):
    """Canonical target score: base score_target + role-aware bias.

    Returns (score, bias_note). Callers should sort by score descending.
    """
    raw = score_target(target, src, available, gs, stage)
    return _role_target_score(raw, src_ctx, target, src)
