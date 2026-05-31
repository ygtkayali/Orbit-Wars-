"""Ship-count buffering for capture commitments.

The planner is the only caller. Execution is a pure pass-through.
"""
import math

from .constants import *
from .geometry import aim_angle, distance


def orbital_buffer_mult(stage, angular_velocity):
    base = {"early": ORBITAL_BUFFER_MULT_EARLY,
            "mid":   ORBITAL_BUFFER_MULT_MID}.get(stage, ORBITAL_BUFFER_MULT_LATE)
    av_scale = min(1.0, abs(angular_velocity) / ORBITAL_BUFFER_AV_REF)
    return 1.0 + (base - 1.0) * av_scale


def neutral_dist_scale(src, target):
    """Linear scale [0, 1] based on distance, capped at NEUTRAL_BUFFER_DIST_CAP."""
    dist = distance(src.x, src.y, target.x, target.y)
    return min(1.0, dist / NEUTRAL_BUFFER_DIST_CAP)


def buffered_send(needed, src, target_id, gs, stage, cap):
    """Return the ship count to actually send. Mirrors the legacy executor
    behavior so this function alone determines send_count for an Intent.

    - Orbital target: try buffered (capped at `cap`); if aim_angle works use it,
      else fall back to `needed`.
    - Static early-game high-prod target: return the static-buffered count
      (capped at `cap`) WITHOUT aim-check or fallback. Executor will drop on
      aim failure — this matches legacy behavior, where some captures get
      dropped because the static buffer over-inflates the fleet.
    - Otherwise: return `needed`.
    """
    if needed <= 0:
        return needed

    target = gs.planet_by_id.get(target_id)
    is_neutral = target is not None and target.owner == -1
    dist_scale = neutral_dist_scale(src, target) if is_neutral and target is not None else 1.0

    is_orbital = (target_id in gs.orbiting_planet_ids and gs.angular_velocity != 0.0)
    if is_orbital:
        max_mult = orbital_buffer_mult(stage, gs.angular_velocity)
        mult = 1.0 + (max_mult - 1.0) * dist_scale
        buffered = min(cap, math.ceil(needed * mult))
        if buffered > needed:
            angle = aim_angle(src.x, src.y, src.radius, target_id,
                              gs.planet_by_id, gs.orbiting_planet_ids,
                              gs.angular_velocity, buffered, turn=gs.turn)
            if angle is not None:
                return buffered
        return needed

    if stage == "early" and target is not None and target.production >= STATIC_BUFFER_PROD_THRESHOLD:
        max_mult = STATIC_BUFFER_MULT_EARLY
        mult = 1.0 + (max_mult - 1.0) * dist_scale
        return min(cap, math.ceil(needed * mult))
    return needed
