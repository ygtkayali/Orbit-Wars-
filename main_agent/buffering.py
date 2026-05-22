import math

from .constants import *
from .geometry import aim_angle


def orbital_buffer_mult(stage, angular_velocity):
    base = {"early": ORBITAL_BUFFER_MULT_EARLY,
            "mid":   ORBITAL_BUFFER_MULT_MID}.get(stage, ORBITAL_BUFFER_MULT_LATE)
    av_scale = min(1.0, abs(angular_velocity) / ORBITAL_BUFFER_AV_REF)
    return 1.0 + (base - 1.0) * av_scale


def buffered_orbital_send(intent, available, gs, stage):
    """Returns (send_count, angle) for an orbiting target.

    Tries the buffered count first; on aim failure falls back to the
    planned count. Mirrors the executor's original behavior verbatim.
    """
    src = gs.planet_by_id[intent.from_planet_id]
    mult = orbital_buffer_mult(stage, gs.angular_velocity)
    buffered = min(available, math.ceil(intent.num_ships * mult))
    angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                      gs.planet_by_id, gs.orbiting_planet_ids,
                      gs.angular_velocity, buffered)
    if angle is not None:
        return buffered, angle
    angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                      gs.planet_by_id, gs.orbiting_planet_ids,
                      gs.angular_velocity, intent.num_ships)
    return intent.num_ships, angle


def buffered_static_send(intent, available, gs, stage):
    """Static (non-orbiting) buffer: early-game high-prod targets get a multiplier."""
    send_count = intent.num_ships
    if stage == "early":
        tp = gs.planet_by_id.get(intent.target_planet_id)
        if tp is not None and tp.production >= STATIC_BUFFER_PROD_THRESHOLD:
            send_count = min(available, math.ceil(intent.num_ships * STATIC_BUFFER_MULT_EARLY))
    return send_count
