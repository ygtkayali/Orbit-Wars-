import math

from .constants import *
from .geometry import aim_angle
from .ledger import _target_ledger
from .strategy import _orbital_buffer_mult, game_stage


def intents_to_moves(intents, gs, trace=None):
    moves, already_committed = [], {}
    stage = game_stage(gs)
    for intent in intents:
        src = gs.planet_by_id.get(intent.from_planet_id)
        if src is None:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    " DROPPED source missing"
                )
            continue
        available = max(0, src.ships - already_committed.get(intent.from_planet_id, 0))
        send_count = intent.num_ships
        if intent.target_planet_id in gs.orbiting_planet_ids and gs.angular_velocity != 0.0:
            mult = _orbital_buffer_mult(stage, gs.angular_velocity)
            buffered = min(available, math.ceil(intent.num_ships * mult))
            angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                              gs.planet_by_id, gs.orbiting_planet_ids,
                              gs.angular_velocity, buffered)
            if angle is not None:
                send_count = buffered
            else:
                angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                                  gs.planet_by_id, gs.orbiting_planet_ids,
                                  gs.angular_velocity, intent.num_ships)
        else:
            if stage == "early":
                tp = gs.planet_by_id.get(intent.target_planet_id)
                if tp is not None and tp.production >= STATIC_BUFFER_PROD_THRESHOLD:
                    send_count = min(available, math.ceil(intent.num_ships * STATIC_BUFFER_MULT_EARLY))
            angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                              gs.planet_by_id, gs.orbiting_planet_ids,
                              gs.angular_velocity, send_count)
        if angle is None:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED aim_angle failed (planned={intent.num_ships})"
                )
            continue
        send = int(min(send_count, available))
        if send <= 0:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED no ships available (available={available})"
                )
            continue
        if intent.priority in ("expand", "attack"):
            target_planet = gs.planet_by_id.get(intent.target_planet_id)
            if target_planet is not None and send <= target_planet.ships:
                if trace is not None:
                    trace.append(
                        f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                        f" DROPPED insufficient send"
                        f" (send={send}, target_ships={target_planet.ships})"
                    )
                continue
        moves.append([intent.from_planet_id, angle, send])
        already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
        _target_ledger[intent.target_planet_id] = _target_ledger.get(intent.target_planet_id, 0) + send
        if trace is not None:
            trace.append(
                f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                f" MOVE {send} (priority={intent.priority})"
            )
    return moves
