"""Pure pass-through: planner already baked sizing into Intent.num_ships."""
from .geometry import aim_angle


def intents_to_moves(intents, gs, pending, trace=None, pos_cache=None):
    moves, already_committed = [], {}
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
        send = int(min(intent.num_ships, available))
        if send <= 0:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED no ships available (available={available})"
                )
            continue
        angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                          gs.planet_by_id, gs.orbiting_planet_ids,
                          gs.angular_velocity, send,
                          gs.comet_groups, gs.comet_planet_ids, gs.turn,
                          pos_cache=pos_cache)
        if angle is None:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED aim_angle failed (planned={intent.num_ships}, send={send})"
                )
            continue
        if (intent.priority in ("expand", "attack")
                and intent.min_capture > 0 and send < intent.min_capture):
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED below planner threshold"
                    f" (send={send}, min_capture={intent.min_capture})"
                )
            continue
        moves.append([intent.from_planet_id, angle, send])
        already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
        pending.record(intent.target_planet_id, send, intent.eta)
        if trace is not None:
            trace.append(
                f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                f" MOVE {send} (priority={intent.priority})"
            )
    return moves
