"""Pure pass-through: planner already baked buffering into Intent.num_ships."""
from .geometry import aim_angle


def intents_to_moves(intents, gs, pending, trace=None):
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
                          gs.angular_velocity, send)
        if angle is None:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED aim_angle failed (planned={intent.num_ships}, send={send})"
                )
            continue
        if intent.priority in ("expand", "attack"):
            target_planet = gs.planet_by_id.get(intent.target_planet_id)
            if target_planet is not None:
                if intent.group_id is None:
                    # Solo: trust planner's arrival-time threshold instead of
                    # the current target.ships, which ignores en-route decay.
                    if intent.min_capture > 0 and send < intent.min_capture:
                        if trace is not None:
                            trace.append(
                                f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                                f" DROPPED below planner threshold"
                                f" (send={send}, min_capture={intent.min_capture})"
                            )
                        continue
                else:
                    # Coop: keep legacy per-wave check; A3 showed removing it regresses.
                    if send <= target_planet.ships:
                        if trace is not None:
                            trace.append(
                                f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                                f" DROPPED insufficient send (coop)"
                                f" (send={send}, target_ships={target_planet.ships})"
                            )
                        continue
        moves.append([intent.from_planet_id, angle, send])
        already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
        pending.record(intent.target_planet_id, send)
        if trace is not None:
            trace.append(
                f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                f" MOVE {send} (priority={intent.priority})"
            )
    return moves
