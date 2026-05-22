"""Pure pass-through: planner already baked buffering into Intent.num_ships."""
from .geometry import aim_angle
from .ledger import _target_ledger


def intents_to_moves(intents, gs, trace=None):
    moves, already_committed = [], {}
    # Group totals so a single coop member isn't dropped for being individually
    # under-strength against target.ships; the group's sum is what matters.
    group_totals = {}
    for intent in intents:
        if intent.group_id is not None:
            group_totals[intent.group_id] = group_totals.get(intent.group_id, 0) + intent.num_ships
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
                # For coop members, judge sufficiency on the group total, not
                # this single wave.
                effective_send = (group_totals[intent.group_id]
                                  if intent.group_id is not None
                                  else send)
                if effective_send <= target_planet.ships:
                    if trace is not None:
                        trace.append(
                            f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                            f" DROPPED insufficient send"
                            f" (send={send}, group_total={effective_send},"
                            f" target_ships={target_planet.ships})"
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
