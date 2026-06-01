"""Pure pass-through: planner already baked buffering into Intent.num_ships."""
from collections import Counter

from .geometry import aim_angle


def intents_to_moves(intents, gs, pending, trace=None):
    moves, already_committed = [], {}
    coop_staging = {}
    coop_planned_members = Counter(
        intent.group_id for intent in intents if intent.group_id is not None
    )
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
                          gs.comet_groups, gs.comet_planet_ids, gs.turn)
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
                    if intent.min_capture > 0 and send < intent.min_capture:
                        if trace is not None:
                            trace.append(
                                f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                                f" DROPPED below planner threshold"
                                f" (send={send}, min_capture={intent.min_capture})"
                            )
                        continue
                else:
                    move = [intent.from_planet_id, angle, send]
                    coop_staging.setdefault(intent.group_id, []).append((intent, move, send))
                    already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
                    continue
        moves.append([intent.from_planet_id, angle, send])
        already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
        pending.record(intent.target_planet_id, send, intent.eta,
                       capture_attempt=intent.priority in ("expand", "attack"))
        if trace is not None:
            trace.append(
                f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                f" MOVE {send} (priority={intent.priority})"
            )
    for gid, staged in coop_staging.items():
        if len(staged) != coop_planned_members[gid]:
            if trace is not None:
                for intent, _, send in staged:
                    trace.append(
                        f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                        f" DROPPED incomplete coop group"
                        f" (send={send}, staged_members={len(staged)},"
                        f" planned_members={coop_planned_members[gid]})"
                    )
            continue
        total_send = sum(s for _, _, s in staged)
        target_planet = gs.planet_by_id.get(staged[0][0].target_planet_id)
        if target_planet is not None and total_send <= target_planet.ships:
            if trace is not None:
                for intent, _, send in staged:
                    trace.append(
                        f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                        f" DROPPED insufficient send (coop collective)"
                        f" (send={send}, group_total={total_send}, target_ships={target_planet.ships})"
                    )
            continue
        for intent, move, send in staged:
            moves.append(move)
            pending.record(intent.target_planet_id, send, intent.eta,
                           capture_attempt=intent.priority in ("expand", "attack"))
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" MOVE {send} (priority={intent.priority}, coop group={gid})"
                )
    return moves
