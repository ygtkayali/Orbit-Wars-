"""Turn allocator launches into the env's move format.

Move format the env expects: `[source_planet_id, angle, ships]`.

Responsibilities:
1. Resolve a launch angle via `aim_angle`. Orbiting targets need a ship
   buffer because faster (larger) fleets reach the target before its
   orbital position drifts past the aim cone.
2. Drop launches whose angle solver fails (no clear shot).
3. Enforce that a single source planet cannot send more ships than it
   actually has, even if multiple launches reference it.
"""

from __future__ import annotations

import math

from .geometry import aim_angle

ORBITAL_SHIP_BUFFER = 1.5


def launches_to_moves(launches, gs) -> list[list]:
    moves: list[list] = []
    committed: dict[int, int] = {}

    for L in launches:
        src = gs.planet_by_id.get(L.source_id)
        if src is None:
            continue

        available = max(0, int(src.ships) - committed.get(L.source_id, 0))
        if available <= 0:
            continue

        send = min(L.ships, available)

        is_orbital = (L.target_id in gs.orbiting_planet_ids
                      and gs.angular_velocity != 0.0)
        if is_orbital:
            buffered = min(available, int(math.ceil(send * ORBITAL_SHIP_BUFFER)))
            angle = aim_angle(
                src.x, src.y, src.radius, L.target_id,
                gs.planet_by_id, gs.orbiting_planet_ids,
                gs.angular_velocity, buffered,
            )
            if angle is not None:
                send = buffered
            else:
                angle = aim_angle(
                    src.x, src.y, src.radius, L.target_id,
                    gs.planet_by_id, gs.orbiting_planet_ids,
                    gs.angular_velocity, send,
                )
        else:
            angle = aim_angle(
                src.x, src.y, src.radius, L.target_id,
                gs.planet_by_id, gs.orbiting_planet_ids,
                gs.angular_velocity, send,
            )

        if angle is None or send <= 0:
            continue

        moves.append([L.source_id, angle, send])
        committed[L.source_id] = committed.get(L.source_id, 0) + send

    return moves
