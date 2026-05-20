import math

from .analysis import _target_ledger, _target_ledger_grace_until
from .constants import STATIC_BUFFER_MULT_EARLY, STATIC_BUFFER_PROD_THRESHOLD
from .geometry import aim_angle
from .strategy import ActionType, Intent, _orbital_buffer_mult, game_stage


OFFENSIVE_ACTIONS = {
    ActionType.EXPAND_NEUTRAL,
    ActionType.STRIKE_ENEMY,
    ActionType.INTERDICT_SOURCE,
    ActionType.SNIPE_RESOURCE,
    ActionType.SNEAK_ATTACK,
}


def intents_to_moves(intents, gs, trace: list | None = None):
    if trace is None:
        trace = []

    attack_counts: dict[int, int] = {}
    for intent in intents:
        if intent.action_type in OFFENSIVE_ACTIONS:
            attack_counts[intent.target_planet_id] = attack_counts.get(intent.target_planet_id, 0) + 1
    group_targets = {tid for tid, n in attack_counts.items() if n > 1}

    moves, already_committed = [], {}
    stage = game_stage(gs)
    for intent in intents:
        src = gs.planet_by_id.get(intent.from_planet_id)
        if src is None:
            trace.append(f"[exec] #{intent.from_planet_id}→#{intent.target_planet_id}:"
                         f" DROPPED source planet gone")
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
                if angle is not None:
                    trace.append(f"[exec] #{src.id}→#{intent.target_planet_id}:"
                                 f" orbital buffer aim failed, fell back to planned {intent.num_ships}"
                                 f" (buffered={buffered})")
        else:
            if stage == "early":
                tp = gs.planet_by_id.get(intent.target_planet_id)
                if tp is not None and tp.production >= STATIC_BUFFER_PROD_THRESHOLD:
                    send_count = min(available, math.ceil(intent.num_ships * STATIC_BUFFER_MULT_EARLY))
            angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                              gs.planet_by_id, gs.orbiting_planet_ids,
                              gs.angular_velocity, send_count)

        if angle is None:
            trace.append(f"[exec] #{src.id}→#{intent.target_planet_id}:"
                         f" DROPPED aim_angle failed in execution"
                         f" (planned={intent.num_ships}, exec_send={send_count},"
                         f" action={intent.action_type})")
            continue

        send = int(min(send_count, available))
        if send <= 0:
            trace.append(f"[exec] #{src.id}→#{intent.target_planet_id}:"
                         f" DROPPED no ships left (available={available},"
                         f" planned={intent.num_ships}, prior_committed={already_committed.get(intent.from_planet_id, 0)})")
            continue

        if intent.action_type in OFFENSIVE_ACTIONS and intent.target_planet_id not in group_targets:
            target_planet = gs.planet_by_id.get(intent.target_planet_id)
            if target_planet is not None and send <= target_planet.ships:
                trace.append(f"[exec] #{src.id}→#{intent.target_planet_id}:"
                             f" DROPPED garrison check (send={send} <= garrison={target_planet.ships},"
                             f" planned={intent.num_ships})")
                continue

        moves.append([intent.from_planet_id, angle, send])
        already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
        _target_ledger[intent.target_planet_id] = _target_ledger.get(intent.target_planet_id, 0) + send
        _target_ledger_grace_until[intent.target_planet_id] = max(
            _target_ledger_grace_until.get(intent.target_planet_id, gs.turn),
            gs.turn + 1,
        )
        trace.append(f"[exec] #{src.id}→#{intent.target_planet_id}:"
                     f" MOVE {send} (action={intent.action_type})")

    return moves
