import math
from itertools import combinations

from ..constants import *
from ..geometry import crosses_sun, distance, intercept_travel_turns
from ..sources import source_reserve
from .capture import capture_need, race_adjusted_garrison


def _local_group_sources(target, gs, view, committed, retention_floor, retention_mult,
                         source_contexts=None):
    nearby = sorted(
        gs.my_planets,
        key=lambda p: distance(p.x, p.y, target.x, target.y),
    )[:LOCAL_STRIKE_CANDIDATES]
    strongest = sorted(
        gs.my_planets,
        key=lambda p: p.ships - committed.get(p.id, 0),
        reverse=True,
    )[:LOCAL_STRIKE_CANDIDATES]

    candidates = []
    for src in nearby + strongest:
        if any(existing.id == src.id for existing, _, _ in candidates):
            continue
        if crosses_sun(src.x, src.y, target.x, target.y):
            continue
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        reserve = source_reserve(src, retention_floor, retention_mult, gs, view, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            continue
        dist = distance(src.x, src.y, target.x, target.y)
        candidates.append((src, available, dist))
    return candidates


def local_strike_group(target, gs, view, committed, retention_floor, retention_mult,
                       friendly_inbound, enemy_inbound, planned_support, enemy_awareness,
                       max_group_size=LOCAL_STRIKE_GROUP_SIZE,
                       source_contexts=None):
    candidates = _local_group_sources(target, gs, view, committed, retention_floor, retention_mult,
                                      source_contexts)
    if len(candidates) < 2:
        return None

    for group_size in range(2, min(max_group_size, len(candidates)) + 1):
        valid = []
        for group in combinations(candidates, group_size):
            slowest_turns = max(
                intercept_travel_turns(max(1, int(available)), src.x, src.y, target.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
                for src, available, _ in group
            )
            adj = race_adjusted_garrison(target, slowest_turns, gs.enemy_fleets, gs.planet_by_id,
                                         gs.orbiting_planet_ids, gs.angular_velocity)
            needed = capture_need(target, slowest_turns, friendly_inbound, enemy_inbound,
                                  planned_support, enemy_awareness, adj)
            if needed <= 0:
                continue
            total_available = sum(available for _, available, _ in group)
            if total_available < needed:
                continue

            remaining = math.ceil(needed)
            allocation = []
            for src, available, _ in sorted(group, key=lambda item: (
                intercept_travel_turns(max(1, int(item[1])), item[0].x, item[0].y, target.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity),
                -item[1]
            )):
                send = min(math.ceil(available), remaining)
                if send <= 0:
                    continue
                allocation.append((src, send))
                remaining -= send
                if remaining <= 0:
                    break
            if remaining > 0 or len(allocation) < 2:
                continue

            arrival_times = [
                intercept_travel_turns(ships, src.x, src.y, target.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
                for src, ships in allocation
            ]
            actual_slowest = max(arrival_times)
            if target.owner != -1 and actual_slowest - min(arrival_times) > 1:
                continue  # enemy planet: garrison regrows between waves; wait for tighter window
            adj2 = race_adjusted_garrison(target, actual_slowest, gs.enemy_fleets, gs.planet_by_id,
                                          gs.orbiting_planet_ids, gs.angular_velocity)
            updated_need = capture_need(target, actual_slowest, friendly_inbound, enemy_inbound,
                                        planned_support, enemy_awareness, adj2)
            if sum(ships for _, ships in allocation) < updated_need:
                continue
            valid.append((actual_slowest, sum(ships for _, ships in allocation), allocation))

        if valid:
            valid.sort(key=lambda item: (item[0], item[1]))
            return valid[0][2]
    return None


def use_local_strike_group(target, gs, stage, posture=None):
    if stage == "early":
        if target.owner == -1 and target.production >= 2:
            return 2
        return 0
    if stage == "mid":
        if target.owner != -1 or target.production >= 3:
            return 3
        return 0
    if stage != "late":
        return 0
    if posture is not None and posture.mode in ("finish", "press"):
        return LOCAL_STRIKE_GROUP_SIZE
    return 3
