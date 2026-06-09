import math
from itertools import combinations

from ..constants import *
from ..geometry import crosses_sun, distance, intercept_travel_turns
from ..sources import source_reserve
from .capture import (
    capture_need, race_adjusted_garrison,
    _target_future_strength, _target_help, _target_enemy_pressure,
)


def _local_group_sources(target, gs, view, committed, source_contexts=None):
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
        reserve = source_reserve(src, gs, view, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            continue
        dist = distance(src.x, src.y, target.x, target.y)
        candidates.append((src, available, dist))
    return candidates


def _member_eta(src, ships, gs, target):
    return intercept_travel_turns(
        max(1, int(ships)), src.x, src.y, target.id,
        gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
    )


def _greedy_allocate(group, target_total, gs, target):
    """Allocate `target_total` ships across `group`, fastest-arriving source
    first. Mirrors the legacy solo-fill: each member sends as much as it can up
    to the remaining need, members below COOP_MIN_MEMBER_SEND are skipped.
    Returns the allocation (>= 2 members) or None if it can't be filled."""
    remaining = int(math.ceil(target_total))
    allocation = []
    for src, available, _ in sorted(
        group, key=lambda item: (_member_eta(item[0], item[1], gs, target), -item[1])
    ):
        send = min(int(math.ceil(available)), remaining)
        if send < COOP_MIN_MEMBER_SEND:
            continue
        allocation.append((src, send))
        remaining -= send
        if remaining <= 0:
            break
    if remaining > 0 or len(allocation) < 2:
        return None
    return allocation


def _staggered_capture_ok(target, allocation, gs, friendly_inbound,
                          enemy_inbound, planned_support, enemy_awareness):
    """Time-ordered capture check. Our member fleets arrive in ETA order against
    a garrison that, for owned targets, regenerates by production between
    arrivals — so a wave smaller than the standing garrison is spent without
    capturing instead of being credited as if it had combined with later waves.
    Neutral garrisons are static. Returns True if the sequence captures."""
    waves = sorted(
        (_member_eta(src, ships, gs, target), ships) for src, ships in allocation
    )
    first_eta = waves[0][0]
    adj = race_adjusted_garrison(target, first_eta, gs.enemy_fleets, gs.planet_by_id,
                                 gs.orbiting_planet_ids, gs.angular_velocity)
    if adj is not None:
        garrison = adj
    else:
        garrison = (_target_future_strength(target, first_eta)
                    + _target_enemy_pressure(target.id, enemy_inbound, enemy_awareness))
    # Help already in flight / planned this turn is credited at the first arrival,
    # mirroring capture_need; the new correction is staggering our own waves.
    garrison -= _target_help(target.id, friendly_inbound, planned_support)
    regen = target.production if target.owner != -1 else 0
    captured = garrison < 0
    if captured:
        garrison = -garrison
    prev = first_eta
    for eta, ships in waves:
        garrison += regen * (eta - prev)
        if captured:
            garrison += ships
        else:
            garrison -= ships
            if garrison < 0:
                captured = True
                garrison = -garrison
        prev = eta
    return captured


def _min_send_for_eta(src, available, deadline, gs, target):
    """Fewest ships (in [COOP_MIN_MEMBER_SEND, available]) that arrive by
    `deadline`. ETA is non-increasing in fleet size, so the smallest qualifying
    send is the slowest fleet that still lands on time. None if even the full
    available load arrives after the deadline."""
    avail = int(available)
    if avail < COOP_MIN_MEMBER_SEND:
        return None
    if _member_eta(src, avail, gs, target) > deadline:
        return None
    lo, hi = COOP_MIN_MEMBER_SEND, avail
    if _member_eta(src, lo, gs, target) <= deadline:
        return lo
    while lo < hi:
        mid = (lo + hi) // 2
        if _member_eta(src, mid, gs, target) <= deadline:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _max_send_within(src, available, floor_eta, gs, target):
    """Most ships (in [COOP_MIN_MEMBER_SEND, available]) that still arrive no
    earlier than `floor_eta` — the largest fleet that does not overshoot the
    near edge of the sync window. None if even the minimum send already arrives
    before `floor_eta` (the source is unavoidably too fast for this window)."""
    avail = int(available)
    if avail < COOP_MIN_MEMBER_SEND:
        return None
    if _member_eta(src, COOP_MIN_MEMBER_SEND, gs, target) < floor_eta:
        return None
    if _member_eta(src, avail, gs, target) >= floor_eta:
        return avail
    lo, hi = COOP_MIN_MEMBER_SEND, avail
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _member_eta(src, mid, gs, target) >= floor_eta:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _synchronized_allocation(group, needed, gs, target, tol):
    """Allocate `needed` ships across `group` so every member's fleet lands
    within `tol` turns of the others, loading distant sources heavier so their
    larger (hence faster) fleets keep pace. Returns (allocation, slowest_eta)
    or None when the members cannot be synchronized or cannot field `needed`
    ships inside the shared arrival window.

    Anchor T is the slowest arrival when each source flies fully loaded; no
    group can land before this. The sync window is [T, T + tol]: each member is
    given at least the fewest ships that arrive by T + tol and at most the ships
    that still arrive no earlier than T. A member with no feasible send in that
    range breaks synchronization, so the coop is dropped. Used in early stage
    only — staggered captures are fine elsewhere, but early expansion punishes
    waves that trickle in and get repelled one at a time."""
    floor = max(_member_eta(src, available, gs, target) for src, available, _ in group)
    deadline = floor + tol

    bounds = []
    for src, available, dist in group:
        smin = _min_send_for_eta(src, available, deadline, gs, target)
        smax = _max_send_within(src, available, floor, gs, target)
        if smin is None or smax is None or smin > smax:
            return None
        bounds.append((src, dist, smin, smax))

    if len(bounds) < 2 or sum(b[3] for b in bounds) < needed:
        return None  # cannot field enough synchronized force in the window

    alloc = {b[0].id: b[2] for b in bounds}
    deficit = needed - sum(b[2] for b in bounds)
    # Top up toward each member's max synced send, farthest source first: the
    # extra ships there also keep that distant member fast enough to stay in sync.
    for src, dist, smin, smax in sorted(bounds, key=lambda b: b[1], reverse=True):
        if deficit <= 0:
            break
        add = min(smax - alloc[src.id], deficit)
        if add <= 0:
            continue
        alloc[src.id] += add
        deficit -= add
    if deficit > 0:
        return None

    allocation = [(src, alloc[src.id]) for src, _, _, _ in bounds]
    arrivals = [_member_eta(src, ships, gs, target) for src, ships in allocation]
    if max(arrivals) - min(arrivals) > tol:
        return None
    return allocation, max(arrivals)


def local_strike_group(target, gs, view, committed,
                       friendly_inbound, enemy_inbound, planned_support, enemy_awareness,
                       max_group_size=LOCAL_STRIKE_GROUP_SIZE,
                       source_contexts=None, stage=None):
    candidates = _local_group_sources(target, gs, view, committed, source_contexts)
    if len(candidates) < 2:
        return None, 0

    for group_size in range(2, min(max_group_size, len(candidates)) + 1):
        valid = []
        for group in combinations(candidates, group_size):
            slowest_turns = max(
                _member_eta(src, available, gs, target) for src, available, _ in group
            )
            adj = race_adjusted_garrison(target, slowest_turns, gs.enemy_fleets, gs.planet_by_id,
                                         gs.orbiting_planet_ids, gs.angular_velocity)
            capture_needed = capture_need(target, slowest_turns, friendly_inbound, enemy_inbound,
                                          planned_support, enemy_awareness, adj)
            needed = capture_needed
            if capture_needed <= 0:
                continue
            total_available = sum(available for _, available, _ in group)
            if total_available < needed:
                continue

            # Synchronized strikes land member fleets in a shared [T, T+tol] window
            # so same-tick same-owner arrivals SUM in combat, instead of trickling in
            # and being ground down one wave at a time against a regenerating garrison.
            # COOP_SYNC_ALL_STAGES extends this from early-only to every stage, with a
            # staggered fallback so a feasible capture is never dropped just because it
            # cannot synchronize.
            sync_this_stage = COOP_SYNC_TOL > 0 and (COOP_SYNC_ALL_STAGES or stage == "early")
            allocation = None
            if sync_this_stage:
                synced = _synchronized_allocation(group, math.ceil(needed), gs, target,
                                                  COOP_SYNC_TOL)
                if (synced is not None
                        and _staggered_capture_ok(target, synced[0], gs, friendly_inbound,
                                                  enemy_inbound, planned_support, enemy_awareness)):
                    allocation = synced[0]
                elif not COOP_SYNC_ALL_STAGES:
                    # Legacy early-only behavior: drop the coop if it cannot synchronize.
                    continue
            if allocation is None:
                # Staggered path: the normal mid/late model, and the all-stages fallback.
                # Grow the allocation until the staggered arrival sequence actually
                # captures. For neutrals (regen=0) the first try at `needed` passes; for
                # regenerating owned targets the group must field extra ships to also eat
                # the production accrued between staggered waves, else drop.
                regen = max(1, int(target.production)) if target.owner != -1 else 1
                max_total = min(total_available,
                                math.ceil(needed) + regen * COOP_MAX_ETA + COOP_MIN_MEMBER_SEND)
                target_total = math.ceil(needed)
                while target_total <= max_total:
                    cand = _greedy_allocate(group, target_total, gs, target)
                    if cand is None:
                        target_total += regen
                        continue
                    if _staggered_capture_ok(target, cand, gs, friendly_inbound,
                                             enemy_inbound, planned_support, enemy_awareness):
                        allocation = cand
                        break
                    target_total = sum(s for _, s in cand) + regen
                if allocation is None:
                    continue

            actual_slowest = max(_member_eta(src, ships, gs, target) for src, ships in allocation)
            if actual_slowest > COOP_MAX_ETA:
                continue
            valid.append((actual_slowest, sum(ships for _, ships in allocation), allocation))

        if valid:
            valid.sort(key=lambda item: (item[0], item[1]))
            return valid[0][2], valid[0][0]
    return None, 0


def use_local_strike_group(target, gs, stage, posture=None):
    if stage == "early":
        if target.owner != -1 or target.production >= 2:
            return 3
        return 0
    if stage == "mid":
        if target.owner != -1 or target.production >= 3:
            return LOCAL_STRIKE_GROUP_SIZE
        return 0
    if stage != "late":
        return 0
    return LOCAL_STRIKE_GROUP_SIZE
