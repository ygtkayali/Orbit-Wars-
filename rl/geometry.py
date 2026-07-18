import math

import numpy as np

from .constants import *
from ._geomkernel import KERNEL, _DBL, _INT

class PosCache:
    """Turn-scoped predicted-position memo. Pass one (fresh per turn) to the
    geometry probes; `_cached_pos(None, ...)` keeps the un-memoized behaviour.

    Two levels of reuse, both *bit-identical* to `predicted_position`:

    - per-planet orbital invariants (`orb_r`, `base_theta`) are derived ONCE
      (the `hypot` + `atan2` that `orbit_position` otherwise repeats on every
      call), since a planet's orbit radius and base angle are fixed within a turn;
    - positions are memoized in a per-planet list indexed directly by integer
      phase, so repeated probes (the aim search hammers the same planets at the
      same phases) are an int-keyed list index, not a `(pid, phase)` tuple hash.

    Bit-identity: `theta = base_theta + av*phase` reuses the exact `atan2` result
    and the same `av*phase` product/order as `orbit_position`, and `orb_r` is the
    same `hypot`; comet and non-orbiting planets fall through to the identical
    `predict_comet_position` / static `(x, y)` paths. See
    tests/test_pos_cache_equivalence.py.
    """
    __slots__ = ("pos", "inv", "_c")

    def __init__(self):
        self.pos = {}         # pid -> list[(x, y) | None], list[phase] = position
        self.inv = {}         # pid -> (is_orbiting, x, y, orb_r, base_theta)
        self._c = None        # cached native-kernel arrays (built once per turn)

    def carrays(self, pbi, opi, av, cg, cpi):
        """Per-turn planet arrays for the native first_hit_turn kernel.

        Built once and reused across every probe in the turn. Orbital invariants
        use the same math.hypot/atan2 (libm) the kernel and Python path use, and
        comet rows are filled straight from predict_comet_position, so every value
        fed to C is bit-identical (comet-first, matching predicted_position).
        Returns (idx, n, px, py, pradius, is_orbiting, orb_r, base_theta,
        is_comet, comet_len, comet_x, comet_y, max_phase).
        """
        if self._c is None:
            ids = list(pbi)
            n = len(ids)
            idx = {pid: i for i, pid in enumerate(ids)}
            px = np.empty(n, np.float64)
            py = np.empty(n, np.float64)
            pr = np.empty(n, np.float64)
            iso = np.zeros(n, np.int32)
            orb = np.zeros(n, np.float64)
            bth = np.zeros(n, np.float64)
            isc = np.zeros(n, np.int32)
            clen = np.zeros(n, np.int32)
            comet_rows = {}                       # row i -> [(x, y), ...] future positions
            maxlen = 0
            for i, pid in enumerate(ids):
                p = pbi[pid]
                px[i] = p.x
                py[i] = p.y
                pr[i] = p.radius
                if cpi and pid in cpi:            # comet-first (predicted_position order)
                    isc[i] = 1
                    row = []
                    ph = 0
                    while True:                   # predict_comet_position -> None past path end
                        pos = predict_comet_position(pid, cg, ph)
                        if pos is None:
                            break
                        row.append(pos)
                        ph += 1
                    comet_rows[i] = row
                    clen[i] = len(row)
                    if len(row) > maxlen:
                        maxlen = len(row)
                elif pid in opi:
                    iso[i] = 1
                    ox, oy = p.x - SUN_X, p.y - SUN_Y
                    orb[i] = math.hypot(ox, oy)
                    bth[i] = math.atan2(oy, ox)
            max_phase = max(1, maxlen)            # stride (>=1 so an empty array still indexes)
            cx = np.zeros(n * max_phase, np.float64)
            cy = np.zeros(n * max_phase, np.float64)
            for i, row in comet_rows.items():
                base = i * max_phase
                for ph, (x, y) in enumerate(row):
                    cx[base + ph] = x
                    cy[base + ph] = y
            self._c = (idx, n, px, py, pr, iso, orb, bth, isc, clen, cx, cy, max_phase)
        return self._c

    def _invariant(self, pid, pbi, opi):
        rec = self.inv.get(pid)
        if rec is None:
            p = pbi[pid]
            if pid in opi:
                ox, oy = p.x - SUN_X, p.y - SUN_Y
                rec = (True, p.x, p.y, math.hypot(ox, oy), math.atan2(oy, ox))
            else:
                rec = (False, p.x, p.y, 0.0, 0.0)
            self.inv[pid] = rec
        return rec

    def position(self, pid, phase, pbi, opi, av, cg, cpi):
        lst = self.pos.get(pid)
        if lst is None:
            lst = []
            self.pos[pid] = lst
        if phase < len(lst):
            return lst[phase]
        # Extend contiguously from the current fill point to `phase`. Probes walk
        # phase upward, so this fills in order and every later lookup is an index.
        if cpi is not None and pid in cpi:
            while len(lst) <= phase:
                lst.append(predict_comet_position(pid, cg, len(lst)))
        else:
            is_orb, x, y, orb_r, base_theta = self._invariant(pid, pbi, opi)
            if is_orb:
                while len(lst) <= phase:
                    theta = base_theta + av * len(lst)
                    lst.append((SUN_X + orb_r * math.cos(theta),
                                SUN_Y + orb_r * math.sin(theta)))
            else:
                while len(lst) <= phase:
                    lst.append((x, y))
        return lst[phase]


def _cached_pos(cache, pid, phase, pbi, opi, av, cg, cpi):
    """Turn-scoped memo for predicted_position: (pid, phase) fully determines a
    planet's position within a turn. Returns values bit-identical to
    `predicted_position`; cache=None disables it (used by the equivalence test).
    Forward-refs to predicted_position / PosCache are resolved at call time."""
    if cache is None:
        return predicted_position(pid, pbi, opi, av, phase, cg, cpi)
    return cache.position(pid, phase, pbi, opi, av, cg, cpi)


def distance(ax, ay, bx, by) -> float:
    return math.hypot(bx - ax, by - ay)


def angle_to(from_x, from_y, to_x, to_y) -> float:
    return math.atan2(to_y - from_y, to_x - from_x)


def fleet_speed(num_ships: int) -> float:
    if num_ships <= 1:
        return 1.0
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (math.log(num_ships) / math.log(1000)) ** 1.5
    return min(speed, MAX_FLEET_SPEED)


def travel_time(num_ships: int, dist: float) -> int:
    return math.ceil(dist / fleet_speed(num_ships))


def intercept_travel_turns(num_ships, src_x, src_y, target_id,
                           planet_by_id, orbiting_planet_ids, angular_velocity,
                           n_iter=3) -> int:
    target = planet_by_id[target_id]
    dist = distance(src_x, src_y, target.x, target.y)
    t = travel_time(num_ships, dist)
    if target_id not in orbiting_planet_ids or angular_velocity == 0.0:
        return t
    for _ in range(n_iter):
        tx, ty = orbit_position(target_id, planet_by_id, orbiting_planet_ids, angular_velocity, t)
        t_new = travel_time(num_ships, distance(src_x, src_y, tx, ty))
        if t_new == t:
            break
        t = t_new
    return t


def orbit_position(planet_id, planet_by_id, orbiting_planet_ids, angular_velocity, turns_ahead):
    p = planet_by_id[planet_id]
    if planet_id not in orbiting_planet_ids:
        return (p.x, p.y)
    orb_r = math.hypot(p.x - SUN_X, p.y - SUN_Y)
    theta = math.atan2(p.y - SUN_Y, p.x - SUN_X) + angular_velocity * turns_ahead
    return (SUN_X + orb_r * math.cos(theta), SUN_Y + orb_r * math.sin(theta))


def predict_comet_position(planet_id, comets, turns):
    for group in comets or []:
        pids = group.get("planet_ids", [])
        if planet_id not in pids:
            continue
        idx = pids.index(planet_id)
        paths = group.get("paths", [])
        path_index = group.get("path_index", 0)
        if idx >= len(paths):
            return None
        path = paths[idx]
        future_idx = path_index + int(turns)
        if 0 <= future_idx < len(path):
            return path[future_idx][0], path[future_idx][1]
        return None
    return None


def comet_remaining_life(planet_id, comets):
    for group in comets or []:
        pids = group.get("planet_ids", [])
        if planet_id not in pids:
            continue
        idx = pids.index(planet_id)
        paths = group.get("paths", [])
        path_index = group.get("path_index", 0)
        if idx < len(paths):
            return max(0, len(paths[idx]) - path_index)
    return 0


def predicted_position(planet_id, planet_by_id, orbiting_planet_ids, angular_velocity,
                       turns_ahead, comet_groups=None, comet_planet_ids=None):
    if comet_planet_ids is not None and planet_id in comet_planet_ids:
        return predict_comet_position(planet_id, comet_groups, turns_ahead)
    return orbit_position(planet_id, planet_by_id, orbiting_planet_ids,
                          angular_velocity, turns_ahead)


def crosses_sun(from_x, from_y, to_x, to_y) -> bool:
    dx, dy = to_x - from_x, to_y - from_y
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return math.hypot(from_x - SUN_X, from_y - SUN_Y) < SUN_RADIUS
    t = max(0.0, min(1.0, ((SUN_X - from_x) * dx + (SUN_Y - from_y) * dy) / l2))
    return math.hypot(from_x + t * dx - SUN_X, from_y + t * dy - SUN_Y) < SUN_RADIUS


def swept_circle_hit(fleet_start, fleet_end, target_start, target_end, target_radius) -> bool:
    rel_x  = fleet_start[0] - target_start[0]
    rel_y  = fleet_start[1] - target_start[1]
    rel_dx = (fleet_end[0] - fleet_start[0]) - (target_end[0] - target_start[0])
    rel_dy = (fleet_end[1] - fleet_start[1]) - (target_end[1] - target_start[1])
    a = rel_dx * rel_dx + rel_dy * rel_dy
    b = 2.0 * (rel_x * rel_dx + rel_y * rel_dy)
    c = rel_x * rel_x + rel_y * rel_y - target_radius * target_radius
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    root = math.sqrt(disc)
    t_enter = (-b - root) / (2.0 * a)
    t_exit  = (-b + root) / (2.0 * a)
    return t_exit >= 0.0 and t_enter <= 1.0


def first_hit_turn(from_x, from_y, source_radius, target_id, planet_by_id,
                   orbiting_planet_ids, angular_velocity, num_ships, angle, max_turns,
                   comet_groups=None, comet_planet_ids=None, phase_offset=0,
                   pos_cache=None):
    # phase_offset shifts where planets are during the fleet's flight. On the
    # game's first tick (step 0) the engine advances orbits by `av * step = 0`,
    # so planets are frozen during a turn-0 launch tick and lag the fleet's
    # flight-step count by one orbital tick for the whole flight; pass
    # phase_offset=-1 then so the swept-hit check matches the engine.
    #
    # Native fast path: the whole turn x obstacle inner loop runs in C,
    # bit-identically (same libm; comet rows from predict_comet_position). Only
    # the cache-less path (tests, default-None callers) uses the Python loop.
    if KERNEL is not None and isinstance(pos_cache, PosCache):
        (idx, n, px, py, pr, iso, orb, bth, isc, clen, cx, cy,
         max_phase) = pos_cache.carrays(planet_by_id, orbiting_planet_ids,
                                        angular_velocity, comet_groups, comet_planet_ids)
        ti = idx.get(target_id)
        if ti is not None:
            r = KERNEL(from_x, from_y, source_radius, ti, n,
                       px.ctypes.data_as(_DBL), py.ctypes.data_as(_DBL),
                       pr.ctypes.data_as(_DBL), iso.ctypes.data_as(_INT),
                       orb.ctypes.data_as(_DBL), bth.ctypes.data_as(_DBL),
                       isc.ctypes.data_as(_INT), clen.ctypes.data_as(_INT),
                       cx.ctypes.data_as(_DBL), cy.ctypes.data_as(_DBL), max_phase,
                       angular_velocity, fleet_speed(num_ships), angle,
                       max_turns, phase_offset,
                       SUN_X, SUN_Y, SUN_RADIUS, LAUNCH_CLEARANCE)
            return r if r > 0 else None

    target = planet_by_id[target_id]
    speed = fleet_speed(num_ships)
    dx = math.cos(angle)
    dy = math.sin(angle)
    fx = from_x + dx * (source_radius + LAUNCH_CLEARANCE)
    fy = from_y + dy * (source_radius + LAUNCH_CLEARANCE)
    obstacle_ids = [pid for pid in planet_by_id if pid != target_id]
    for turn in range(1, max_turns + 1):
        ph_start = max(0, turn - 1 + phase_offset)
        ph_end   = max(0, turn + phase_offset)
        old_fleet = (fx, fy)
        fx += dx * speed
        fy += dy * speed
        new_fleet = (fx, fy)
        target_start = _cached_pos(pos_cache, target_id, ph_start, planet_by_id,
                                   orbiting_planet_ids, angular_velocity,
                                   comet_groups, comet_planet_ids)
        target_end = _cached_pos(pos_cache, target_id, ph_end, planet_by_id,
                                 orbiting_planet_ids, angular_velocity,
                                 comet_groups, comet_planet_ids)
        if target_start is None or target_end is None:
            return None
        if swept_circle_hit(old_fleet, new_fleet, target_start, target_end, target.radius):
            return turn
        if crosses_sun(old_fleet[0], old_fleet[1], new_fleet[0], new_fleet[1]):
            return None
        for pid in obstacle_ids:
            obs = planet_by_id[pid]
            obs_start = _cached_pos(pos_cache, pid, ph_start, planet_by_id,
                                    orbiting_planet_ids, angular_velocity,
                                    comet_groups, comet_planet_ids)
            obs_end = _cached_pos(pos_cache, pid, ph_end, planet_by_id,
                                  orbiting_planet_ids, angular_velocity,
                                  comet_groups, comet_planet_ids)
            if obs_start is None or obs_end is None:
                continue
            if swept_circle_hit(old_fleet, new_fleet, obs_start, obs_end, obs.radius):
                return None
    return None


def _candidate_angles(base_angle, from_x, from_y, tx, ty, target_radius,
                      allow_offsets=False):
    yield base_angle
    if not allow_offsets:
        return
    dist = distance(from_x, from_y, tx, ty)
    if dist <= target_radius:
        return
    max_offset = max(0.0, math.asin(min(0.95, target_radius / dist)) * 0.9)
    if max_offset <= 0.0:
        return
    for frac in (0.35, 0.65, 0.9):
        offset = max_offset * frac
        yield base_angle + offset
        yield base_angle - offset


def _valid_aim_angle(from_x, from_y, source_radius, target_id, planet_by_id,
                     orbiting_planet_ids, angular_velocity, num_ships, tx, ty,
                     max_turns, comet_groups=None, comet_planet_ids=None,
                     phase_offset=0, pos_cache=None):
    base_angle = angle_to(from_x, from_y, tx, ty)
    target = planet_by_id[target_id]
    for angle in _candidate_angles(
        base_angle, from_x, from_y, tx, ty, target.radius,
        allow_offsets=bool(comet_groups),
    ):
        if first_hit_turn(
            from_x, from_y, source_radius, target_id, planet_by_id,
            orbiting_planet_ids, angular_velocity, num_ships, angle, max_turns,
            comet_groups, comet_planet_ids, phase_offset, pos_cache,
        ) is not None:
            return angle
    return None


def aim_angle(from_x, from_y, source_radius, target_id, planet_by_id,
              orbiting_planet_ids, angular_velocity, num_ships,
              comet_groups=None, comet_planet_ids=None, turn=None, pos_cache=None):
    # On the game's first tick (turn 0) the engine freezes orbits during the
    # launch tick, so a turn-0 fleet finds each orbiting planet one tick behind
    # the lockstep assumption. Lag the predicted lead point and the swept-hit
    # check by one phase to match the engine and avoid over-leading.
    phase_offset = -1 if turn == 0 else 0

    def lead_phase(t):
        return max(0, t + phase_offset)

    target = planet_by_id[target_id]
    speed = fleet_speed(num_ships)
    launch_offset = source_radius + LAUNCH_CLEARANCE
    initial_dist = max(0.0, distance(from_x, from_y, target.x, target.y) - launch_offset - target.radius)
    t = max(1, math.ceil(initial_dist / speed))
    checked_turns = set()
    for _ in range(AIM_ITERATIONS):
        checked_turns.add(t)
        target_pos = _cached_pos(pos_cache, target_id, lead_phase(t), planet_by_id,
                                 orbiting_planet_ids, angular_velocity,
                                 comet_groups, comet_planet_ids)
        if target_pos is None:
            return None
        tx, ty = target_pos
        angle = _valid_aim_angle(
            from_x, from_y, source_radius, target_id, planet_by_id,
            orbiting_planet_ids, angular_velocity, num_ships, tx, ty, t + 2,
            comet_groups, comet_planet_ids, phase_offset, pos_cache,
        )
        if angle is not None:
            return angle
        t_new = max(1, math.ceil(
            max(0.0, distance(from_x, from_y, tx, ty) - launch_offset - target.radius) / speed
        ))
        if t_new == t:
            break
        t = t_new

    window = AIM_TURN_WINDOW * 3 if target_id in orbiting_planet_ids else AIM_TURN_WINDOW
    start = max(1, t - window)
    stop  = t + window + 1
    for turn_idx in range(start, stop):
        if turn_idx in checked_turns:
            continue
        target_pos = _cached_pos(pos_cache, target_id, lead_phase(turn_idx), planet_by_id,
                                 orbiting_planet_ids, angular_velocity,
                                 comet_groups, comet_planet_ids)
        if target_pos is None:
            continue
        tx, ty = target_pos
        angle = _valid_aim_angle(
            from_x, from_y, source_radius, target_id, planet_by_id,
            orbiting_planet_ids, angular_velocity, num_ships, tx, ty, turn_idx + 2,
            comet_groups, comet_planet_ids, phase_offset, pos_cache,
        )
        if angle is not None:
            return angle

    return None
