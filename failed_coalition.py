import math
from itertools import combinations
from dataclasses import dataclass

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet, CENTER, ROTATION_RADIUS_LIMIT

# ── geometry ───────────────────────────────────────────────────────────────────

SUN_X = CENTER
SUN_Y = CENTER
SUN_RADIUS = 10.0
MAX_FLEET_SPEED = 6.0
TOTAL_TURNS = 500
LAUNCH_CLEARANCE = 0.1
AIM_ITERATIONS = 10
AIM_TURN_WINDOW = 6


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


def orbit_position(planet_id, planet_by_id, orbiting_planet_ids, angular_velocity, turns_ahead):
    p = planet_by_id[planet_id]
    if planet_id not in orbiting_planet_ids:
        return (p.x, p.y)
    orb_r = math.hypot(p.x - SUN_X, p.y - SUN_Y)
    theta = math.atan2(p.y - SUN_Y, p.x - SUN_X) + angular_velocity * turns_ahead
    return (SUN_X + orb_r * math.cos(theta), SUN_Y + orb_r * math.sin(theta))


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
                   orbiting_planet_ids, angular_velocity, num_ships, angle, max_turns):
    target = planet_by_id[target_id]
    speed = fleet_speed(num_ships)
    dx = math.cos(angle)
    dy = math.sin(angle)
    fx = from_x + dx * (source_radius + LAUNCH_CLEARANCE)
    fy = from_y + dy * (source_radius + LAUNCH_CLEARANCE)
    for turn in range(1, max_turns + 1):
        old_fleet = (fx, fy)
        fx += dx * speed
        fy += dy * speed
        new_fleet = (fx, fy)
        target_start = orbit_position(target_id, planet_by_id, orbiting_planet_ids, angular_velocity, turn - 1)
        target_end   = orbit_position(target_id, planet_by_id, orbiting_planet_ids, angular_velocity, turn)
        if swept_circle_hit(old_fleet, new_fleet, target_start, target_end, target.radius):
            return turn
        if crosses_sun(old_fleet[0], old_fleet[1], new_fleet[0], new_fleet[1]):
            return None
    return None


def aim_angle(from_x, from_y, source_radius, target_id, planet_by_id,
              orbiting_planet_ids, angular_velocity, num_ships):
    target = planet_by_id[target_id]
    speed = fleet_speed(num_ships)
    launch_offset = source_radius + LAUNCH_CLEARANCE
    initial_dist = max(0.0, distance(from_x, from_y, target.x, target.y) - launch_offset - target.radius)
    t = max(1, math.ceil(initial_dist / speed))
    checked_turns = set()
    for _ in range(AIM_ITERATIONS):
        checked_turns.add(t)
        tx, ty = orbit_position(target_id, planet_by_id, orbiting_planet_ids, angular_velocity, t)
        angle = angle_to(from_x, from_y, tx, ty)
        if first_hit_turn(from_x, from_y, source_radius, target_id, planet_by_id,
                          orbiting_planet_ids, angular_velocity, num_ships, angle, t + 2) is not None:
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
    for turn in range(start, stop):
        if turn in checked_turns:
            continue
        tx, ty = orbit_position(target_id, planet_by_id, orbiting_planet_ids, angular_velocity, turn)
        angle = angle_to(from_x, from_y, tx, ty)
        if first_hit_turn(from_x, from_y, source_radius, target_id, planet_by_id,
                          orbiting_planet_ids, angular_velocity, num_ships, angle, turn + 2) is not None:
            return angle

    return None

# ── state ──────────────────────────────────────────────────────────────────────

class GameState:
    def __init__(self, obs):
        get = obs.get if isinstance(obs, dict) else lambda f, d=None: getattr(obs, f, d)

        self.player           = get("player", 0)
        self.turn             = get("step", 0)
        self.angular_velocity = get("angular_velocity", 0.0)
        self.comet_planet_ids = set(get("comet_planet_ids", []))

        self.initial_planets      = [Planet(*p) for p in get("initial_planets", [])]
        self.initial_planet_by_id = {p.id: p for p in self.initial_planets}

        self.planets      = [Planet(*p) for p in get("planets", [])]
        self.fleets       = [Fleet(*f)  for f in get("fleets",  [])]
        self.planet_by_id = {p.id: p for p in self.planets}

        self.orbiting_planet_ids = {
            p.id for p in self.initial_planets
            if math.hypot(p.x - SUN_X, p.y - SUN_Y) + p.radius < ROTATION_RADIUS_LIMIT
        }

        self.my_planets      = [p for p in self.planets if p.owner == self.player           and p.id not in self.comet_planet_ids]
        self.enemy_planets   = [p for p in self.planets if p.owner not in (self.player, -1) and p.id not in self.comet_planet_ids]
        self.neutral_planets = [p for p in self.planets if p.owner == -1                    and p.id not in self.comet_planet_ids]
        self.comets          = [p for p in self.planets if p.id in self.comet_planet_ids]

        self.my_fleets    = [f for f in self.fleets if f.owner == self.player]
        self.enemy_fleets = [f for f in self.fleets if f.owner != self.player]

        self.turns_remaining = TOTAL_TURNS - self.turn

# ── analysis ───────────────────────────────────────────────────────────────────

def effective_garrison(planet, travel_turns):
    return planet.ships + planet.production * travel_turns


def threat_info(planet, enemy_fleets, planet_by_id):
    total_inbound = 0
    earliest_eta  = float("inf")
    for fleet in enemy_fleets:
        dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
        to_tx, to_ty = planet.x - fleet.x, planet.y - fleet.y
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < planet.radius:
            eta = math.ceil(math.hypot(to_tx, to_ty) / fleet_speed(fleet.ships))
            earliest_eta = min(earliest_eta, eta)
            total_inbound += fleet.ships
    if total_inbound == 0:
        return 0.0, float("inf")
    projected_garrison = planet.ships + planet.production * earliest_eta
    return total_inbound - projected_garrison, earliest_eta


def threat_level(planet, enemy_fleets, planet_by_id):
    tl, _ = threat_info(planet, enemy_fleets, planet_by_id)
    return tl


PROD_VALUE_EXP = 1.5


def planet_value(planet, turns_remaining):
    return planet.production ** PROD_VALUE_EXP * turns_remaining


def surplus_ships(planet, retention_floor):
    return max(0, planet.ships - retention_floor)


def _inbound_ships(planet_id, fleets, planet_by_id):
    target = planet_by_id.get(planet_id)
    if target is None:
        return 0
    total = 0
    for fleet in fleets:
        dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
        to_tx, to_ty = target.x - fleet.x, target.y - fleet.y
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < target.radius:
            dist = math.hypot(to_tx, to_ty)
            if dist / fleet_speed(fleet.ships) > MAX_INBOUND_ETA:
                continue
            total += fleet.ships
    return total


def inbound_friendly_ships(planet_id, my_fleets, planet_by_id):
    return _inbound_ships(planet_id, my_fleets, planet_by_id)


def inbound_enemy_ships(planet_id, enemy_fleets, planet_by_id):
    return _inbound_ships(planet_id, enemy_fleets, planet_by_id)

# ── strategy ───────────────────────────────────────────────────────────────────

RETENTION_EARLY = 0
RETENTION_MID   = 20
RETENTION_LATE  = 30
EARLY_END   = 100
MID_END     = 350
OPENING_END           = 40
MAX_TARGET_INTENTS    = 4
MAX_INBOUND_ETA       = 80
RETENTION_PROD_FACTOR = 2
HOLD_HALFLIFE         = 35.0
ORBIT_PENALTY_OPENING = 0.5
ORBIT_PENALTY         = 0.75
MAX_SIEGE_RANGE       = 180
MAX_COALITION_SIZE    = 5
MAX_COALITION_CANDIDATES = 10
COALITION_HIGH_PROD_TARGET = 3
COALITION_FINISH_PLANETS   = 3
COALITION_LARGE_GARRISON   = 120
EARLY_WAIT_MAX_TURNS       = 8
EARLY_WAIT_ALT_SCORE_RATIO = 0.6
OVERSHOOT_FACTOR      = 3


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    priority:         str  # "expand" | "attack" | "reinforce"


def _my_prod_ratio(gs):
    total_prod = sum(p.production for p in gs.planets if p.id not in gs.comet_planet_ids)
    return sum(p.production for p in gs.my_planets) / max(1, total_prod)


def game_stage(gs):
    total_planets = [p for p in gs.planets if p.id not in gs.comet_planet_ids]
    owned_ratio   = len(gs.my_planets) / max(1, len(total_planets))
    my_prod_ratio = _my_prod_ratio(gs)
    if gs.turn >= MID_END or owned_ratio >= 0.60 or my_prod_ratio >= 0.55:
        return "late"
    if gs.turn < EARLY_END and owned_ratio < 0.35:
        return "early"
    return "mid"


def combat_posture(gs):
    ratio = _my_prod_ratio(gs)
    if ratio > 0.60:
        return 6, 0.7, False  # max_intents, retention_mult, enemy_only
    if ratio < 0.35:
        return 2, 1.5, True
    return MAX_TARGET_INTENTS, 1.0, False


def plan_assignments(gs):
    posture = combat_posture(gs)
    stage   = game_stage(gs)
    if stage == "early": return _assignments_early(gs)
    if stage == "mid":   return _assignments_mid(gs, posture)
    return _assignments_late(gs, posture)


def _target_future_strength(target, travel_turns):
    if target.owner == -1:
        return target.ships
    return effective_garrison(target, travel_turns)


def _target_help(target_id, friendly_inbound, planned_support):
    return friendly_inbound.get(target_id, 0) + planned_support.get(target_id, 0)


def _target_enemy_pressure(target_id, enemy_inbound, enemy_awareness):
    if enemy_awareness <= 0.0:
        return 0
    return int(enemy_inbound.get(target_id, 0) * enemy_awareness)


def _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support, enemy_awareness):
    future_strength = _target_future_strength(target, travel_turns)
    friendly_help   = _target_help(target.id, friendly_inbound, planned_support)
    enemy_pressure  = _target_enemy_pressure(target.id, enemy_inbound, enemy_awareness)
    return max(0, future_strength + enemy_pressure - friendly_help + 1)


def _capture_option(target, src, available, friendly_inbound, enemy_inbound, planned_support, enemy_awareness):
    dist = distance(src.x, src.y, target.x, target.y)
    travel_turns = travel_time(available, dist)
    needed = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support, enemy_awareness)
    if needed == 0:
        return None
    for _ in range(8):
        if needed > available:
            return None
        travel_turns = travel_time(needed, dist)
        updated = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support, enemy_awareness)
        if updated == needed:
            break
        needed = updated
    if needed > available:
        return None
    return needed, travel_turns


def score_target_early(target, gs):
    if gs.my_planets:
        min_dist = min(distance(p.x, p.y, target.x, target.y) for p in gs.my_planets)
    else:
        min_dist = 100.0
    approx_travel     = max(1, math.ceil(min_dist / MAX_FLEET_SPEED))
    useful_turns      = max(0, gs.turns_remaining - approx_travel)
    distance_discount = math.exp(-approx_travel / HOLD_HALFLIFE)
    owner_factor      = 1.0 if target.owner == -1 else 0.65
    enemy_pressure    = inbound_enemy_ships(target.id, gs.enemy_fleets, gs.planet_by_id)
    pressure_factor   = 1.0 / (1.0 + 0.05 * enemy_pressure)
    gross = target.production ** PROD_VALUE_EXP * useful_turns * distance_discount * owner_factor * pressure_factor
    score = gross / (target.ships + 1)
    if target.id in gs.orbiting_planet_ids:
        score *= ORBIT_PENALTY_OPENING
    return score


def score_target_mid(target, gs):
    if gs.my_planets:
        min_dist = min(distance(p.x, p.y, target.x, target.y) for p in gs.my_planets)
    else:
        min_dist = 100.0
    approx_travel     = max(1, math.ceil(min_dist / MAX_FLEET_SPEED))
    useful_turns      = max(0, gs.turns_remaining - approx_travel)
    distance_discount = math.exp(-approx_travel / HOLD_HALFLIFE)
    owner_factor      = 1.0 if target.owner == -1 else 0.65
    enemy_pressure    = inbound_enemy_ships(target.id, gs.enemy_fleets, gs.planet_by_id)
    pressure_factor   = 1.0 / (1.0 + 0.05 * enemy_pressure)
    gross = target.production * useful_turns * distance_discount * owner_factor * pressure_factor
    nearby          = sorted(gs.my_planets, key=lambda p: distance(p.x, p.y, target.x, target.y))[:3]
    coalition_ships = sum(p.ships for p in nearby)
    garrison_cost   = target.ships + 1
    coalition_factor = 1.2 if coalition_ships >= garrison_cost else 1.0
    net = gross - garrison_cost
    if net <= 0:
        return -1e9
    score = net * coalition_factor
    if target.id in gs.orbiting_planet_ids:
        score *= ORBIT_PENALTY
    return score


def score_target_late(target, gs):
    if gs.my_planets:
        min_dist = min(distance(p.x, p.y, target.x, target.y) for p in gs.my_planets)
    else:
        min_dist = 100.0
    approx_travel     = max(1, math.ceil(min_dist / MAX_FLEET_SPEED))
    useful_turns      = max(0, gs.turns_remaining - approx_travel)
    if useful_turns <= 0:
        return -1e9
    distance_discount = math.exp(-approx_travel / HOLD_HALFLIFE)
    owner_factor      = 1.0 if target.owner == -1 else 0.65
    enemy_pressure    = inbound_enemy_ships(target.id, gs.enemy_fleets, gs.planet_by_id)
    pressure_factor   = 1.0 / (1.0 + 0.05 * enemy_pressure)
    gross = target.production * useful_turns * distance_discount * owner_factor * pressure_factor
    nearby          = sorted(gs.my_planets, key=lambda p: distance(p.x, p.y, target.x, target.y))[:5]
    coalition_ships = sum(p.ships for p in nearby)
    garrison_cost   = target.ships + 1
    coalition_factor = 1.5 if coalition_ships >= garrison_cost else 0.8
    net = gross - garrison_cost
    if net <= 0:
        return -1e9
    score = net * coalition_factor
    if target.id in gs.orbiting_planet_ids:
        score *= ORBIT_PENALTY
    return score


def _viable_donors(target, gs, committed, retention_floor, retention_mult):
    donors = []
    for planet in gs.my_planets:
        dist = distance(planet.x, planet.y, target.x, target.y)
        if dist > MAX_SIEGE_RANGE:
            continue
        if crosses_sun(planet.x, planet.y, target.x, target.y):
            continue
        tl, _ = threat_info(planet, gs.enemy_fleets, gs.planet_by_id)
        covered_threat = max(0.0, tl - inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id))
        reserve = max(retention_floor * min(retention_mult, 1.0), planet.production * RETENTION_PROD_FACTOR) + covered_threat
        surplus = planet.ships - committed.get(planet.id, 0) - reserve
        if surplus <= 0:
            continue
        t_turns = travel_time(max(1, int(surplus)), dist)
        donors.append((planet, surplus, t_turns))
    donors.sort(key=lambda x: x[2])
    return donors


def _build_coalition(target, donors, friendly_inbound, enemy_inbound, planned_support, enemy_awareness):
    candidate_pool = []
    for donor in (
        sorted(donors, key=lambda d: (d[2], -d[1]))[:MAX_COALITION_CANDIDATES]
        + sorted(donors, key=lambda d: (-d[1], d[2]))[:MAX_COALITION_CANDIDATES]
    ):
        if all(existing[0].id != donor[0].id for existing in candidate_pool):
            candidate_pool.append(donor)
    if len(candidate_pool) < 2:
        return None

    for group_size in range(2, min(MAX_COALITION_SIZE, len(candidate_pool)) + 1):
        valid_groups = []
        for group in combinations(candidate_pool, group_size):
            total_surplus = sum(surplus for _, surplus, _ in group)
            slowest_turns = max(t_turns for _, _, t_turns in group)
            needed = _capture_need(target, slowest_turns, friendly_inbound, enemy_inbound,
                                   planned_support, enemy_awareness)
            if needed <= 0 or total_surplus < needed:
                continue

            allocation = []
            remaining = math.ceil(needed)
            for planet, surplus, _ in sorted(group, key=lambda d: (-d[1], d[2])):
                send = min(math.ceil(surplus), remaining)
                if send <= 0:
                    continue
                allocation.append((planet, send))
                remaining -= send
                if remaining <= 0:
                    break
            if remaining > 0:
                continue
            if len(allocation) < 2:
                continue

            actual_slowest = max(
                travel_time(ships, distance(planet.x, planet.y, target.x, target.y))
                for planet, ships in allocation
            )
            updated_need = _capture_need(target, actual_slowest, friendly_inbound, enemy_inbound,
                                         planned_support, enemy_awareness)
            if sum(ships for _, ships in allocation) < updated_need:
                continue
            valid_groups.append((actual_slowest, -total_surplus, allocation))

        if valid_groups:
            valid_groups.sort(key=lambda item: (item[0], item[1]))
            return valid_groups[0][2]
    return None


def _coalition_worth_attempt(target, gs, stage, enemy_inbound):
    if stage == "early":
        return False
    if target.owner == -1:
        return target.production >= COALITION_HIGH_PROD_TARGET and enemy_inbound.get(target.id, 0) == 0
    if stage == "late":
        return len(gs.enemy_planets) <= COALITION_FINISH_PLANETS or target.ships >= COALITION_LARGE_GARRISON
    if stage == "mid":
        return len(gs.enemy_planets) <= COALITION_FINISH_PLANETS and target.production >= COALITION_HIGH_PROD_TARGET
    return False


def _single_source_option(target, gs, committed, retention_floor, retention_mult,
                          friendly_inbound, enemy_inbound, planned_support,
                          enemy_awareness, wait_turns=0):
    for src in sorted(gs.my_planets, key=lambda p: distance(p.x, p.y, target.x, target.y)):
        available = (
            src.ships
            + src.production * wait_turns
            - committed.get(src.id, 0)
            - retention_floor * min(retention_mult, 1.0)
        )
        if available <= 0:
            continue
        option = _capture_option(target, src, available,
                                 friendly_inbound, enemy_inbound, planned_support, enemy_awareness)
        if option is not None:
            needed, _ = option
            return src, needed
    return None


def _should_wait_for_early_target(gs, ranked, committed, retention_floor, retention_mult,
                                  friendly_inbound, enemy_inbound, planned_support,
                                  enemy_awareness):
    high_value_targets = [
        target for target in ranked
        if target.owner == -1
        and target.production >= COALITION_HIGH_PROD_TARGET
        and enemy_inbound.get(target.id, 0) == 0
    ]
    if not high_value_targets:
        return False

    wait_target = high_value_targets[0]
    wait_score = score_target_early(wait_target, gs)
    if _single_source_option(wait_target, gs, committed, retention_floor, retention_mult,
                             friendly_inbound, enemy_inbound, planned_support,
                             enemy_awareness) is not None:
        return False

    wait_possible = any(
        _single_source_option(wait_target, gs, committed, retention_floor, retention_mult,
                              friendly_inbound, enemy_inbound, planned_support,
                              enemy_awareness, wait_turns=turns) is not None
        for turns in range(1, EARLY_WAIT_MAX_TURNS + 1)
    )
    if not wait_possible:
        return False

    for target in ranked:
        if target.id == wait_target.id:
            continue
        if score_target_early(target, gs) < wait_score * EARLY_WAIT_ALT_SCORE_RATIO:
            continue
        if _single_source_option(target, gs, committed, retention_floor, retention_mult,
                                 friendly_inbound, enemy_inbound, planned_support,
                                 enemy_awareness) is not None:
            return False
    return True


def select_targets(gs, targets, retention_floor, priority, enemy_awareness,
                   committed=None, targeted=None, max_intents=MAX_TARGET_INTENTS, retention_mult=1.0):
    committed        = committed if committed is not None else {p.id: 0 for p in gs.my_planets}
    targeted         = targeted  if targeted  is not None else set()
    planned_support  = {}
    target_ids       = [t.id for t in targets]
    friendly_inbound = {tid: inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id) for tid in target_ids}
    enemy_inbound    = {tid: inbound_enemy_ships(tid, gs.enemy_fleets, gs.planet_by_id) for tid in target_ids}
    stage            = game_stage(gs)
    score_fn         = {"early": score_target_early, "mid": score_target_mid,
                        "late": score_target_late}[stage]
    ranked = sorted(
        [t for t in targets if t.id not in targeted],
        key=lambda t: score_fn(t, gs),
        reverse=True,
    )
    if stage == "early" and _should_wait_for_early_target(
        gs, ranked, committed, retention_floor, retention_mult,
        friendly_inbound, enemy_inbound, planned_support, enemy_awareness
    ):
        return []

    intents          = []
    targets_acquired = 0
    for target in ranked:
        if targets_acquired >= max_intents:
            break
        if target.id in targeted:
            continue

        coalition = None

        # fast path: single source (old behaviour — all planets, no threat filter)
        option = _single_source_option(target, gs, committed, retention_floor, retention_mult,
                                       friendly_inbound, enemy_inbound, planned_support,
                                       enemy_awareness)
        if option is not None:
            src, needed = option
            coalition = [(src, needed)]

        # fallback: multi-source coalition; donor threat only reduces available surplus
        if coalition is None and _coalition_worth_attempt(target, gs, stage, enemy_inbound):
            donors = _viable_donors(target, gs, committed, retention_floor, retention_mult)
            if len(donors) > 1:
                coalition = _build_coalition(target, donors,
                                             friendly_inbound, enemy_inbound, planned_support, enemy_awareness)

        if coalition is None:
            continue

        for planet, ships in coalition:
            intents.append(Intent(planet.id, target.id, ships, priority))
            committed[planet.id] = committed.get(planet.id, 0) + ships
        planned_support[target.id] = planned_support.get(target.id, 0) + sum(s for _, s in coalition)
        targeted.add(target.id)
        targets_acquired += 1

    return intents


def _assignments_early(gs):
    committed = {p.id: 0 for p in gs.my_planets}
    targets = gs.neutral_planets + gs.enemy_planets
    return select_targets(gs, targets, RETENTION_EARLY, "expand", 0.25, committed)


def _assignments_mid(gs, posture):
    max_intents, retention_mult, enemy_only = posture
    committed = {p.id: 0 for p in gs.my_planets}
    targeted, intents = set(), []

    for planet in gs.my_planets:
        tl, enemy_eta = threat_info(planet, gs.enemy_fleets, gs.planet_by_id)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id)
        net = tl - already
        if net <= 0: continue
        needed = int(net) + 1
        if planet.production == 0 or needed > planet.production * gs.turns_remaining:
            continue
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0: break
            available = src.ships - committed[src.id] - max(RETENTION_MID * retention_mult, src.production * RETENTION_PROD_FACTOR)
            send = min(available, needed)
            if send <= 0: continue
            dist = distance(src.x, src.y, planet.x, planet.y)
            if travel_time(send, dist) > enemy_eta:
                break
            intents.append(Intent(src.id, planet.id, send, "reinforce"))
            committed[src.id] += send
            needed -= send

    targets = gs.enemy_planets if enemy_only else gs.enemy_planets + gs.neutral_planets
    intents.extend(select_targets(gs, targets, RETENTION_MID, "attack", 0.5, committed, targeted, max_intents=max_intents, retention_mult=retention_mult))
    return intents


def _assignments_late(gs, posture):
    max_intents, retention_mult, _enemy_only = posture
    committed = {p.id: 0 for p in gs.my_planets}
    targeted, intents = set(), []

    for planet in gs.my_planets:
        tl, enemy_eta = threat_info(planet, gs.enemy_fleets, gs.planet_by_id)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id)
        net = tl - already
        if net <= 0: continue
        needed = int(net) + 1
        if planet.production == 0 or needed > planet.production * gs.turns_remaining:
            continue
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0: break
            available = src.ships - committed[src.id] - max(RETENTION_LATE * retention_mult, src.production * RETENTION_PROD_FACTOR)
            send = min(available, needed)
            if send <= 0: continue
            dist = distance(src.x, src.y, planet.x, planet.y)
            if travel_time(send, dist) > enemy_eta:
                break
            intents.append(Intent(src.id, planet.id, send, "reinforce"))
            committed[src.id] += send
            needed -= send

    intents.extend(select_targets(gs, gs.enemy_planets, RETENTION_LATE, "attack", 1.0, committed, targeted, max_intents=max_intents, retention_mult=retention_mult))

    return intents

# ── execution ──────────────────────────────────────────────────────────────────

def intents_to_moves(intents, gs):
    moves, already_committed = [], {}
    for intent in intents:
        src = gs.planet_by_id.get(intent.from_planet_id)
        if src is None: continue
        angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                          gs.planet_by_id, gs.orbiting_planet_ids,
                          gs.angular_velocity, intent.num_ships)
        if angle is None: continue
        available = max(0, src.ships - already_committed.get(intent.from_planet_id, 0))
        send = available if available >= intent.num_ships * OVERSHOOT_FACTOR else min(intent.num_ships, available)
        if send <= 0: continue
        moves.append([intent.from_planet_id, angle, send])
        already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
    return moves

# ── entry point ────────────────────────────────────────────────────────────────

def agent(obs):
    gs = GameState(obs)
    return intents_to_moves(plan_assignments(gs), gs)
