import math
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


def threat_level(planet, enemy_fleets, planet_by_id):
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
        return 0.0
    projected_garrison = planet.ships + planet.production * earliest_eta
    return total_inbound - projected_garrison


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
OPENING_END = 40
MAX_SOURCE_CANDIDATES = 8
MAX_TARGET_INTENTS    = 8

# MIN_FLEET_ORBITING    = 20    # shelved: minimum-effective-launch-sizing
# MIN_FLEET_LONG_TRAVEL = 10
# LONG_TRAVEL_THRESHOLD = 15


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    priority:         str  # "expand" | "attack" | "reinforce"


@dataclass
class TargetOption:
    source_id: int
    target_id: int
    ships:     int
    score:     float
    priority:  str


def game_stage(turn):
    if turn < EARLY_END: return "early"
    if turn < MID_END:   return "mid"
    return "late"


def plan_assignments(gs):
    stage = game_stage(gs.turn)
    if stage == "early": return _assignments_early(gs)
    if stage == "mid":   return _assignments_mid(gs)
    return _assignments_late(gs)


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
    return max(1, future_strength + enemy_pressure - friendly_help + 1)


def _capture_option(target, src, available, friendly_inbound, enemy_inbound, planned_support, enemy_awareness):
    dist = distance(src.x, src.y, target.x, target.y)
    travel_turns = travel_time(available, dist)
    needed = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support, enemy_awareness)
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


def _target_score(target, src, ships_needed, travel_turns, gs, source_threat, enemy_awareness):
    owner_bonus      = 1.35 if target.owner == -1 else 1.0
    production_value = planet_value(target, gs.turns_remaining) * owner_bonus
    enemy_penalty    = enemy_awareness * max(0.0, source_threat.get(src.id, 0.0))
    risk_penalty     = _target_risk(target, src, ships_needed, travel_turns, gs, enemy_awareness)
    return production_value / (ships_needed + 1.0) / (travel_turns + 1.0) - enemy_penalty - risk_penalty


def _target_risk(target, src, ships_needed, travel_turns, gs, enemy_awareness):
    opening    = gs.turn < OPENING_END
    stationary = target.id not in gs.orbiting_planet_ids
    strongest_source = max((p.ships for p in gs.my_planets), default=src.ships)
    risk = 0.0

    if target.id in gs.orbiting_planet_ids:
        risk += 45.0 if opening else 18.0
    if target.owner != -1:
        risk += 18.0 + 14.0 * enemy_awareness
    if target.ships >= strongest_source:
        risk += 12.0
    if travel_turns > 12:
        risk += (travel_turns - 12) * (1.2 if opening else 0.4)
    if ships_needed > src.ships * 0.75:
        risk += 8.0 if opening else 3.0
    if opening and target.owner == -1 and stationary and target.ships < strongest_source:
        risk -= 30.0

    return risk


def select_target_intents(gs, targets, retention_floor, priority, enemy_awareness,
                          committed=None, targeted=None):
    committed = committed if committed is not None else {p.id: 0 for p in gs.my_planets}
    targeted  = targeted  if targeted  is not None else set()
    planned_support = {}
    intents, options = [], []
    target_ids = [t.id for t in targets]
    friendly_inbound = {
        tid: inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id)
        for tid in target_ids
    }
    enemy_inbound = {
        tid: inbound_enemy_ships(tid, gs.enemy_fleets, gs.planet_by_id)
        for tid in target_ids
    }
    source_threat = {
        src.id: threat_level(src, gs.enemy_fleets, gs.planet_by_id)
        for src in gs.my_planets
    }

    for target in targets:
        if target.id in targeted:
            continue
        candidates = sorted(
            gs.my_planets,
            key=lambda src: distance(src.x, src.y, target.x, target.y),
        )[:MAX_SOURCE_CANDIDATES]
        for src in candidates:
            available = src.ships - committed.get(src.id, 0) - retention_floor
            if available <= 0:
                continue
            option = _capture_option(
                target, src, available, friendly_inbound, enemy_inbound, planned_support, enemy_awareness,
            )
            if option is None:
                continue
            needed, travel_turns = option
            # if target.id in gs.orbiting_planet_ids:          # shelved: minimum-effective-launch-sizing
            #     needed = max(needed, MIN_FLEET_ORBITING)
            # elif travel_turns > LONG_TRAVEL_THRESHOLD:
            #     needed = max(needed, MIN_FLEET_LONG_TRAVEL)
            # if needed > available:
            #     continue
            score = _target_score(target, src, needed, travel_turns, gs, source_threat, enemy_awareness)
            options.append(TargetOption(src.id, target.id, needed, score, priority))

    for option in sorted(options, key=lambda o: o.score, reverse=True):
        if len(intents) >= MAX_TARGET_INTENTS:
            break
        if option.target_id in targeted:
            continue
        src = gs.planet_by_id.get(option.source_id)
        if src is None:
            continue
        available = src.ships - committed.get(src.id, 0) - retention_floor
        if available < option.ships:
            continue
        intents.append(Intent(option.source_id, option.target_id, option.ships, option.priority))
        committed[src.id] = committed.get(src.id, 0) + option.ships
        planned_support[option.target_id] = planned_support.get(option.target_id, 0) + option.ships
        targeted.add(option.target_id)

    return intents


def _assignments_early(gs):
    committed = {p.id: 0 for p in gs.my_planets}
    targets = gs.neutral_planets + gs.enemy_planets
    return select_target_intents(gs, targets, RETENTION_EARLY, "expand", 0.25, committed)


def _assignments_mid(gs):
    committed = {p.id: 0 for p in gs.my_planets}
    targeted, intents = set(), []

    for planet in gs.my_planets:
        tl      = threat_level(planet, gs.enemy_fleets, gs.planet_by_id)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id)
        net = tl - already
        if net <= 0: continue
        needed = int(net) + 1
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0: break
            available = src.ships - committed[src.id] - RETENTION_MID
            send = min(available, needed)
            if send <= 0: continue
            intents.append(Intent(src.id, planet.id, send, "reinforce"))
            committed[src.id] += send
            needed -= send

    targets = gs.enemy_planets + gs.neutral_planets
    intents.extend(select_target_intents(gs, targets, RETENTION_MID, "attack", 0.5, committed, targeted))
    return intents


def _assignments_late(gs):
    committed = {p.id: 0 for p in gs.my_planets}
    targeted, intents = set(), []

    for planet in gs.my_planets:
        tl      = threat_level(planet, gs.enemy_fleets, gs.planet_by_id)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id)
        net = tl - already
        if net <= 0: continue
        needed = int(net) + 1
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0: break
            available = src.ships - committed[src.id] - RETENTION_LATE
            send = min(available, needed)
            if send <= 0: continue
            intents.append(Intent(src.id, planet.id, send, "reinforce"))
            committed[src.id] += send
            needed -= send

    intents.extend(select_target_intents(gs, gs.enemy_planets, RETENTION_LATE, "attack", 1.0, committed, targeted))

    if gs.enemy_planets:
        for src in gs.my_planets:
            available = src.ships - committed[src.id] - RETENTION_LATE
            if available <= 0: continue
            others = [p for p in gs.my_planets if p.id != src.id]
            if not others: continue
            dest = min(
                others,
                key=lambda p: min(distance(p.x, p.y, e.x, e.y) for e in gs.enemy_planets),
            )
            dist = distance(src.x, src.y, dest.x, dest.y)
            t = travel_time(available, dist)
            if gs.turn + t >= 500: continue
            intents.append(Intent(src.id, dest.id, available, "reinforce"))
            committed[src.id] += available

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
        send = min(intent.num_ships, available)
        if send <= 0: continue
        moves.append([intent.from_planet_id, angle, send])
        already_committed[intent.from_planet_id] = already_committed.get(intent.from_planet_id, 0) + send
    return moves

# ── entry point ────────────────────────────────────────────────────────────────

def agent(obs):
    gs = GameState(obs)
    return intents_to_moves(plan_assignments(gs), gs)
