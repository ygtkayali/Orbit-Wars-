import math
import sys
from dataclasses import dataclass

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet, CENTER, ROTATION_RADIUS_LIMIT

# ── tracing ───────────────────────────────────────────────────────────────────
DEBUG_TRACE = True

# ── cross-turn target reservation ledger ──────────────────────────────────────
_target_ledger: dict[int, int] = {}  # target_planet_id → ships committed in previous turns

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
    obstacle_ids = [pid for pid in planet_by_id if pid != target_id]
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
        for pid in obstacle_ids:
            obs = planet_by_id[pid]
            obs_start = orbit_position(pid, planet_by_id, orbiting_planet_ids, angular_velocity, turn - 1)
            obs_end   = orbit_position(pid, planet_by_id, orbiting_planet_ids, angular_velocity, turn)
            if swept_circle_hit(old_fleet, new_fleet, obs_start, obs_end, obs.radius):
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


def _gather_threat_waves(planet, enemy_fleets, planet_by_id,
                         orbiting_planet_ids=None, angular_velocity=0.0):
    is_orbiting = (orbiting_planet_ids is not None
                   and planet.id in orbiting_planet_ids
                   and angular_velocity != 0.0)
    waves = []
    for fleet in enemy_fleets:
        dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
        to_tx, to_ty = planet.x - fleet.x, planet.y - fleet.y
        fleet_eta = None
        if is_orbiting:
            orb_r = math.hypot(planet.x - SUN_X, planet.y - SUN_Y)
            ex, ey = fleet.x - SUN_X, fleet.y - SUN_Y
            b    = 2.0 * (ex * dx + ey * dy)
            c    = ex * ex + ey * ey - orb_r * orb_r
            disc = b * b - 4.0 * c
            if disc < 0.0:
                continue
            root  = math.sqrt(disc)
            t_near = (-b - root) * 0.5
            t_far  = (-b + root) * 0.5
            t_int  = t_far if t_near < 0.0 else t_near
            if t_int <= 0.0:
                continue
            eta_f  = t_int / fleet_speed(fleet.ships)
            theta  = math.atan2(planet.y - SUN_Y, planet.x - SUN_X) + angular_velocity * eta_f
            to_tx  = SUN_X + orb_r * math.cos(theta) - fleet.x
            to_ty  = SUN_Y + orb_r * math.sin(theta) - fleet.y
            fleet_eta = math.ceil(eta_f)
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < planet.radius:
            if fleet_eta is None:
                fleet_eta = math.ceil(math.hypot(to_tx, to_ty) / fleet_speed(fleet.ships))
            waves.append((fleet_eta, fleet.ships))
    waves.sort()
    return waves


def threat_info(planet, enemy_fleets, planet_by_id,
                orbiting_planet_ids=None, angular_velocity=0.0):
    waves = _gather_threat_waves(planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    if not waves:
        return 0.0, float("inf")
    garrison = float(planet.ships)
    prev_tick = 0
    for eta, ships in waves:
        garrison += planet.production * (eta - prev_tick)
        garrison -= ships
        if garrison < 0:
            return -garrison, eta
        prev_tick = eta
    return 0.0, float("inf")


def _required_garrison(planet, enemy_fleets, planet_by_id,
                        orbiting_planet_ids=None, angular_velocity=0.0):
    """Minimum ships needed NOW so the planet survives all incoming enemy waves."""
    waves = _gather_threat_waves(planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    if not waves:
        return 0.0
    required = 0.0
    cum_enemy = 0.0
    for eta, ships in waves:
        cum_enemy += ships
        # garrison G survives this prefix if: G + production*eta >= cum_enemy + 1
        needed = max(0.0, cum_enemy - planet.production * eta + 1)
        required = max(required, needed)
    return required


def threat_level(planet, enemy_fleets, planet_by_id,
                 orbiting_planet_ids=None, angular_velocity=0.0):
    tl, _ = threat_info(planet, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    return tl


PROD_VALUE_EXP       = 1.2
EARLY_PROD_VALUE_EXP = 1.4


def planet_value(planet, turns_remaining):
    return planet.production ** PROD_VALUE_EXP * turns_remaining


def surplus_ships(planet, retention_floor):
    return max(0, planet.ships - retention_floor)


def _inbound_ships(planet_id, fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return sum(
        ships for _, ships in _inbound_waves(
            planet_id, fleets, planet_by_id, orbiting_planet_ids, angular_velocity
        )
    )


def _inbound_waves(planet_id, fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    target = planet_by_id.get(planet_id)
    if target is None:
        return []
    is_orbiting = (orbiting_planet_ids is not None
                   and planet_id in orbiting_planet_ids
                   and angular_velocity != 0.0)
    waves = []
    for fleet in fleets:
        dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
        to_tx, to_ty = target.x - fleet.x, target.y - fleet.y
        if is_orbiting:
            # The fleet was aimed at the planet's future position, not its current
            # one.  Use the distance along the fleet's ray to the planet's orbital
            # circle (quadratic ray-circle intersection) as the ETA, then project
            # the planet forward by that many turns.
            orb_r = math.hypot(target.x - SUN_X, target.y - SUN_Y)
            ex, ey = fleet.x - SUN_X, fleet.y - SUN_Y
            b    = 2.0 * (ex * dx + ey * dy)
            c    = ex * ex + ey * ey - orb_r * orb_r
            disc = b * b - 4.0 * c          # a = dx²+dy² = 1
            if disc < 0.0:
                continue                    # ray misses the orbit entirely
            root = math.sqrt(disc)
            t_near = (-b - root) * 0.5
            t_far  = (-b + root) * 0.5
            if t_near < 0.0:
                if t_far <= 0.0:
                    continue                # orbit entirely behind the fleet
                # fleet inside orbital shell — use current planet position
            else:
                if t_near <= 0.0:
                    continue
                eta   = t_near / fleet_speed(fleet.ships)
                theta = math.atan2(target.y - SUN_Y, target.x - SUN_X) + angular_velocity * eta
                to_tx = SUN_X + orb_r * math.cos(theta) - fleet.x
                to_ty = SUN_Y + orb_r * math.sin(theta) - fleet.y
        if to_tx * dx + to_ty * dy <= 0:
            continue
        if abs(to_tx * dy - to_ty * dx) < target.radius:
            dist = math.hypot(to_tx, to_ty)
            if dist / fleet_speed(fleet.ships) > MAX_INBOUND_ETA:
                continue
            waves.append((math.ceil(dist / fleet_speed(fleet.ships)), fleet.ships))
    return waves


def inbound_friendly_ships(planet_id, my_fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return _inbound_ships(planet_id, my_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)


def inbound_enemy_ships(planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids=None, angular_velocity=0.0):
    return _inbound_ships(planet_id, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)


def inbound_friendly_ships_near_eta(planet_id, my_fleets, planet_by_id, arrival_eta,
                                    orbiting_planet_ids=None, angular_velocity=0.0,
                                    window=1):
    return sum(
        ships for eta, ships in _inbound_waves(
            planet_id, my_fleets, planet_by_id, orbiting_planet_ids, angular_velocity
        )
        if abs(eta - arrival_eta) <= window
    )


def _refresh_target_ledger(gs):
    for tid in list(_target_ledger):
        planet = gs.planet_by_id.get(tid)
        if planet is None or planet.owner == gs.player:
            del _target_ledger[tid]
            continue
        if inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id,
                                  gs.orbiting_planet_ids, gs.angular_velocity) == 0:
            del _target_ledger[tid]

# ── strategy ───────────────────────────────────────────────────────────────────

RETENTION_EARLY = 0
RETENTION_MID   = 20
RETENTION_LATE  = 30
EARLY_END   = 100
MID_END     = 350
OPENING_SAFE_END      = 8    # turns where enemy cannot plausibly threaten home
OPENING_END           = 40
MAX_INBOUND_ETA       = 80
RETENTION_PROD_FACTOR_SAFE    = 0.0  # turns 0–OPENING_SAFE_END: zero production floor
RETENTION_PROD_FACTOR_OPENING = 1.7  # turns OPENING_SAFE_END–OPENING_END: reduced floor
RETENTION_PROD_FACTOR         = 2    # turns OPENING_END+: normal floor
HOLD_HALFLIFE         = 35.0
HOLD_HALFLIFE_EARLY   = 20.0
STATIC_BUFFER_MULT_EARLY      = 2.0  # extra ships sent to static high-prod planets in early
STATIC_BUFFER_PROD_THRESHOLD  = 3    # minimum production to qualify for static buffer
FINISH_ADVANTAGE_SCORE = 0.68
PRESS_ADVANTAGE_SCORE  = 0.55
DEFEND_ADVANTAGE_SCORE = 0.42
FINISH_PROD_SHARE      = 0.58
FINISH_SHIP_SHARE      = 0.52
FINISH_AVAILABLE_RATIO = 0.75
DEFENSIVE_THREAT_COUNT = 2
DEFENSIVE_HARD_THREAT_COUNT = 3
DEFENSIVE_ENEMY_FLEET_RATIO  = 1.25
TARGET_CHECK_LIMIT        = 3
COUNTER_ATTACK_RADIUS     = 20.0  # fleet within this distance of an enemy planet likely just launched
COUNTER_ATTACK_FACTOR     = 1.3   # score multiplier for recently-depleted enemy planets
ORBITAL_BUFFER_MULT_EARLY = 2.5   # ships multiplier for orbiting targets in early game
ORBITAL_BUFFER_MULT_MID   = 2.2
ORBITAL_BUFFER_MULT_LATE  = 1.8
ORBITAL_BUFFER_AV_REF     = 0.025  # reference angular velocity for scaling (rad/turn)
SECURITY_HALFLIFE          = 30.0
EXPOSED_SECURITY_THRESHOLD = 0.60
ROLE_BIAS_CLOSE_RADIUS = 55.0
ROLE_BIAS_FRONT_DEFENDER_CLOSE_MAX = 6.0
ROLE_BIAS_FRONT_DEFENDER_CLOSE_FRAC = 0.06
ROLE_BIAS_SUPPORT_CLOSE_RADIUS = 30.0
ROLE_BIAS_SUPPORT_CLOSE_MAX = 1.0
ROLE_BIAS_SUPPORT_CLOSE_FRAC = 0.01
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_RADIUS = 28.0
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_MAX = 3.0
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_FRAC = 0.035
ROLE_BIAS_EXPANDER_NEUTRAL_RADIUS = 65.0
ROLE_BIAS_EXPANDER_NEUTRAL_MAX = 5.0
ROLE_BIAS_EXPANDER_NEUTRAL_FRAC = 0.05
ROLE_BIAS_EXPANDER_PROD_BONUS = 0.25
STAGING_MAX_SUPPORTERS = 3
STAGING_EARLY_WINDOW = 6
STAGING_MID_WINDOW = 10
STAGING_LATE_WINDOW = 12
STAGING_EARLY_NEUTRAL_MAX_DEFICIT = 20


class SourceRole:
    LOCAL_DEFENDER = "local_defender"
    FRONT_DEFENDER = "front_defender"
    SUPPORT = "support"
    EXPANDER = "expander"
    FRONT_ATTACKER = "front_attacker"
    BALANCED = "balanced"


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    priority:         str  # "expand" | "attack" | "reinforce"


@dataclass
class NeedSignal:
    target_id:    int
    anchor_id:    int
    ships_needed: int
    deficit:      int
    target_score: float
    expiry_turn:  int
    priority:     str  # "expand" | "attack"


@dataclass
class Posture:
    mode: str
    retention_mult: float
    enemy_only: bool
    prod_share: float
    ship_share: float
    available_ratio: float
    advantage: float


@dataclass
class SourceContext:
    planet_id: int
    role: str
    allowed_priorities: tuple
    reserve_mult: float
    is_orbiting: bool
    is_threatened: bool
    is_exposed: bool
    is_critical: bool
    security: float
    net_threat: float
    reason: str


def _my_prod_ratio(gs):
    total_prod = sum(p.production for p in gs.planets if p.id not in gs.comet_planet_ids)
    return sum(p.production for p in gs.my_planets) / max(1, total_prod)


def _prod_share_vs_enemy(gs):
    my_prod = sum(p.production for p in gs.my_planets)
    enemy_prod = sum(p.production for p in gs.enemy_planets)
    return my_prod / max(1, my_prod + enemy_prod)


def _ship_total(planets, fleets):
    return sum(p.ships for p in planets) + sum(f.ships for f in fleets)


def _available_attack_ships(gs, retention_floor=RETENTION_LATE, retention_mult=1.0):
    total = 0.0
    for planet in gs.my_planets:
        reserve = _source_reserve(planet, retention_floor, retention_mult, gs)
        total += max(0.0, planet.ships - reserve)
    return total


def advantage_metrics(gs):
    my_total = _ship_total(gs.my_planets, gs.my_fleets)
    enemy_total = _ship_total(gs.enemy_planets, gs.enemy_fleets)
    prod_share = _prod_share_vs_enemy(gs)
    ship_share = my_total / max(1, my_total + enemy_total)
    total_planets = len(gs.my_planets) + len(gs.enemy_planets)
    planet_share = len(gs.my_planets) / max(1, total_planets)
    available_ratio = _available_attack_ships(gs) / max(1, enemy_total)
    available_score = min(1.0, available_ratio / 1.5)
    advantage = (
        0.40 * prod_share
        + 0.25 * ship_share
        + 0.20 * available_score
        + 0.15 * planet_share
    )
    return prod_share, ship_share, available_ratio, advantage


def game_stage(gs):
    total_planets = [p for p in gs.planets if p.id not in gs.comet_planet_ids]
    owned_ratio   = len(gs.my_planets) / max(1, len(total_planets))
    prod_share    = _prod_share_vs_enemy(gs)
    if gs.turn >= MID_END or owned_ratio >= 0.60 or prod_share >= 0.60:
        return "late"
    if gs.turn < EARLY_END and owned_ratio < 0.35:
        return "early"
    return "mid"


def combat_posture(gs):
    prod_share, ship_share, available_ratio, advantage = advantage_metrics(gs)
    winning = prod_share >= FINISH_PROD_SHARE and (
        ship_share >= FINISH_SHIP_SHARE or available_ratio >= FINISH_AVAILABLE_RATIO
    )
    if winning or advantage >= FINISH_ADVANTAGE_SCORE:
        return Posture("finish", 0.45, True,  prod_share, ship_share, available_ratio, advantage)
    if advantage >= PRESS_ADVANTAGE_SCORE:
        return Posture("press",  0.7,  False, prod_share, ship_share, available_ratio, advantage)
    if advantage <= DEFEND_ADVANTAGE_SCORE:
        return Posture("defend", 1.5,  True,  prod_share, ship_share, available_ratio, advantage)
    return Posture("balanced",   1.0,  False, prod_share, ship_share, available_ratio, advantage)


def _security_at(x, y, gs):
    ally_w = sum(
        (p.production + 0.05 * p.ships) * math.exp(-distance(p.x, p.y, x, y) / SECURITY_HALFLIFE)
        for p in gs.my_planets
    )
    enemy_w = sum(
        (p.production + 0.05 * p.ships) * math.exp(-distance(p.x, p.y, x, y) / SECURITY_HALFLIFE)
        for p in gs.enemy_planets
    )
    enemy_w += sum(
        0.05 * f.ships * math.exp(-distance(f.x, f.y, x, y) / SECURITY_HALFLIFE)
        for f in gs.enemy_fleets
    )
    total = ally_w + enemy_w
    return ally_w / total if total > 1e-9 else 0.5


def _classify_source(src, gs, stage, posture, any_exposed_orbiting):
    tl, _ = threat_info(src, gs.enemy_fleets, gs.planet_by_id,
                        gs.orbiting_planet_ids, gs.angular_velocity)
    already = inbound_friendly_ships(src.id, gs.my_fleets, gs.planet_by_id,
                                     gs.orbiting_planet_ids, gs.angular_velocity)
    net_threat = max(0.0, tl - already)
    is_orbiting = src.id in gs.orbiting_planet_ids
    security = _security_at(src.x, src.y, gs)
    is_exposed = is_orbiting and security < EXPOSED_SECURITY_THRESHOLD
    is_threatened = net_threat > 0

    is_critical = False
    if is_threatened:
        req = _required_garrison(src, gs.enemy_fleets, gs.planet_by_id,
                                 gs.orbiting_planet_ids, gs.angular_velocity)
        is_critical = req > (src.ships + already)

    if is_threatened:
        role = SourceRole.FRONT_DEFENDER if is_orbiting else SourceRole.LOCAL_DEFENDER
        if is_critical:
            return SourceContext(src.id, role, (), 1.25,
                                 is_orbiting, True, is_exposed, True, security, net_threat,
                                 f"critical net_threat={net_threat:.0f} req>{src.ships}+{already}")
        return SourceContext(src.id, role, ("attack", "expand", "reinforce"), 1.10,
                             is_orbiting, True, is_exposed, False, security, net_threat,
                             f"threatened net={net_threat:.0f} survivable")
    if is_exposed:
        return SourceContext(src.id, SourceRole.FRONT_DEFENDER,
                             ("expand", "attack", "reinforce"), 1.15,
                             True, False, True, False, security, 0.0,
                             f"orbiting exposed security={security:.2f}")
    if (not is_orbiting) and any_exposed_orbiting and posture.mode not in ("finish", "press"):
        return SourceContext(src.id, SourceRole.SUPPORT,
                             ("reinforce", "expand", "attack"), 1.05,
                             False, False, False, False, security, 0.0,
                             "safe back source near exposed orbiting front")
    if stage == "early":
        return SourceContext(src.id, SourceRole.EXPANDER,
                             ("expand", "attack"), 1.0,
                             is_orbiting, False, False, False, security, 0.0,
                             "early expansion")
    if posture.mode in ("finish", "press"):
        role = SourceRole.FRONT_ATTACKER if is_orbiting else SourceRole.BALANCED
        return SourceContext(src.id, role, ("attack", "expand"), 1.0,
                             is_orbiting, False, False, False, security, 0.0,
                             f"posture={posture.mode}")
    return SourceContext(src.id, SourceRole.BALANCED,
                         ("attack", "expand", "reinforce"), 1.0,
                         is_orbiting, False, False, False, security, 0.0,
                         "default")


def _build_source_contexts(gs, stage, posture):
    any_exposed_orbiting = any(
        (p.id in gs.orbiting_planet_ids)
        and _security_at(p.x, p.y, gs) < EXPOSED_SECURITY_THRESHOLD
        for p in gs.my_planets
    )
    return {
        p.id: _classify_source(p, gs, stage, posture, any_exposed_orbiting)
        for p in gs.my_planets
    }


def _role_target_score(raw_score, src_ctx, target, src):
    if raw_score <= 0 or src_ctx is None:
        return raw_score, ""
    if src_ctx.role == SourceRole.SUPPORT:
        d = distance(src.x, src.y, target.x, target.y)
        if d >= ROLE_BIAS_SUPPORT_CLOSE_RADIUS:
            return raw_score, ""
        nudge = min(ROLE_BIAS_SUPPORT_CLOSE_MAX,
                    raw_score * ROLE_BIAS_SUPPORT_CLOSE_FRAC)
        return raw_score + nudge, f" support raw={raw_score:.1f} +{nudge:.1f}"
    if src_ctx.role == SourceRole.LOCAL_DEFENDER:
        d = distance(src.x, src.y, target.x, target.y)
        if d >= ROLE_BIAS_LOCAL_DEFENDER_CLOSE_RADIUS:
            return raw_score, ""
        nudge = min(ROLE_BIAS_LOCAL_DEFENDER_CLOSE_MAX,
                    raw_score * ROLE_BIAS_LOCAL_DEFENDER_CLOSE_FRAC)
        return raw_score + nudge, f" local raw={raw_score:.1f} +{nudge:.1f}"
    if src_ctx.role == SourceRole.EXPANDER and target.owner == -1:
        d = distance(src.x, src.y, target.x, target.y)
        if d >= ROLE_BIAS_EXPANDER_NEUTRAL_RADIUS:
            return raw_score, ""
        nudge = min(
            ROLE_BIAS_EXPANDER_NEUTRAL_MAX,
            raw_score * ROLE_BIAS_EXPANDER_NEUTRAL_FRAC
            + target.production * ROLE_BIAS_EXPANDER_PROD_BONUS,
        )
        return raw_score + nudge, f" exp raw={raw_score:.1f} +{nudge:.1f}"
    if src_ctx.role != SourceRole.FRONT_DEFENDER or not src_ctx.is_exposed:
        return raw_score, ""
    d = distance(src.x, src.y, target.x, target.y)
    if d >= ROLE_BIAS_CLOSE_RADIUS:
        return raw_score, ""
    nudge = min(ROLE_BIAS_FRONT_DEFENDER_CLOSE_MAX,
                raw_score * ROLE_BIAS_FRONT_DEFENDER_CLOSE_FRAC)
    return raw_score + nudge, f" front raw={raw_score:.1f} +{nudge:.1f}"


def _trace_sources(source_contexts, trace):
    for ctx in sorted(source_contexts.values(), key=lambda c: c.planet_id):
        trace.append(
            f"  [source] #{ctx.planet_id}: role={ctx.role}"
            f" allowed={','.join(ctx.allowed_priorities) or '-'}"
            f" reserve_mult={ctx.reserve_mult:.1f}"
            f" security={ctx.security:.2f}"
            f" orbiting={ctx.is_orbiting} exposed={ctx.is_exposed}"
            f" threatened={ctx.is_threatened} critical={ctx.is_critical}"
            f" ({ctx.reason})"
        )


def plan_assignments(gs, trace=None):
    posture = combat_posture(gs)
    stage   = game_stage(gs)
    source_contexts = _build_source_contexts(gs, stage, posture)
    if trace is not None:
        trace.append(
            f"[plan] turn={gs.turn} stage={stage} posture={posture.mode}"
            f" retention_mult={posture.retention_mult:.2f} enemy_only={posture.enemy_only}"
            f" advantage={posture.advantage:.2f} prod_share={posture.prod_share:.2f}"
            f" ship_share={posture.ship_share:.2f} available_ratio={posture.available_ratio:.2f}"
            f" my={len(gs.my_planets)}p enemy={len(gs.enemy_planets)}p"
            f" neutral={len(gs.neutral_planets)}p"
        )
        _trace_threats(gs, trace)
        _trace_sources(source_contexts, trace)
    if stage == "early": return _assignments_early(gs, trace, source_contexts)
    if stage == "mid":   return _assignments_mid(gs, posture, trace, source_contexts)
    return _assignments_late(gs, posture, trace, source_contexts)


def _trace_threats(gs, trace):
    any_threat = False
    for planet in gs.my_planets:
        tl, eta = threat_info(planet, gs.enemy_fleets, gs.planet_by_id,
                              gs.orbiting_planet_ids, gs.angular_velocity)
        if tl > 0:
            already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id,
                                             gs.orbiting_planet_ids, gs.angular_velocity)
            trace.append(
                f"  [threat] #{planet.id}(prod={planet.production}):"
                f" net={tl - already:.0f} eta={eta}"
            )
            any_threat = True
    if not any_threat:
        trace.append("  [threat] none")


def defensive_pressure(gs):
    threatened = 0
    for planet in gs.my_planets:
        tl, _ = threat_info(planet, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        if tl - already > 0:
            threatened += 1

    enemy_fleet_ships = sum(f.ships for f in gs.enemy_fleets)
    my_fleet_ships = sum(f.ships for f in gs.my_fleets)
    return threatened >= DEFENSIVE_HARD_THREAT_COUNT or (
        threatened >= DEFENSIVE_THREAT_COUNT
        and enemy_fleet_ships > my_fleet_ships * DEFENSIVE_ENEMY_FLEET_RATIO
    )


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


def _race_adjusted_garrison(target, our_travel_turns, enemy_fleets, planet_by_id,
                             orbiting_planet_ids, angular_velocity):
    """
    For neutral targets: simulate enemy fleet waves up to our arrival and return
    the garrison we will actually face. Returns None when no enemy fleet arrives
    before us (fall back to standard calculation).
    """
    if target.owner != -1:
        return None
    waves = _gather_threat_waves(target, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    if not waves or waves[0][0] >= our_travel_turns:
        return None
    garrison = float(target.ships)
    enemy_captured = False
    prev_turn = 0
    for eta, ships in waves:
        if eta >= our_travel_turns:
            break
        if enemy_captured:
            garrison += target.production * (eta - prev_turn)
        garrison -= ships
        if garrison < 0:
            enemy_captured = True
            garrison = -garrison
        prev_turn = eta
    if enemy_captured:
        garrison += target.production * (our_travel_turns - prev_turn)
    return max(0.0, garrison)


def _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                  enemy_awareness, adj_garrison=None):
    if adj_garrison is not None:
        future_strength = adj_garrison
        enemy_pressure  = 0  # baked into adj_garrison; skip to avoid double-counting
    else:
        future_strength = _target_future_strength(target, travel_turns)
        enemy_pressure  = _target_enemy_pressure(target.id, enemy_inbound, enemy_awareness)
    friendly_help = _target_help(target.id, friendly_inbound, planned_support)
    return max(0, future_strength + enemy_pressure - friendly_help + 1)


def _orbital_buffer_mult(stage, angular_velocity):
    base = {"early": ORBITAL_BUFFER_MULT_EARLY,
            "mid":   ORBITAL_BUFFER_MULT_MID}.get(stage, ORBITAL_BUFFER_MULT_LATE)
    av_scale = min(1.0, abs(angular_velocity) / ORBITAL_BUFFER_AV_REF)
    return 1.0 + (base - 1.0) * av_scale


def _capture_option(target, src, available, friendly_inbound, enemy_inbound, planned_support, enemy_awareness, gs):
    travel_turns = intercept_travel_turns(available, src.x, src.y, target.id,
                                          gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    adj = _race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                  gs.orbiting_planet_ids, gs.angular_velocity)
    needed = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                           enemy_awareness, adj)
    if needed == 0:
        return None
    for _ in range(8):
        if needed > available:
            return None
        travel_turns = intercept_travel_turns(needed, src.x, src.y, target.id,
                                              gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        adj = _race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                      gs.orbiting_planet_ids, gs.angular_velocity)
        updated = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                                enemy_awareness, adj)
        if updated == needed:
            break
        needed = updated
    if needed > available:
        return None
    return needed, travel_turns


def _capture_gap(target, src, available, friendly_inbound, enemy_inbound, planned_support, enemy_awareness, gs):
    travel_turns = intercept_travel_turns(max(1, int(available)), src.x, src.y, target.id,
                                          gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    needed = 0
    for _ in range(8):
        adj = _race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                      gs.orbiting_planet_ids, gs.angular_velocity)
        needed = _capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                               enemy_awareness, adj)
        if needed <= 0:
            return None
        updated_travel = intercept_travel_turns(max(1, int(math.ceil(needed))), src.x, src.y, target.id,
                                                gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        if updated_travel == travel_turns:
            break
        travel_turns = updated_travel
    return math.ceil(needed), travel_turns, max(0, math.ceil(needed - available))


def _source_reserve(src, retention_floor, retention_mult, gs, src_ctx=None):
    req = _required_garrison(src, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    already = inbound_friendly_ships(src.id, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    garrison_reserve = max(0.0, req - already)
    # Fallback: if threat-wave detection missed a fleet, raw inbound count is the safety net
    enemy_in = inbound_enemy_ships(src.id, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    garrison_reserve = max(garrison_reserve, max(0.0, enemy_in - already))
    if gs.turn < OPENING_SAFE_END:
        prod_factor = RETENTION_PROD_FACTOR_SAFE
    elif gs.turn < OPENING_END:
        prod_factor = RETENTION_PROD_FACTOR_OPENING
    else:
        prod_factor = RETENTION_PROD_FACTOR
    local_mult = src_ctx.reserve_mult if src_ctx is not None else 1.0
    base = max(
        retention_floor * min(retention_mult, 1.0) * local_mult,
        src.production * prod_factor * local_mult,
    )
    return max(base, garrison_reserve)


def _stage_window(stage, target):
    if stage == "early":
        return STAGING_EARLY_WINDOW
    if stage == "mid":
        return STAGING_MID_WINDOW
    return STAGING_LATE_WINDOW


def _should_stage_need(target, stage, posture, deficit, score):
    if score <= 0 or deficit <= 0:
        return False
    if target.owner == -1:
        if stage == "early":
            return target.production >= 3 and deficit <= STAGING_EARLY_NEUTRAL_MAX_DEFICIT
        return target.production >= 3
    if stage == "early":
        return False
    return posture is None or posture.mode != "defend"


def _stage_need_value(need, target):
    owner_bonus = 1.35 if target.owner != -1 else 1.0
    return (need.target_score * owner_bonus) / max(1, need.deficit)


def _support_staged_need(need, gs, committed, retention_floor, retention_mult,
                         source_contexts=None, trace=None):
    anchor = gs.planet_by_id.get(need.anchor_id)
    target = gs.planet_by_id.get(need.target_id)
    if anchor is None or target is None or anchor.owner != gs.player or target.owner == gs.player:
        return []

    remaining = need.deficit
    intents = []
    supporters = 0
    support_sources = sorted(
        [p for p in gs.my_planets if p.id != anchor.id],
        key=lambda p: distance(p.x, p.y, anchor.x, anchor.y),
    )

    for src in support_sources:
        if remaining <= 0 or supporters >= STAGING_MAX_SUPPORTERS:
            break
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        if src_ctx is not None and (src_ctx.is_critical or src_ctx.is_threatened):
            if trace is not None:
                trace.append(
                    f"  [stage #{need.target_id} via #{anchor.id}]: skip #{src.id}"
                    f" (role={src_ctx.role} threatened={src_ctx.is_threatened}"
                    f" critical={src_ctx.is_critical})"
                )
            continue
        if src_ctx is not None and not src_ctx.allowed_priorities:
            if trace is not None:
                trace.append(
                    f"  [stage #{need.target_id} via #{anchor.id}]: skip #{src.id}"
                    f" (role={src_ctx.role} no outgoing)"
                )
            continue
        reserve = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            if trace is not None:
                trace.append(
                    f"  [stage #{need.target_id} via #{anchor.id}]: skip #{src.id}"
                    f" (available={available:.0f})"
                )
            continue
        send = min(math.ceil(available), remaining)
        if send <= 0:
            continue
        eta = travel_time(send, distance(src.x, src.y, anchor.x, anchor.y))
        if gs.turn + eta > need.expiry_turn:
            if trace is not None:
                trace.append(
                    f"  [stage #{need.target_id} via #{anchor.id}]: skip #{src.id}"
                    f" (eta={eta} expiry={need.expiry_turn})"
                )
            continue
        intents.append(Intent(src.id, anchor.id, send, "reinforce"))
        committed[src.id] = committed.get(src.id, 0) + send
        remaining -= send
        supporters += 1
        if trace is not None:
            trace.append(
                f"  [stage #{need.target_id} via #{anchor.id}]: support #{src.id}->{anchor.id}"
                f" send={send} eta={eta} remaining={remaining}"
            )

    if trace is not None:
        if intents:
            trace.append(
                f"  [stage #{need.target_id} via #{anchor.id}]: staged"
                f" support={sum(i.num_ships for i in intents)} need={need.ships_needed}"
                f" deficit={need.deficit} expiry={need.expiry_turn}"
            )
        else:
            trace.append(
                f"  [stage #{need.target_id} via #{anchor.id}]: no support"
                f" (deficit={need.deficit} expiry={need.expiry_turn})"
            )
    return intents


def score_target(target, src, available, gs, stage):
    travel_turns  = intercept_travel_turns(available, src.x, src.y, target.id,
                                           gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    useful_turns  = max(0, gs.turns_remaining - travel_turns)
    if stage == "late" and useful_turns <= 0:
        return -1e9
    halflife      = HOLD_HALFLIFE_EARLY if stage == "early" else HOLD_HALFLIFE
    dist_discount = math.exp(-travel_turns / halflife)
    owner_factor  = 1.5 if target.owner != -1 else 1.0
    enemy_pressure  = inbound_enemy_ships(target.id, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    pressure_factor = 1.0 / (1.0 + 0.05 * enemy_pressure)
    recently_launched = (target.owner != -1 and any(
        distance(f.x, f.y, target.x, target.y) < COUNTER_ATTACK_RADIUS
        for f in gs.enemy_fleets
    ))
    counter_factor = COUNTER_ATTACK_FACTOR if recently_launched else 1.0
    garrison_cost = target.ships + 1 + (target.production * travel_turns if target.owner != -1 else 0)
    if stage == "early":
        gross = target.production ** EARLY_PROD_VALUE_EXP * useful_turns * dist_discount * owner_factor * pressure_factor * counter_factor
        score = gross / max(1, garrison_cost)
    else:
        gross = target.production ** PROD_VALUE_EXP * useful_turns * dist_discount * owner_factor * pressure_factor * counter_factor
        score = gross - garrison_cost
    return score


def _source_first_assignments(gs, target_pool, retention_floor, retention_mult, priority,
                               enemy_awareness, committed=None, targeted=None, posture=None,
                               trace=None, source_contexts=None):
    if committed is None:
        committed = {p.id: 0 for p in gs.my_planets}
    if targeted is None:
        targeted = set()

    stage       = game_stage(gs)
    finish_mode = posture is not None and posture.mode in ("finish", "press")

    if trace is not None:
        trace.append(
            f"[{priority}] pool={len(target_pool)}"
            f" ({sum(1 for t in target_pool if t.owner == -1)} neutral,"
            f" {sum(1 for t in target_pool if t.owner != -1)} enemy)"
            f" retention_floor={retention_floor} retention_mult={retention_mult:.2f}"
            f" enemy_awareness={enemy_awareness}"
        )

    target_ids = [t.id for t in target_pool]
    friendly_inbound = {
        tid: max(
            inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity),
            _target_ledger.get(tid, 0),
        )
        for tid in target_ids
    }
    enemy_inbound = {
        tid: inbound_enemy_ships(tid, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        for tid in target_ids
    }
    planned_support = {}
    intents = []
    need_candidates = []  # targets worth staging toward instead of group-attacking now
    seen_needs = set()

    sources = sorted(gs.my_planets,
                     key=lambda p: p.ships - committed.get(p.id, 0),
                     reverse=True)

    for src in sources:
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        # Source eligibility: skip sources whose role does not allow this priority
        if src_ctx is not None and src_ctx.allowed_priorities and priority not in src_ctx.allowed_priorities:
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (role={src_ctx.role} allowed={','.join(src_ctx.allowed_priorities)})")
            continue
        if src_ctx is not None and not src_ctx.allowed_priorities:
            # critical source: no outgoing allowed
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (CRITICAL, no outgoing)")
            continue
        reserve   = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
        available = src.ships - committed.get(src.id, 0) - reserve
        if available <= 0:
            continue

        fi = {} if finish_mode else friendly_inbound

        def _biased_score(t):
            raw = score_target(t, src, available, gs, stage)
            return _role_target_score(raw, src_ctx, t, src)

        scored = sorted(
            [(t, score, bias_note)
             for t in target_pool
             if t.id not in targeted
             for score, bias_note in [_biased_score(t)]],
            key=lambda x: x[1],
            reverse=True,
        )

        fired = False
        for target, score, bias_note in scored[:TARGET_CHECK_LIMIT]:
            option = _capture_option(target, src, available, fi, enemy_inbound,
                                     planned_support, enemy_awareness, gs)
            if option is None:
                gap = _capture_gap(target, src, available, fi, enemy_inbound,
                                   planned_support, enemy_awareness, gs)
                if gap is not None:
                    ships_needed, _, deficit = gap
                    if (target.id not in targeted and target.id not in seen_needs
                            and _should_stage_need(target, stage, posture, deficit, score)):
                        need_candidates.append(NeedSignal(
                            target.id,
                            src.id,
                            ships_needed,
                            deficit,
                            score,
                            gs.turn + _stage_window(stage, target),
                            priority,
                        ))
                        seen_needs.add(target.id)
                if trace is not None:
                    trace.append(
                        f"  [#{src.id}->{target.id}]: capture_option failed -> stage"
                        f" (avail={available:.0f}, score={score:.1f},"
                        f" target_ships={target.ships}, target_prod={target.production}"
                        f"{bias_note})"
                    )
                continue
            needed, _ = option
            if aim_angle(src.x, src.y, src.radius, target.id,
                         gs.planet_by_id, gs.orbiting_planet_ids,
                         gs.angular_velocity, needed) is None:
                if trace is not None:
                    trace.append(
                        f"  [#{src.id}->{target.id}]: aim_angle failed"
                        f" (needed={needed}, score={score:.1f}{bias_note})"
                    )
                continue
            intents.append(Intent(src.id, target.id, needed, priority))
            committed[src.id] = committed.get(src.id, 0) + needed
            planned_support[target.id] = planned_support.get(target.id, 0) + needed
            targeted.add(target.id)
            if trace is not None:
                trace.append(
                    f"  [#{src.id}->{target.id}]: FIRE {needed}"
                    f" (avail={available:.0f}, score={score:.1f},"
                    f" target_ships={target.ships}, target_prod={target.production}"
                    f"{bias_note})"
                )
            fired = True
            break
        if trace is not None and not fired and scored:
            tried = ",".join(f"#{t.id}({s:.1f}{b})" for t, s, b in scored[:TARGET_CHECK_LIMIT])
            trace.append(
                f"  [#{src.id}]: no fire"
                f" (avail={available:.0f}, reserve={reserve:.0f}, tried {tried})"
            )

    if need_candidates:
        target_lookup = {t.id: t for t in target_pool}
        need_candidates = [n for n in need_candidates if n.target_id not in targeted]
        if need_candidates:
            selected_need = max(
                need_candidates,
                key=lambda n: _stage_need_value(n, target_lookup[n.target_id]),
            )
            intents.extend(_support_staged_need(selected_need, gs, committed,
                                                retention_floor, retention_mult,
                                                source_contexts, trace))

    return intents


def _assignments_early(gs, trace=None, source_contexts=None):
    committed = {p.id: 0 for p in gs.my_planets}
    targets = gs.neutral_planets + gs.enemy_planets
    return _source_first_assignments(gs, targets, RETENTION_EARLY, 1.0, "expand", 0.25,
                                     committed, trace=trace, source_contexts=source_contexts)


def _defense_pass(gs, retention_floor, retention_mult, committed, trace=None,
                  source_contexts=None):
    intents = []
    for planet in gs.my_planets:
        tl, enemy_eta = threat_info(planet, gs.enemy_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        net = tl - already
        if net <= 0: continue
        needed = int(net) + 1
        if planet.production == 0 or needed > planet.production * gs.turns_remaining:
            if trace is not None:
                trace.append(
                    f"[defense] #{planet.id}: not worth defending"
                    f" (prod={planet.production}, needed={needed})"
                )
            continue
        sent_total = 0
        for src in sorted([p for p in gs.my_planets if p.id != planet.id],
                          key=lambda s: distance(s.x, s.y, planet.x, planet.y)):
            if needed <= 0: break
            src_ctx = source_contexts.get(src.id) if source_contexts else None
            reserve = _source_reserve(src, retention_floor, retention_mult, gs, src_ctx)
            available = src.ships - committed[src.id] - reserve
            send = min(available, needed)
            if send <= 0: continue
            dist = distance(src.x, src.y, planet.x, planet.y)
            if travel_time(send, dist) > enemy_eta:
                break
            intents.append(Intent(src.id, planet.id, send, "reinforce"))
            committed[src.id] += send
            needed -= send
            sent_total += send
        if trace is not None:
            if sent_total > 0:
                trace.append(
                    f"[defense] #{planet.id}: sent {sent_total}"
                    f" (net_threat={net:.0f}, enemy_eta={enemy_eta})"
                )
            else:
                trace.append(
                    f"[defense] #{planet.id}: threatened (net={net:.0f})"
                    " but no source available in time"
                )
    return intents


def _assignments_mid(gs, posture, trace=None, source_contexts=None):
    retention_mult, enemy_only = posture.retention_mult, posture.enemy_only
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, RETENTION_MID, retention_mult, committed, trace,
                            source_contexts)

    targets = gs.enemy_planets if enemy_only else gs.enemy_planets + gs.neutral_planets
    intents.extend(_source_first_assignments(gs, targets, RETENTION_MID, retention_mult,
                                             "attack", 0.5, committed, targeted, posture,
                                             trace=trace, source_contexts=source_contexts))
    return intents


def _assignments_late(gs, posture, trace=None, source_contexts=None):
    retention_mult = posture.retention_mult
    committed = {p.id: 0 for p in gs.my_planets}
    targeted = set()
    intents = _defense_pass(gs, RETENTION_LATE, retention_mult, committed, trace,
                            source_contexts)

    retention_floor = RETENTION_MID if posture.mode == "finish" else RETENTION_LATE
    intents.extend(_source_first_assignments(gs, gs.enemy_planets, retention_floor, retention_mult,
                                             "attack", 1.0, committed, targeted, posture,
                                             trace=trace, source_contexts=source_contexts))

    return intents

# ── execution ──────────────────────────────────────────────────────────────────

def intents_to_moves(intents, gs, trace=None):
    moves, already_committed = [], {}
    stage = game_stage(gs)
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
        else:
            if stage == "early":
                tp = gs.planet_by_id.get(intent.target_planet_id)
                if tp is not None and tp.production >= STATIC_BUFFER_PROD_THRESHOLD:
                    send_count = min(available, math.ceil(intent.num_ships * STATIC_BUFFER_MULT_EARLY))
            angle = aim_angle(src.x, src.y, src.radius, intent.target_planet_id,
                              gs.planet_by_id, gs.orbiting_planet_ids,
                              gs.angular_velocity, send_count)
        if angle is None:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED aim_angle failed (planned={intent.num_ships})"
                )
            continue
        send = int(min(send_count, available))
        if send <= 0:
            if trace is not None:
                trace.append(
                    f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                    f" DROPPED no ships available (available={available})"
                )
            continue
        if intent.priority in ("expand", "attack"):
            target_planet = gs.planet_by_id.get(intent.target_planet_id)
            if target_planet is not None and send <= target_planet.ships:
                if trace is not None:
                    trace.append(
                        f"[exec] #{intent.from_planet_id}->{intent.target_planet_id}:"
                        f" DROPPED insufficient send"
                        f" (send={send}, target_ships={target_planet.ships})"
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

# ── entry point ────────────────────────────────────────────────────────────────

def agent(obs):
    global _target_ledger
    gs = GameState(obs)
    _refresh_target_ledger(gs)
    trace = [] if DEBUG_TRACE else None
    intents = plan_assignments(gs, trace)
    moves = intents_to_moves(intents, gs, trace)
    if DEBUG_TRACE and trace:
        print(f"\n=== Turn {gs.turn} ===", file=sys.stderr)
        print("\n".join(trace), file=sys.stderr)
    return moves
