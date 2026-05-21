import math

from .constants import (
    AIM_ITERATIONS,
    AIM_TURN_WINDOW,
    LAUNCH_CLEARANCE,
    MAX_FLEET_SPEED,
    SUN_RADIUS,
    SUN_X,
    SUN_Y,
)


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
