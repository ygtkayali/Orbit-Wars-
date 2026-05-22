from ..analysis import _gather_threat_waves, effective_garrison
from ..geometry import intercept_travel_turns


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


def race_adjusted_garrison(target, our_travel_turns, enemy_fleets, planet_by_id,
                           orbiting_planet_ids, angular_velocity):
    """For neutral targets, simulate enemy fleet waves up to our arrival and
    return the garrison we will actually face. Returns None when no enemy fleet
    arrives before us (fall back to standard calculation)."""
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


def capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                 enemy_awareness, adj_garrison=None):
    if adj_garrison is not None:
        future_strength = adj_garrison
        enemy_pressure  = 0  # baked into adj_garrison; skip to avoid double-counting
    else:
        future_strength = _target_future_strength(target, travel_turns)
        enemy_pressure  = _target_enemy_pressure(target.id, enemy_inbound, enemy_awareness)
    friendly_help = _target_help(target.id, friendly_inbound, planned_support)
    return max(0, future_strength + enemy_pressure - friendly_help + 1)


def capture_option(target, src, available, friendly_inbound, enemy_inbound,
                   planned_support, enemy_awareness, gs):
    """Returns (needed_ships, travel_turns) if capture is feasible, else None."""
    travel_turns = intercept_travel_turns(available, src.x, src.y, target.id,
                                          gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    adj = race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                 gs.orbiting_planet_ids, gs.angular_velocity)
    needed = capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                          enemy_awareness, adj)
    if needed == 0:
        return None
    for _ in range(8):
        if needed > available:
            return None
        travel_turns = intercept_travel_turns(needed, src.x, src.y, target.id,
                                              gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        adj = race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                     gs.orbiting_planet_ids, gs.angular_velocity)
        updated = capture_need(target, travel_turns, friendly_inbound, enemy_inbound, planned_support,
                               enemy_awareness, adj)
        if updated == needed:
            break
        needed = updated
    if needed > available:
        return None
    return needed, travel_turns
