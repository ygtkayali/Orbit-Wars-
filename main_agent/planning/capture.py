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
    """Garrison we will actually face at our arrival, accounting for enemy fleet
    timing up to `our_travel_turns`.

    Neutral targets: enemy waves may capture the planet before us; simulate the
    swing and return the resulting garrison. Returns None when no enemy fleet
    arrives before us (caller falls back to the standard calculation).

    Enemy-owned targets (capture-only): own production accrues over our travel and
    enemy reinforcement fleets arriving *before* our ETA add to the garrison we
    must overcome. Reinforcements landing after we arrive don't affect the
    capture, so they're excluded — this routes the target through capture_need's
    adj_garrison path, suppressing the flat (untimed) enemy_pressure term."""
    waves = _gather_threat_waves(target, enemy_fleets, planet_by_id, orbiting_planet_ids, angular_velocity)
    if not waves:
        return None

    if target.owner != -1:
        reinforcements = sum(ships for eta, ships in waves if eta < our_travel_turns)
        return float(target.ships) + target.production * our_travel_turns + reinforcements

    if waves[0][0] >= our_travel_turns:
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
    """Returns (total_needed, travel_turns, capture_needed) if feasible."""
    travel_turns = intercept_travel_turns(available, src.x, src.y, target.id,
                                          gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
    adj = race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                 gs.orbiting_planet_ids, gs.angular_velocity)
    capture_needed = capture_need(target, travel_turns, friendly_inbound, enemy_inbound,
                                  planned_support, enemy_awareness, adj)
    if capture_needed == 0:
        return None
    needed = capture_needed
    for _ in range(8):
        if needed > available:
            return None
        travel_turns = intercept_travel_turns(needed, src.x, src.y, target.id,
                                              gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        adj = race_adjusted_garrison(target, travel_turns, gs.enemy_fleets, gs.planet_by_id,
                                     gs.orbiting_planet_ids, gs.angular_velocity)
        updated_capture = capture_need(target, travel_turns, friendly_inbound, enemy_inbound,
                                       planned_support, enemy_awareness, adj)
        updated = updated_capture
        if updated == needed:
            capture_needed = updated_capture
            break
        capture_needed = updated_capture
        needed = updated
    if needed > available:
        return None
    return needed, travel_turns, capture_needed
