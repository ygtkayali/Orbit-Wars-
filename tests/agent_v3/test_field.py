"""Role derivation on hand-crafted boards.

Each test builds a small planet set and asserts that compute_field labels
each ally with the role its spatial position warrants.
"""

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

from agent_v3.field import (
    FRONT_RADIUS,
    MID_RADIUS,
    NEUTRAL_REACH,
    Role,
    compute_field,
)


def P(id, owner, x, y, ships=10, production=2, radius=1.5):
    return Planet(id, owner, x, y, radius, ships, production)


def test_lone_ally_with_no_enemies_is_backline():
    me = [P(1, 0, 50, 50)]
    field = compute_field(me, enemy_planets=[], neutral_planets=[])
    assert field.role(1) == Role.BACKLINE


def test_ally_far_from_enemy_with_neutral_in_reach_is_midfield():
    me = [P(1, 0, 10, 10)]
    enemy = [P(2, 1, 95, 95)]  # >> MID_RADIUS away
    neutral = [P(3, -1, 10 + NEUTRAL_REACH * 0.8, 10)]
    field = compute_field(me, enemy, neutral)
    assert field.role(1) == Role.MIDFIELD


def test_ally_close_to_enemy_with_ally_support_is_frontline():
    # Two allies side by side, enemy just within FRONT_RADIUS of the right one.
    me = [P(1, 0, 50, 50), P(2, 0, 55, 50)]
    enemy = [P(3, 1, 55 + FRONT_RADIUS * 0.5, 50)]
    field = compute_field(me, enemy, neutral_planets=[])
    assert field.role(2) == Role.FRONTLINE


def test_isolated_ally_near_enemy_is_outpost():
    # Ally 1 stands alone deep in enemy space; ally 2 is far away.
    me = [P(1, 0, 80, 80), P(2, 0, 10, 10)]
    enemy = [P(3, 1, 80 + FRONT_RADIUS * 0.4, 80)]
    field = compute_field(me, enemy, neutral_planets=[])
    assert field.role(1) == Role.OUTPOST


def test_three_allies_in_a_line_split_roles():
    # Back (10,50)   Mid (50,50)   Front (90,50)  -- enemy at (95,50)
    back = P(1, 0, 10, 50)
    mid = P(2, 0, 50, 50)
    front = P(3, 0, 90, 50)
    enemy = P(9, 1, 95, 50)
    neutral = P(7, -1, 55, 50)  # within NEUTRAL_REACH of mid

    field = compute_field([back, mid, front], [enemy], [neutral])
    assert field.role(3) == Role.FRONTLINE
    assert field.role(2) == Role.MIDFIELD
    assert field.role(1) == Role.BACKLINE


def test_field_totals_count_strength():
    me = [P(1, 0, 50, 50, ships=10, production=2)]    # strength = 10 + 5*2 = 20
    enemy = [P(2, 1, 60, 60, ships=5, production=4)]  # strength = 5 + 5*4 = 25
    field = compute_field(me, enemy, neutral_planets=[])
    assert field.ally_total_strength == 20.0
    assert field.enemy_total_strength == 25.0


def test_planet_field_exposes_distances_and_pressures():
    me = [P(1, 0, 50, 50)]
    enemy = [P(2, 1, 60, 50)]
    field = compute_field(me, enemy, neutral_planets=[])
    pf = field.by_planet[1]
    assert pf.nearest_enemy_dist == 10.0
    assert pf.nearest_ally_dist == float("inf")  # only ally
    assert pf.ally_pressure > 0
    assert pf.enemy_pressure > 0
    assert pf.net_pressure == pf.ally_pressure - pf.enemy_pressure
