"""Stage detection on synthetic boards."""

from dataclasses import dataclass

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

from agent_v3.field import compute_field
from agent_v3.stage import Stage, detect_stage
from agent_v3.weights import weights_for


def planet(id, owner, x, y, ships=10, production=2, radius=1.5):
    return Planet(id, owner, x, y, radius, ships, production)


@dataclass(frozen=True)
class FakeGS:
    my_planets: list
    enemy_planets: list
    neutral_planets: list


def gs(my, enemy, neutral):
    return FakeGS(list(my), list(enemy), list(neutral))


def test_opening_when_many_neutrals_remain():
    my = [planet(1, 0, 25, 25, production=2)]
    enemy = [planet(2, 1, 75, 75, production=2)]
    neutral = [planet(i + 3, -1, 10 * i, 10, production=1) for i in range(5)]
    g = gs(my, enemy, neutral)
    field = compute_field(my, enemy, neutral)
    assert detect_stage(g, field) == Stage.OPENING


def test_expansion_when_no_neutrals_and_no_contested_frontier():
    my = [planet(1, 0, 25, 25, production=3)]
    enemy = [planet(2, 1, 90, 90, production=3)]   # far away
    field = compute_field(my, enemy, [])
    assert detect_stage(gs(my, enemy, []), field) == Stage.EXPANSION


def test_contest_when_frontline_present():
    my = [planet(1, 0, 50, 50, production=3), planet(2, 0, 55, 50, production=3)]
    enemy = [planet(3, 1, 70, 50, production=4), planet(4, 1, 80, 70, production=4)]
    field = compute_field(my, enemy, [])
    assert detect_stage(gs(my, enemy, []), field) == Stage.CONTEST


def test_endgame_when_one_side_dominates_production():
    my = [planet(i, 0, 10 * i, 10, production=5) for i in range(1, 5)]   # 20 prod
    enemy = [planet(99, 1, 90, 90, production=2)]                         # 2 prod
    field = compute_field(my, enemy, [])
    assert detect_stage(gs(my, enemy, []), field) == Stage.ENDGAME


def test_endgame_when_enemy_eliminated():
    my = [planet(1, 0, 25, 25, production=2)]
    field = compute_field(my, [], [])
    assert detect_stage(gs(my, [], []), field) == Stage.ENDGAME


def test_weights_table_has_entry_for_every_stage():
    for s in Stage:
        w = weights_for(s)
        assert 0.0 < w.urgency_floor <= 1.0
        assert w.prod_exp > 0
