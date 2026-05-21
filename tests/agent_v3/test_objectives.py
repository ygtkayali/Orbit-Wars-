"""Objective enumeration tests on synthetic boards."""

from dataclasses import dataclass

from kaggle_environments.envs.orbit_wars.orbit_wars import Fleet, Planet

from agent_v3.field import compute_field
from agent_v3.objectives import enumerate_objectives
from agent_v3.scoring import ObjectiveKind, StageWeights


def planet(id, owner, x, y, ships=10, production=2, radius=1.5):
    return Planet(id, owner, x, y, radius, ships, production)


@dataclass(frozen=True)
class FakeGS:
    """Minimal GameState surface for the enumerator."""
    player: int
    turn: int
    angular_velocity: float
    my_planets: list
    enemy_planets: list
    neutral_planets: list
    enemy_fleets: list
    orbiting_planet_ids: set
    turns_remaining: int


def make_gs(my, enemy, neutral, enemy_fleets=(), turns_remaining=400):
    return FakeGS(
        player=0, turn=500 - turns_remaining, angular_velocity=0.0,
        my_planets=my, enemy_planets=enemy, neutral_planets=neutral,
        enemy_fleets=list(enemy_fleets),
        orbiting_planet_ids=set(),
        turns_remaining=turns_remaining,
    )


def test_capture_objectives_emitted_for_each_neutral_and_enemy():
    my = [planet(1, 0, 50, 50)]
    enemy = [planet(2, 1, 80, 50, production=4)]
    neutral = [planet(3, -1, 30, 50, production=3), planet(4, -1, 50, 80, production=1)]
    gs = make_gs(my, enemy, neutral)
    field = compute_field(my, enemy, neutral)

    ranked = enumerate_objectives(gs, field, StageWeights())
    kinds = [o.kind for o, _ in ranked]
    assert kinds.count(ObjectiveKind.CAPTURE) == 3  # 1 enemy + 2 neutrals


def test_defend_objective_emitted_when_threat_overruns_garrison():
    my = [planet(1, 0, 50, 50, ships=3, production=1)]
    # Enemy fleet pointed straight at us with enough ships to take it.
    enemy_fleet = Fleet(id=100, owner=1, x=50, y=10, angle=1.5707963,
                        from_planet_id=99, ships=30)
    gs = make_gs(my, enemy=[], neutral=[], enemy_fleets=[enemy_fleet])
    field = compute_field(my, [], [])
    ranked = enumerate_objectives(gs, field, StageWeights())
    assert any(o.kind == ObjectiveKind.DEFEND and o.target_id == 1 for o, _ in ranked)


def test_higher_production_neutral_outranks_lower_production_neutral():
    my = [planet(1, 0, 50, 50)]
    neutral = [planet(2, -1, 55, 50, production=1), planet(3, -1, 45, 50, production=5)]
    gs = make_gs(my, enemy=[], neutral=neutral)
    field = compute_field(my, [], neutral)
    ranked = enumerate_objectives(gs, field, StageWeights())
    captures = [(o, s) for o, s in ranked if o.kind == ObjectiveKind.CAPTURE]
    assert captures[0][0].target_id == 3   # production=5 first


def test_defend_outranks_low_production_capture_when_urgent():
    my = [planet(1, 0, 50, 50, ships=1, production=1)]
    neutral = [planet(2, -1, 60, 50, production=1)]
    enemy_fleet = Fleet(id=100, owner=1, x=50, y=10, angle=1.5707963,
                        from_planet_id=99, ships=30)
    gs = make_gs(my, enemy=[], neutral=neutral, enemy_fleets=[enemy_fleet])
    field = compute_field(my, [], neutral)
    ranked = enumerate_objectives(gs, field, StageWeights())
    assert ranked[0][0].kind == ObjectiveKind.DEFEND


def test_reinforce_emitted_only_for_midfield_planets():
    # Three allies in a line; mid should be MIDFIELD per field.py rules.
    back = planet(1, 0, 10, 50)
    mid = planet(2, 0, 50, 50)
    front = planet(3, 0, 80, 50)
    enemy = planet(9, 1, 90, 50, production=4)
    neutral = planet(7, -1, 55, 50, production=3)
    gs = make_gs([back, mid, front], [enemy], [neutral])
    field = compute_field([back, mid, front], [enemy], [neutral])
    ranked = enumerate_objectives(gs, field, StageWeights())
    reinforce_targets = [o.target_id for o, _ in ranked if o.kind == ObjectiveKind.REINFORCE]
    assert reinforce_targets == [mid.id]
