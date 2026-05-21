"""Allocator + schedule tests on synthetic boards."""

import math
from dataclasses import dataclass

from kaggle_environments.envs.orbit_wars.orbit_wars import Fleet, Planet

from agent_v3.allocator import allocate
from agent_v3.field import compute_field
from agent_v3.objectives import enumerate_objectives
from agent_v3.schedule import ArrivalSchedule, build_initial_schedule
from agent_v3.scoring import ObjectiveKind, StageWeights


def planet(id, owner, x, y, ships=10, production=2, radius=1.5):
    return Planet(id, owner, x, y, radius, ships, production)


@dataclass(frozen=True)
class FakeGS:
    player: int
    turn: int
    angular_velocity: float
    my_planets: list
    enemy_planets: list
    neutral_planets: list
    my_fleets: list
    enemy_fleets: list
    planet_by_id: dict
    orbiting_planet_ids: set
    turns_remaining: int

    @property
    def planets(self):
        return self.my_planets + self.enemy_planets + self.neutral_planets


def make_gs(my, enemy, neutral, my_fleets=(), enemy_fleets=(), turns_remaining=400):
    all_planets = list(my) + list(enemy) + list(neutral)
    return FakeGS(
        player=0, turn=500 - turns_remaining, angular_velocity=0.0,
        my_planets=list(my), enemy_planets=list(enemy), neutral_planets=list(neutral),
        my_fleets=list(my_fleets), enemy_fleets=list(enemy_fleets),
        planet_by_id={p.id: p for p in all_planets},
        orbiting_planet_ids=set(),
        turns_remaining=turns_remaining,
    )


def _rank(gs):
    field = compute_field(gs.my_planets, gs.enemy_planets, gs.neutral_planets)
    return enumerate_objectives(gs, field, StageWeights())


def test_single_source_captures_nearby_neutral():
    me = [planet(1, 0, 50, 50, ships=30)]
    neutral = [planet(2, -1, 55, 50, ships=5, production=3)]
    gs = make_gs(me, [], neutral)
    result = allocate(gs, _rank(gs))
    caps = [L for L in result.launches if L.target_id == 2]
    assert len(caps) == 1
    assert caps[0].source_id == 1
    assert caps[0].ships >= 6  # 5 garrison + 1


def test_multi_source_capture_when_single_source_short():
    # Enemy planet feasible only with both allies pooling supply.
    # demand ~ 20 + 1*ETA + 1; with ETA ~22, demand ~43. Each ally has 30,
    # neither alone is enough; together they meet demand.
    me = [planet(1, 0, 25, 25, ships=30), planet(2, 0, 75, 25, ships=30)]
    enemy = [planet(9, 1, 50, 75, ships=20, production=1)]
    gs = make_gs(me, enemy, [])
    result = allocate(gs, _rank(gs))
    caps = [L for L in result.launches if L.target_id == 9]
    source_ids = {L.source_id for L in caps}
    assert source_ids == {1, 2}, f"expected both allies to contribute, got {source_ids}"


def test_defend_pulls_supply_from_other_planet():
    # Target planet ships=2, production=1, enemy fleet 25 ships incoming.
    target = planet(1, 0, 50, 50, ships=2, production=1)
    ally = planet(2, 0, 40, 50, ships=40)
    enemy_fleet = Fleet(id=100, owner=1, x=50, y=10, angle=1.5707963,
                        from_planet_id=99, ships=25)
    gs = make_gs([target, ally], [], [], enemy_fleets=[enemy_fleet])
    result = allocate(gs, _rank(gs))
    defends = [L for L in result.launches
               if L.target_id == 1 and L.objective_kind == ObjectiveKind.DEFEND]
    assert defends, "expected a defend launch"
    assert defends[0].source_id == 2


def test_unsatisfied_when_no_supply():
    # We have 5 ships total and the neutral needs many more.
    me = [planet(1, 0, 50, 50, ships=5)]
    neutral = [planet(2, -1, 60, 50, ships=100, production=3)]
    gs = make_gs(me, [], neutral)
    result = allocate(gs, _rank(gs))
    assert 2 in result.unsatisfied_target_ids


def test_schedule_accumulates_planned_arrivals():
    me = [planet(1, 0, 25, 25, ships=30), planet(2, 0, 75, 25, ships=30)]
    enemy = [planet(9, 1, 50, 75, ships=20, production=1)]
    gs = make_gs(me, enemy, [])
    result = allocate(gs, _rank(gs))
    arrivals = result.schedule.arrivals(9)
    assert len(arrivals) >= 2
    assert all(a.planned for a in arrivals)


def test_observed_friendly_fleet_reduces_demand():
    # Capture a neutral, but a friendly fleet is already inbound carrying most of the load.
    me = [planet(1, 0, 20, 20, ships=30)]
    neutral = [planet(2, -1, 80, 20, ships=5, production=1)]
    # Friendly fleet pointed straight at the neutral, carrying 120 ships
    # (well above expected defenders + growth) -- proves the allocator
    # subtracts observed inbound from demand. Fleet sits below the sun zone.
    inbound = Fleet(id=200, owner=0, x=30, y=20, angle=0.0,
                    from_planet_id=1, ships=120)
    gs = make_gs(me, [], neutral, my_fleets=[inbound])
    schedule = build_initial_schedule(gs)
    assert schedule.total_by(2, deadline=80) >= 40   # observed inbound visible
    result = allocate(gs, _rank(gs), schedule=schedule)
    new_caps = [L for L in result.launches if L.target_id == 2]
    # Demand should already be covered by the observed fleet.
    total_new = sum(L.ships for L in new_caps)
    assert total_new <= 5, f"expected near-zero new launches; got {total_new}"


def test_retention_floor_keeps_planet_safe():
    # Threatened planet must not send all its ships away.
    me = [planet(1, 0, 50, 50, ships=30, production=1)]
    neutral = [planet(2, -1, 60, 50, ships=5, production=1)]
    enemy_fleet = Fleet(id=100, owner=1, x=50, y=10, angle=1.5707963,
                        from_planet_id=99, ships=15)
    gs = make_gs(me, [], neutral, enemy_fleets=[enemy_fleet])
    result = allocate(gs, _rank(gs))
    sent_from_1 = sum(L.ships for L in result.launches if L.source_id == 1)
    assert sent_from_1 < 30, "should retain ships against the incoming threat"
