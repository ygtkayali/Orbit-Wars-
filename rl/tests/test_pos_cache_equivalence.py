"""PosCache must be BIT-IDENTICAL to the un-memoized geometry path.

test_port_equivalence asserts rl == main_agent but only ever calls aim_angle /
first_hit_turn with pos_cache=None, so it does not cover the PosCache fast path.
This test pins the cached path to the uncached one with exact `==` (the same bar
the port-equivalence gate uses), over real game states driven by random launches.

Run directly:  python -m rl.tests.test_pos_cache_equivalence
"""
import math
import random

from kaggle_environments import make

import rl.state as rs
import rl.geometry as rg

EVAL_SEEDS = (900_000_001, 900_000_002, 900_000_003)


def _random_moves(gs, rng):
    moves = []
    for p in gs.my_planets:
        if p.ships > 1 and rng.random() < 0.5:
            moves.append([p.id, rng.uniform(0.0, 2 * math.pi), max(1, int(p.ships) // 2)])
    return moves


def _pos_args(gs):
    return (gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
            gs.comet_groups, gs.comet_planet_ids)


def test_cached_position_matches_uncached():
    """PosCache.position == predicted_position for every planet/phase, incl.
    comets, non-orbiting planets, and phases requested out of order."""
    for seed in EVAL_SEEDS:
        env = make("orbit_wars", configuration={"seed": seed})
        env.reset(num_agents=2)
        rng = random.Random(seed)
        for _ in range(15):
            gs = rs.GameState(env.state[0]["observation"])
            pbi, opi, av, cg, cpi = _pos_args(gs)
            cache = rg.PosCache()
            # Mix ascending and out-of-order phase requests to exercise the
            # contiguous-fill path and later index hits.
            for pid in gs.planet_by_id:
                for phase in (0, 3, 1, 7, 2, 12, 5, 0, 12, 30):
                    want = rg.predicted_position(pid, pbi, opi, av, phase, cg, cpi)
                    got = cache.position(pid, phase, pbi, opi, av, cg, cpi)
                    assert got == want, (
                        f"position diverged seed={seed} pid={pid} phase={phase} "
                        f"want={want} got={got}")
            env.step([_random_moves(gs, rng),
                      _random_moves(rs.GameState(env.state[1]["observation"]), rng)])


def test_cached_aim_and_first_hit_match_uncached():
    """aim_angle and first_hit_turn must return the SAME result with a shared
    PosCache as with pos_cache=None, across many src/target/send triples."""
    for seed in EVAL_SEEDS:
        env = make("orbit_wars", configuration={"seed": seed})
        env.reset(num_agents=2)
        rng = random.Random(seed)
        for _ in range(15):
            gs = rs.GameState(env.state[0]["observation"])
            pbi, opi, av, cg, cpi = _pos_args(gs)
            cache = rg.PosCache()                      # one cache reused across all probes
            tgts = (gs.neutral_planets + gs.enemy_planets)[:4]
            for s in gs.my_planets[:3]:
                for tp in tgts:
                    send = max(1, int(s.ships) // 2)
                    a_none = rg.aim_angle(s.x, s.y, s.radius, tp.id, pbi, opi, av,
                                          send, cg, cpi, gs.turn, pos_cache=None)
                    a_cache = rg.aim_angle(s.x, s.y, s.radius, tp.id, pbi, opi, av,
                                           send, cg, cpi, gs.turn, pos_cache=cache)
                    assert a_none == a_cache, (
                        f"aim_angle diverged seed={seed} src={s.id} tgt={tp.id} "
                        f"none={a_none} cache={a_cache}")
                    if a_none is not None:
                        po = -1 if gs.turn == 0 else 0
                        h_none = rg.first_hit_turn(
                            s.x, s.y, s.radius, tp.id, pbi, opi, av, send, a_none,
                            40, cg, cpi, po, pos_cache=None)
                        h_cache = rg.first_hit_turn(
                            s.x, s.y, s.radius, tp.id, pbi, opi, av, send, a_none,
                            40, cg, cpi, po, pos_cache=cache)
                        assert h_none == h_cache, (
                            f"first_hit_turn diverged seed={seed} src={s.id} "
                            f"tgt={tp.id} none={h_none} cache={h_cache}")
            env.step([_random_moves(gs, rng),
                      _random_moves(rs.GameState(env.state[1]["observation"]), rng)])


if __name__ == "__main__":
    test_cached_position_matches_uncached()
    test_cached_aim_and_first_hit_match_uncached()
    print("test_pos_cache_equivalence: OK")
