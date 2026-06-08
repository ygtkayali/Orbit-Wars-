"""The native first_hit_turn kernel must be BIT-IDENTICAL to the Python loop.

With the kernel compiled, first_hit_turn(pos_cache=PosCache()) runs in C and
first_hit_turn(pos_cache=None) runs the Python loop. This sweeps many angles /
ship counts / states (incl. orbiting planets) and asserts exact `==`, the same
bar as the port-equivalence gate. Asserts the kernel actually loaded, so a
silent fallback can't make this pass vacuously.

Run directly:  python -m rl.tests.test_geomkernel_equivalence
"""
import math
import random

from kaggle_environments import make

import rl.state as rs
import rl.geometry as rg
from rl._geomkernel import KERNEL

# Comets spawn at turn ~50, so the walk must step past it to cover the comet
# path; these seeds reach comets within the loop below.
EVAL_SEEDS = (1, 2, 3)
N_STEPS = 75


def _random_moves(gs, rng):
    moves = []
    for p in gs.my_planets:
        if p.ships > 1 and rng.random() < 0.5:
            moves.append([p.id, rng.uniform(0.0, 2 * math.pi), max(1, int(p.ships) // 2)])
    return moves


def test_kernel_first_hit_matches_python():
    assert KERNEL is not None, "native kernel failed to build/load -- cannot verify it"
    comet_target = 0          # comparisons where the TARGET is a comet
    comet_state = 0           # comparisons in a state that has any comet present
    plain = 0
    for seed in EVAL_SEEDS:
        env = make("orbit_wars", configuration={"seed": seed})
        env.reset(num_agents=2)
        rng = random.Random(seed)
        for _ in range(N_STEPS):
            gs = rs.GameState(env.state[0]["observation"])
            pbi, opi, av = gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity
            cg, cpi = gs.comet_groups, gs.comet_planet_ids
            has_comet = bool(cpi)
            # Comets first so they survive the slice -> comet TARGET path covered.
            tgts = (gs.comets + gs.neutral_planets + gs.enemy_planets)[:5]
            for s in gs.my_planets[:2]:
                for tp in tgts:
                    for send in (1, max(1, int(s.ships))):
                        for angle in (0.0, 0.9, 1.7, 2.6, 3.6, 5.0):
                            po = -1 if gs.turn == 0 else 0
                            cache = rg.PosCache()
                            py_hit = rg.first_hit_turn(
                                s.x, s.y, s.radius, tp.id, pbi, opi, av, send,
                                angle, 50, cg, cpi, po, pos_cache=None)
                            c_hit = rg.first_hit_turn(
                                s.x, s.y, s.radius, tp.id, pbi, opi, av, send,
                                angle, 50, cg, cpi, po, pos_cache=cache)
                            assert py_hit == c_hit, (
                                f"first_hit_turn C!=Py seed={seed} t={gs.turn} "
                                f"src={s.id} tgt={tp.id} send={send} angle={angle} "
                                f"py={py_hit} c={c_hit}")
                            if tp.id in cpi:
                                comet_target += 1
                            elif has_comet:
                                comet_state += 1
                            else:
                                plain += 1
            env.step([_random_moves(gs, rng),
                      _random_moves(rs.GameState(env.state[1]["observation"]), rng)])
    assert plain > 0, "no plain (comet-free) comparisons exercised"
    assert comet_state > 0, "no comparisons in comet-present states exercised"
    assert comet_target > 0, "no comet-target comparisons exercised"
    print(f"covered: plain={plain} comet_state={comet_state} comet_target={comet_target}")


if __name__ == "__main__":
    test_kernel_first_hit_matches_python()
    print("test_geomkernel_equivalence: OK")
