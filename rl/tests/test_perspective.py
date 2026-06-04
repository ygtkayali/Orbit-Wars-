"""Gate 2: perspective / mirror-symmetry of featurize.

In 2p the map is point-symmetric about center and the two homes are a
point-reflection pair, so the turn-0 state is mirror-symmetric. Featurizing for
seat 0 and seat 1 must agree under the point-mirror planet pairing:
  - identity channels (is_me/is_neutral/is_enemy) match,
  - economy/geometry magnitudes (ships, prod, radius) match,
  - x_rel/y_rel are negated (point reflection about center).

Run directly:  python -m rl.tests.test_perspective
"""
from kaggle_environments import make

from main_agent.state import GameState
from main_agent.tactical import TacticalView

from .. import config, contract
from ..featurize import featurize


def _mirror_pairing(planet_ids, gs):
    """row in seat0 view -> row of its point-mirror planet."""
    coord = {}
    for r, pid in enumerate(planet_ids):
        if pid < 0:
            continue
        p = gs.planet_by_id[pid]
        coord[r] = (p.x, p.y)
    pairing = {}
    for r, (x, y) in coord.items():
        mx, my = config.BOARD_SIZE - x, config.BOARD_SIZE - y
        best, bestd = None, 1e-3
        for r2, (x2, y2) in coord.items():
            d = abs(x2 - mx) + abs(y2 - my)
            if d < bestd:
                best, bestd = r2, d
        assert best is not None, f"no mirror for planet at {(x, y)}"
        pairing[r] = best
    return pairing


def test_perspective_mirror_equivariance():
    env = make("orbit_wars")
    env.configuration.seed = 4242
    env.reset(num_agents=2)

    gs0 = GameState(env.state[0]["observation"])
    gs1 = GameState(env.state[1]["observation"])
    t0 = featurize(gs0, TacticalView.from_gamestate(gs0))
    t1 = featurize(gs1, TacticalView.from_gamestate(gs1))

    pairing = _mirror_pairing(t0.planet_ids, gs0)
    PI = contract.PLANET_IDX
    same = ("is_me", "is_neutral", "is_enemy", "ships_log", "prod_norm", "r_norm")
    neg = ("x_rel", "y_rel")

    for r0, r1 in pairing.items():
        for ch in same:
            a, b = t0.planets[r0, PI[ch]], t1.planets[r1, PI[ch]]
            assert abs(a - b) < 1e-4, f"{ch}: seat0[{r0}]={a} seat1[{r1}]={b}"
        for ch in neg:
            a, b = t0.planets[r0, PI[ch]], t1.planets[r1, PI[ch]]
            assert abs(a + b) < 1e-4, f"{ch}: seat0[{r0}]={a} seat1[{r1}]={b} (expected negation)"


if __name__ == "__main__":
    test_perspective_mirror_equivariance()
    print("test_perspective: OK")
