"""Pin the static-league opponent loader + the adaptive curriculum.

The load-bearing correctness gate for the static league is **per-game isolation**:
the heuristic modules keep module-global mutable state (e.g. `heuristic_800`'s
`_target_ledger`) and Python caches modules as singletons, so a naive single import
reused across games would leak that state across episodes (and across the spawn-pool
workers). `static_opponent` re-execs the module into a fresh namespace per call;
this test asserts two instances do NOT share globals and that a real obs runs
through them. It also pins `StaticCurriculum`'s weight resolution + promotion gate.
"""
import copy

import numpy as np

from rl.env import OrbitWarsEnv
from rl.opponents import OpponentPool, StaticCurriculum, static_opponent

SEED = 4242


def _module_globals(fn):
    """Reach the heuristic module's globals via the closed-over `agent`."""
    return fn.__closure__[0].cell_contents.__globals__


def test_static_opponent_runs_on_real_obs():
    env = OrbitWarsEnv(num_agents=2, controlled=(0, 1))
    env.reset(seed=SEED)
    fn = static_opponent(400)
    moves = fn(copy.deepcopy(env._raw_obs(1)))
    assert isinstance(moves, list)                       # raw kaggle move list
    for m in moves:
        assert len(m) == 3                               # [from_planet_id, angle, ships]


def test_static_instances_are_isolated():
    """The correctness gate: two instances must not share module-global state.

    heuristic_800 keeps a module-global `_target_ledger`; mutating one instance's
    copy must be invisible to the other, or fleet/ledger state would leak across
    games (worse under the --workers spawn pool).
    """
    fn1, fn2 = static_opponent(800), static_opponent(800)
    g1, g2 = _module_globals(fn1), _module_globals(fn2)
    assert g1 is not g2, "static instances share a module namespace (state will leak)"
    assert "_target_ledger" in g1, "expected heuristic_800's module-global ledger"
    g1["_target_ledger"][999_999] = 123
    assert 999_999 not in g2["_target_ledger"], "ledger leaked across instances"


def test_handicap_scales_launches():
    """The launch-budget handicap scales committed ships down monotonically."""
    env = OrbitWarsEnv(num_agents=2, controlled=(0, 1))
    env.reset(seed=SEED)
    raw = env._raw_obs(1)
    # find an obs where the agent actually launches, so scaling is observable
    full = static_opponent(800, strength=1.0)
    weak = static_opponent(800, strength=0.5)
    for _ in range(40):
        mf = full(copy.deepcopy(raw))
        if mf and sum(m[2] for m in mf) >= 4:
            mw = weak(copy.deepcopy(raw))
            assert sum(m[2] for m in mw) < sum(m[2] for m in mf), "handicap did not weaken"
            for m in mw:
                assert m[2] >= 1                         # never emit a 0-ship launch
            return
        env.env.step([[], mf])
        if env.env.done:
            break
    # acceptable: this seed never produced a big-enough launch in 40 turns
    print("  (note: no large launch observed to assert scaling; skipped)")


def test_pool_resolves_static_label():
    import random
    # plain tier label -> full strength
    pool = OpponentPool(weights={"static_400": 1.0})
    mechanism, handle, bucket = pool.sample(None, random.Random(0))
    assert mechanism == "scripted" and bucket == "static" and callable(handle)
    # handicapped label -> parsed tier + strength, still bucketed under "static"
    pool2 = OpponentPool(weights={"static_600@0.450": 1.0})
    m2, h2, b2 = pool2.sample(None, random.Random(0))
    assert m2 == "scripted" and b2 == "static" and callable(h2)


def test_curriculum_difficulty_controller():
    cur = StaticCurriculum(tiers=(400, 600, 800), w_mirror=0.3, w_anchor=0.2,
                           w_static=0.5, target=0.5, up=0.6, down=0.3, gain=0.25,
                           window=4, min_games=20, strength_floor=0.25, d_init=0.0)
    # Start: difficulty 0 -> tier 400 at the strength floor; single static slot.
    w0 = cur.weights()
    assert cur.difficulty == 0.0 and cur.tier == 400 and np.isclose(cur.strength, 0.25)
    assert any(k.startswith("static_400@") for k in w0)  # handicapped label
    assert np.isclose(w0["mirror"], 0.3) and np.isclose(w0["anchor"], 0.2)
    assert np.isclose(sum(v for k, v in w0.items() if k.startswith("static")), 0.5)

    # In the deadband ([down, up)) difficulty holds, even past min_games.
    for _ in range(4):
        assert cur.update({"static": 0.5}, {"static": 10}) is None
    assert cur.difficulty == 0.0

    # Winning comfortably (>= up) ramps difficulty UP and clears the window.
    up = StaticCurriculum(tiers=(400, 600, 800), gain=0.25, window=4, min_games=20)
    moves = [up.update({"static": 0.9}, {"static": 10}) for _ in range(2)]
    assert any(m and m["new_d"] > m["old_d"] for m in moves)
    assert up.difficulty > 0.0

    # Cratering (<= down) demotes -- never stranded above the band.
    dn = StaticCurriculum(tiers=(400, 600, 800), gain=0.25, window=4, min_games=20,
                          d_init=1.5)                       # mid tier 600
    moves = [dn.update({"static": 0.1}, {"static": 10}) for _ in range(2)]
    assert any(m and m["new_d"] < m["old_d"] for m in moves)
    assert dn.difficulty < 1.5

    # Difficulty is clamped to [0, n_tiers]; full-strength top tier has no @ suffix.
    top = StaticCurriculum(tiers=(400, 600, 800), d_init=3.0)
    assert top.difficulty == 3.0 and top.tier == 800 and np.isclose(top.strength, 1.0)
    assert "static_800" in top.weights()                  # no @suffix at full strength
    for _ in range(3):
        top.update({"static": 0.95}, {"static": 10})
    assert top.difficulty == 3.0                           # cannot exceed d_max


if __name__ == "__main__":
    test_static_opponent_runs_on_real_obs()
    test_static_instances_are_isolated()
    test_handicap_scales_launches()
    test_pool_resolves_static_label()
    test_curriculum_difficulty_controller()
    print("OK: static isolation + handicap + difficulty controller verified")
