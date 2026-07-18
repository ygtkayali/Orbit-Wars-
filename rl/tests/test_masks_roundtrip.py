"""Gate 1: masked-random plays full games with ZERO illegal actions, and the
mask invariant holds (every emitted launch compiles to an accepted engine move
with no DROPPED-by-illegality).

Run directly:  python -m rl.tests.test_masks_roundtrip
Or via pytest.
"""
import random

from main_agent.pending import PendingFleets

from ..env import OrbitWarsEnv
from ..action import action_to_moves
from ..contract import LaunchToken
from ..policies import random_masked
from ..vec_env import play_one_random_game


def test_masked_random_zero_illegal_short_games():
    """A batch of short games must produce zero illegal actions."""
    for seed in range(40):
        rec = play_one_random_game(seed, horizon=40)
        assert rec["illegal"] == 0, f"seed {seed}: {rec['illegal']} illegal"
        assert rec["length"] >= 1


def test_emitted_launches_all_compile():
    """Every launch the policy emits must survive intents_to_moves with no
    DROPPED-by-illegality line (source-missing / aim-None / no-ships)."""
    rng = random.Random(0)
    env = OrbitWarsEnv(num_agents=2, horizon=60)
    obs = env.reset(seed=12345)
    done = False
    while not done:
        for p in env.controlled:
            action = random_masked.act(obs[p], rng)
            trace = []
            moves = action_to_moves(obs[p].gs, obs[p].tensors, action,
                                    PendingFleets(), trace)
            dropped = [t for t in trace if "DROPPED" in t]
            assert not dropped, f"unexpected drops: {dropped}"
            # one move per emitted launch
            assert len(moves) == len(action)
        actions = {p: random_masked.act(obs[p], rng) for p in env.controlled}
        obs, _, done, info = env.step(actions)
        assert info["illegal"] == 0


def test_confirm_implies_engine_accepts():
    """A confirmed launch must be accepted by the raw engine (ships leave the
    source)."""
    from kaggle_environments import make
    from main_agent.state import GameState
    from main_agent.tactical import TacticalView
    from ..featurize import featurize
    from ..masks import TurnMasker

    env = make("orbit_wars")
    env.configuration.seed = 999
    env.reset(num_agents=2)
    gs = GameState(env.state[0]["observation"])
    view = TacticalView.from_gamestate(gs)
    tensors = featurize(gs, view)
    m = TurnMasker(gs, tensors)
    sr = next(i for i, v in enumerate(m.source_mask()) if v)
    tr = next(i for i, v in enumerate(m.target_mask(sr)) if v)
    b = next(i for i, v in enumerate(m.amount_mask(sr, tr)) if v)
    send = m.confirm(sr, tr, b)
    assert send > 0
    src = gs.planet_by_id[tensors.planet_ids[sr]]
    moves = action_to_moves(gs, tensors, [LaunchToken(sr, tr, b)], PendingFleets())
    before = src.ships
    env.step([moves, []])
    after = next(p for p in env.state[0]["observation"]["planets"] if p[0] == src.id)
    assert after[5] < before  # ships left the source


if __name__ == "__main__":
    test_masked_random_zero_illegal_short_games()
    test_emitted_launches_all_compile()
    test_confirm_implies_engine_accepts()
    print("test_masks_roundtrip: OK")
