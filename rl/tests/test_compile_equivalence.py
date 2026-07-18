"""The fast rollout compiler (`compile_action`, cache-aware) must produce the
same moves as the fidelity path (`action_to_moves` via intents_to_moves) for
our solo intents. This guards the throughput optimization against divergence.

Run directly:  python -m rl.tests.test_compile_equivalence
"""
import random

from main_agent.pending import PendingFleets

from ..env import OrbitWarsEnv
from ..action import action_to_moves, compile_action
from ..policies import random_masked


def _norm(moves):
    return [[m[0], round(m[1], 9), m[2]] for m in moves]


def test_compile_action_matches_intents_to_moves():
    rng = random.Random(11)
    env = OrbitWarsEnv(num_agents=2, horizon=50)
    obs = env.reset(seed=20240601)
    done = False
    checked = 0
    while not done:
        acts = {}
        for p in env.controlled:
            a = random_masked.act(obs[p], rng)
            acts[p] = a
            fast = compile_action(obs[p].gs, obs[p].tensors, a, PendingFleets(),
                                  masker=obs[p].masker())
            fid = action_to_moves(obs[p].gs, obs[p].tensors, a, PendingFleets())
            assert _norm(fast) == _norm(fid), f"divergence: {fast} != {fid}"
            checked += 1
        obs, _, done, info = env.step(acts)
        assert info["illegal"] == 0
    assert checked > 0


if __name__ == "__main__":
    test_compile_action_matches_intents_to_moves()
    print("test_compile_equivalence: OK")
