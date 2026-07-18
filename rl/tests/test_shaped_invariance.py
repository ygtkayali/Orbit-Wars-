"""PBRS invariance guard for the shaped-reward path (Phase-3 league pre-step).

Ng et al.: potential-based shaping leaves the optimal policy unchanged. The
operational consequence the rollout relies on is stronger -- on a *fixed*
trajectory the GAE advantages are *identical* whether you use

    (A) unshaped terminal-only reward  + a V_env critic, or
    (B) the env's shaped stream r=r_env+(g.Phi'-Phi) + a shaped critic V_env-Phi,

for ANY value function V and ANY potential Phi. This is exactly the wiring the
shaped league run depends on (rollout.py `shaped=True` + the shaped-value critic
from `model.py --target shaped`). A V_env critic mistakenly paired with shaped
rewards would give *biased* advantages -- this test would catch that.

Because it holds for any V, the test needs no trained critic: it assigns
arbitrary fixed V values and checks the two GAE paths agree (and that the value
targets differ by exactly Phi, the level-vs-shaped-target relationship).

Run directly:  python -m rl.tests.test_shaped_invariance
"""
import random

import numpy as np

from .. import config
from ..env import OrbitWarsEnv
from ..gae import compute_gae
from ..policies import random_masked
from ..potential import Potential


def _rollout(seed=4242, horizon=6):
    """Truncated self-play game; return per-turn shaped reward, Phi(s_t), the
    final-state Phi(s_N), terminal flag, and terminal reward for seat 0."""
    env = OrbitWarsEnv(num_agents=2, controlled=(0, 1), horizon=horizon,
                       potential=Potential())          # Phi0; no model needed
    obs = env.reset(seed=seed)
    rng = random.Random(seed)
    phis, shaped_rewards = [], []
    done, info = False, {}
    while not done:
        phis.append(float(env.potential(obs[0].gs)))    # Phi(s_t), pre-step
        actions = {p: random_masked.act(obs[p], rng, stop_prob=0.3)
                   for p in env.controlled}
        obs, shaped_rew, done, info = env.step(actions)
        shaped_rewards.append(float(shaped_rew[0]))
    terminal = not info.get("truncated", False)
    phi_final = 0.0 if terminal else float(env.potential(obs[0].gs))   # Phi(s_N)
    term_r = float(info["terminal_reward"][0]) if terminal else 0.0
    return np.array(phis), np.array(shaped_rewards), phi_final, terminal, term_r


def test_pbrs_advantage_invariance():
    phis, shaped_rewards, phi_final, terminal, term_r = _rollout()
    n = len(phis)
    assert n >= 2, "need a multi-step trajectory"

    # Arbitrary fixed V_env(s_t) for t=0..n-1 plus the bootstrap V_env(s_N): the
    # invariance must hold for ANY V, so random-but-fixed values are a fair probe.
    vrng = np.random.default_rng(0)
    v_env = vrng.normal(size=n)
    v_env_final = float(vrng.normal())

    # (A) unshaped terminal-only reward + V_env.
    rewards_a = np.zeros(n)
    if terminal:
        rewards_a[-1] = term_r
    adv_a, ret_a = compute_gae(rewards_a, v_env, v_env_final, terminal)

    # (B) env shaped stream + shaped critic V_shaped = V_env - Phi.
    v_shaped = v_env - phis
    v_shaped_final = 0.0 if terminal else (v_env_final - phi_final)
    adv_b, ret_b = compute_gae(shaped_rewards, v_shaped, v_shaped_final, terminal)

    # Advantages identical (the guard), and value targets differ by exactly Phi
    # (ret_a - ret_b == v_env - v_shaped == Phi): the level-vs-shaped target link.
    assert np.allclose(adv_a, adv_b, atol=1e-6), \
        f"PBRS advantage mismatch (max |d|={np.max(np.abs(adv_a - adv_b)):.2e})"
    assert np.allclose(ret_a - ret_b, phis, atol=1e-6), \
        "shaped value target should be the level target minus Phi"


if __name__ == "__main__":
    test_pbrs_advantage_invariance()
    print("test_shaped_invariance: OK")
