"""Full-episode GAE(lambda) for the strategic policy (Phase-3 component 3).

One MDP step = one game turn (the autoregressive launch-set is a single action),
so there is one advantage per turn that trains every sub-token of that turn.

    delta_t      = r_t + gamma * V(s_{t+1}) - V(s_t)
    A_t          = sum_{l>=0} (gamma*lambda)^l * delta_{t+l}     # whole episode
    V_target_t   = A_t + V(s_t)                                  # lambda-return

Boundary (the bug class we already tripped once -- asserted, not assumed):
- **True terminal**: V(s_T) = 0; the env's +/-1 lands as r at the last transition.
- **Truncation** (horizon cap, not a loss): bootstrap with `last_value = V(s_N)`.

This is the *unshaped* formulation matching the warm-started critic, which learns
V_env (level): mid-game env reward is 0, so the dense per-turn credit flows through
the critic's V(s_{t+1}) - V(s_t) term -- exactly why the critic-EV gate was the
make-or-break. (PBRS-equivalent to shaped-reward + V_F; advantages are identical.)
"""
import numpy as np

from . import config


def compute_gae(rewards, values, last_value, terminal,
                gamma=config.GAMMA, lam=config.GAE_LAMBDA):
    """GAE advantages + lambda-return value targets for one trajectory.

    rewards    : array[N]  env reward at each turn (0 except the terminal turn).
    values     : array[N]  critic V(s_t) for t = 0..N-1.
    last_value : float     V(s_N) bootstrap; used only when not `terminal`.
    terminal   : bool      True => s_N is a real terminal (V(s_N)=0); False =>
                           horizon truncation (bootstrap last_value, NOT a loss).

    Returns (advantages[N], value_targets[N]).
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n = len(rewards)
    assert values.shape == (n,), f"values/rewards length mismatch: {values.shape} vs {n}"
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)

    # V(s_N): a true terminal is absorbing (0); truncation bootstraps the critic.
    next_value = 0.0 if terminal else float(last_value)
    adv = np.zeros(n, dtype=np.float64)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        v_next = values[t + 1] if t + 1 < n else next_value
        delta = rewards[t] + gamma * v_next - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    returns = adv + values
    return adv.astype(np.float32), returns.astype(np.float32)


def normalize_advantages(adv, eps=1e-8):
    """Zero-mean / unit-std advantages (applied per PPO minibatch, not here)."""
    adv = np.asarray(adv, dtype=np.float64)
    if adv.size == 0:
        return adv.astype(np.float32)
    return ((adv - adv.mean()) / (adv.std() + eps)).astype(np.float32)
