"""Masked-random policy: samples legal launches uniformly under the action
masks, terminated by STOP. Used to validate the env/mask plumbing (Phase-1
gate 1: thousands of full games, zero illegal actions).

It exercises the exact autoregressive masking path a learned policy will use:
source_mask -> target_mask(source) -> amount_mask(source, target), then the
lazy aim_angle `confirm` (rejection sampling on genuinely unreachable targets),
re-masking after each commit.
"""
import random

from .. import config
from ..contract import LaunchToken

MAX_REJECTS = 16          # bound aim_angle rejection retries per turn


def _choose(mask, rng):
    idxs = [i for i, v in enumerate(mask) if v]
    return rng.choice(idxs) if idxs else None


def act(player_obs, rng=None, stop_prob=0.4, max_launches=config.K_MAX_LAUNCHES):
    """Return a StructuredAction (list[LaunchToken]) sampled under the masks."""
    rng = rng or random
    masker = player_obs.masker()
    action = []
    rejects = 0
    while len(action) < max_launches:
        if rng.random() < stop_prob:
            break
        sr = _choose(masker.source_mask(), rng)
        if sr is None:
            break
        tr = _choose(masker.target_mask(sr), rng)
        if tr is None:
            break
        b = _choose(masker.amount_mask(sr, tr), rng)
        if b is None:
            break
        if masker.confirm(sr, tr, b) > 0:
            action.append(LaunchToken(sr, tr, b))
        else:
            rejects += 1
            if rejects >= MAX_REJECTS:
                break
    return action
