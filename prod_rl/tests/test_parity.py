"""Phase-0 gate: zero-residual hook == unhooked production_high, byte-for-byte.

Steps a real ``orbit_wars`` game. Every turn, a plain runtime and a
zero-hooked runtime both plan from the same raw observation; their emitted
moves must match exactly. The env then advances on the plain agent's moves,
so any divergence is caught at the first turn it appears.

Run:  python -m prod_rl.tests.test_parity   (from the repo root)
  or: pytest prod_rl/tests/test_parity.py
"""
from __future__ import annotations

import torch

from prod_rl.loader import import_kaggle_make, load_production_high, seat_observation

make = import_kaggle_make()
_load_prodhigh = load_production_high


def _moves(mod, runtime, raw_obs, player_id):
    obs_tensors = mod.single_obs_to_tensor(raw_obs, player_id=player_id)
    with torch.no_grad():
        row = runtime.tensor_action(obs_tensors)
    return mod.sparse_action_row_to_moves(row, raw_obs, player_id=player_id)


def run_parity(seed: int, max_turns: int = 80) -> int:
    from prod_rl.policy import zero_adjust

    mod = _load_prodhigh()
    env = make("orbit_wars")
    env.configuration.seed = seed
    env.info = None          # clear stashed episode seed (see archive/rl/env.py)
    env.reset(num_agents=2)

    plain = [mod.ProducerLiteRuntime() for _ in range(2)]
    hooked = [mod.ProducerLiteRuntime(score_adjust=zero_adjust) for _ in range(2)]

    turn = 0
    while not env.done and turn < max_turns:
        moves = []
        for p in range(2):
            raw = seat_observation(env, p)
            mv_plain = _moves(mod, plain[p], raw, p)
            mv_hooked = _moves(mod, hooked[p], raw, p)
            assert mv_plain == mv_hooked, (
                f"parity broke: seed={seed} turn={turn} player={p}\n"
                f"plain={mv_plain}\nhooked={mv_hooked}"
            )
            moves.append(mv_plain)
        env.step(moves)
        turn += 1
    return turn


def test_parity_seed_101():
    turns = run_parity(101)
    assert turns > 0


def test_parity_seed_202():
    turns = run_parity(202)
    assert turns > 0


if __name__ == "__main__":
    for seed in (101, 202):
        turns = run_parity(seed)
        print(f"seed {seed}: parity held for {turns} turns")
    print("Phase-0 parity gate PASSED")
