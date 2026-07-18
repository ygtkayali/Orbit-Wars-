"""Phase-1 gates.

1. Greedy-decode parity: a zero-init policy driven through BOTH hooks
   (residual + select_fn sampling path in argmax mode) must reproduce the
   plain scripted agent move-for-move. This subsumes the Phase-0 gate and
   additionally proves stop_logit==roi_threshold equivalence.
2. Log-prob recompute: ``turn_log_prob`` (the differentiable training-time
   path) must reproduce the rollout's sampled log-probs exactly.
3. Determinism: two greedy episodes from the same seed produce identical
   action sequences.

Run:  python -m prod_rl.tests.test_phase1   (from the repo root)
"""
from __future__ import annotations

import time

import torch

from prod_rl.driver import ResidualPolicyDriver, turn_log_prob
from prod_rl.env import play_episode
from prod_rl.loader import import_kaggle_make, load_production_high, seat_observation
from prod_rl.policy import ResidualScorer

make = import_kaggle_make()


def _moves(mod, runtime, raw_obs, player_id):
    obs_tensors = mod.single_obs_to_tensor(raw_obs, player_id=player_id)
    with torch.no_grad():
        row = runtime.tensor_action(obs_tensors)
    return mod.sparse_action_row_to_moves(row, raw_obs, player_id=player_id)


def run_greedy_parity(seed: int, max_turns: int = 60) -> int:
    """Plain runtime vs zero-init policy in greedy decode, same obs each turn."""
    mod = load_production_high()
    env = make("orbit_wars")
    env.configuration.seed = seed
    env.info = None
    env.reset(num_agents=2)

    model = ResidualScorer()
    plain = [mod.ProducerLiteRuntime() for _ in range(2)]
    drivers = [ResidualPolicyDriver(model, greedy=True) for _ in range(2)]
    hooked = [
        mod.ProducerLiteRuntime(score_adjust=d.score_adjust, select_fn=d.select_fn)
        for d in drivers
    ]

    turn = 0
    while not env.done and turn < max_turns:
        moves = []
        for p in range(2):
            mv_plain = _moves(mod, plain[p], seat_observation(env, p), p)
            mv_hooked = _moves(mod, hooked[p], seat_observation(env, p), p)
            drivers[p].take_turn_record()
            assert mv_plain == mv_hooked, (
                f"greedy-decode parity broke: seed={seed} turn={turn} player={p}\n"
                f"plain={mv_plain}\nhooked={mv_hooked}"
            )
            moves.append(mv_plain)
        env.step(moves)
        turn += 1
    return turn


def test_greedy_decode_parity():
    for seed in (101, 303):
        assert run_greedy_parity(seed) > 0


def test_sampled_episode_logprob_recompute():
    torch.manual_seed(0)
    model = ResidualScorer()
    gen = torch.Generator().manual_seed(7)
    # High temperature to force off-script picks so the recompute is tested on
    # genuinely stochastic choices, not argmax ties.
    driver = ResidualPolicyDriver(model, temperature=5.0, generator=gen)

    t0 = time.time()
    result = play_episode(driver, seed=101, max_turns=40)
    dt = time.time() - t0
    print(f"sampled episode: {result.turns} turns in {dt:.1f}s "
          f"({result.turns / max(dt, 1e-9):.1f} turns/s), "
          f"{len(result.records)} decision turns")

    decided = [r for r in result.records if r.actions]
    assert decided, "no decisions recorded — hooks not firing"
    for rec in decided:
        recomputed = turn_log_prob(model, rec, temperature=5.0)
        rollout = sum(rec.logprobs)
        recomputed_val = float(recomputed.detach())
        assert torch.isfinite(recomputed)
        assert abs(recomputed_val - rollout) < 1e-4, (
            f"logprob mismatch turn={rec.turn}: recomputed={recomputed_val} "
            f"rollout={rollout}"
        )
    # Gradient flows through the recompute path.
    loss = -turn_log_prob(model, decided[0], temperature=5.0)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert any(g.abs().sum() > 0 for g in grads), "no gradient reached the policy"


def test_greedy_episode_determinism():
    model = ResidualScorer()
    runs = []
    for _ in range(2):
        driver = ResidualPolicyDriver(model, greedy=True)
        result = play_episode(driver, seed=202, max_turns=30)
        runs.append([(r.turn, tuple(r.actions)) for r in result.records])
    assert runs[0] == runs[1], "greedy decode is not deterministic across runs"


if __name__ == "__main__":
    test_greedy_decode_parity()
    print("greedy-decode parity PASSED (seeds 101, 303)")
    test_sampled_episode_logprob_recompute()
    print("sampled rollout + logprob recompute + gradient PASSED")
    test_greedy_episode_determinism()
    print("greedy determinism PASSED")
    print("Phase-1 gates PASSED")
