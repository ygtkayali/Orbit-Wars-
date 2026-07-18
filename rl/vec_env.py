"""Parallel rollout across worker processes.

Phase 1 needs throughput + mass validation, so this provides a process-pool
GAME RUNNER: each worker plays complete games with a local policy and returns
per-episode records. Keeping the policy IN the worker avoids pickling
GameState/Struct across the process boundary every step.

A step-synchronized batched VecEnv (broadcast weights -> collect batched
tensors) is the right shape once a neural policy exists (Phase 2+); it is
deferred until batching actually pays off, to avoid premature abstraction.
"""
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

from .env import OrbitWarsEnv
from .policies import random_masked


def play_one_random_game(seed, horizon=None, num_agents=2, stop_prob=0.4):
    """Play a full masked-random self-play game. Returns an episode record."""
    env = OrbitWarsEnv(num_agents=num_agents, horizon=horizon)
    obs = env.reset(seed=seed)
    rng = random.Random(seed)
    illegal_total = total_launches = length = 0
    done = False
    info = {}
    while not done:
        actions = {p: random_masked.act(obs[p], rng, stop_prob=stop_prob)
                   for p in env.controlled}
        total_launches += sum(len(a) for a in actions.values())
        obs, _, done, info = env.step(actions)
        illegal_total += info["illegal"]
        length = info["turn"]
    return {"seed": seed, "length": length, "illegal": illegal_total,
            "total_launches": total_launches, "truncated": info.get("truncated", False)}


def _worker(args):
    seeds, horizon, num_agents, stop_prob = args
    return [play_one_random_game(s, horizon, num_agents, stop_prob) for s in seeds]


def run_random_games(n_games, horizon=None, num_agents=2, seed_start=0,
                     workers=None, stop_prob=0.4):
    """Run `n_games` masked-random games across worker processes.

    Returns an aggregate dict including games/hr -- the Phase-1 throughput
    metric -- and the total illegal-action count, which MUST be 0.
    """
    workers = workers or os.cpu_count() or 1
    seeds = [seed_start + i for i in range(n_games)]
    chunks = [seeds[i::workers] for i in range(workers)]
    args = [(c, horizon, num_agents, stop_prob) for c in chunks if c]

    t0 = time.time()
    records = []
    if workers == 1:
        for a in args:
            records.extend(_worker(a))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_worker, args):
                records.extend(res)
    wall = time.time() - t0

    illegal_total = sum(r["illegal"] for r in records)
    turns_total = sum(r["length"] for r in records)
    return {
        "games": len(records),
        "workers": workers,
        "horizon": horizon,
        "wall_seconds": wall,
        "games_per_hour": len(records) / wall * 3600 if wall > 0 else float("inf"),
        "illegal_total": illegal_total,
        "mean_length": turns_total / len(records) if records else 0,
        "records": records,
    }
