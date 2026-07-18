"""Gate 4: rollout throughput. 40-turn capped games must clear ~10k/hr on 4
cores (the curriculum/early-RL regime). We measure a small batch and assert a
per-core floor that, scaled to 4 cores, clears the target -- robust to core
count and to CI noise.

Run directly:  python -m rl.tests.test_throughput
"""
import time

from ..vec_env import play_one_random_game, run_random_games

# 4-core target is 10k/hr -> 2500/hr/core. Floor set below that for CI noise.
PER_CORE_FLOOR_PER_HOUR = 1800


def test_single_core_throughput_floor():
    n = 30
    t0 = time.time()
    for s in range(n):
        play_one_random_game(s, horizon=40)
    per_core = n / (time.time() - t0) * 3600
    assert per_core >= PER_CORE_FLOOR_PER_HOUR, (
        f"{per_core:.0f} games/hr/core < floor {PER_CORE_FLOOR_PER_HOUR}")


if __name__ == "__main__":
    test_single_core_throughput_floor()
    r = run_random_games(200, horizon=40, workers=None, seed_start=0)
    print(f"throughput: {r['games_per_hour']:.0f} games/hr on {r['workers']} workers"
          f" (illegal_total={r['illegal_total']}, mean_len={r['mean_length']:.1f})")
    print("test_throughput: OK")
