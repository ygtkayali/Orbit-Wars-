"""Gate 3: snapshot -> restore -> step matches the original continuation,
including across a comet spawn boundary (the hidden seed must survive the
clone). See RL_ROADMAP.md s14.5.

Run directly:  python -m rl.tests.test_determinism
"""
from ..env import OrbitWarsEnv


def _ships_signature(player_obs):
    gs = player_obs.gs
    return tuple(sorted((p.id, p.owner, round(p.x, 6), round(p.y, 6), p.ships)
                        for p in gs.planets))


def test_snapshot_restore_matches_continuation():
    # Advance past a comet spawn (50) and stop just before the next (150).
    env = OrbitWarsEnv(num_agents=2)
    env.reset(seed=777)
    for _ in range(148):
        _, _, done, _ = env.step({0: [], 1: []})
        if done:
            break

    snap = env.snapshot()

    # Original continuation: cross the spawn at 150.
    sigs_orig = []
    for _ in range(5):
        obs, _, done, _ = env.step({0: [], 1: []})
        sigs_orig.append(_ships_signature(obs[0]))
        if done:
            break

    # Restore and replay the identical action sequence.
    obs = env.restore(snap)
    sigs_restored = []
    for _ in range(5):
        obs, _, done, _ = env.step({0: [], 1: []})
        sigs_restored.append(_ships_signature(obs[0]))
        if done:
            break

    assert sigs_orig == sigs_restored, "restore diverged from original continuation"


if __name__ == "__main__":
    test_snapshot_restore_matches_continuation()
    print("test_determinism: OK")
