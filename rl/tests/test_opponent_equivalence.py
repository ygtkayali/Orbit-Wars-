"""Pin the scripted-opponent adapter to the real main_agent.agent().

`opponents.scripted_opponent` duplicates `main_agent.agent`'s body with its own
per-game PendingFleets (to avoid the module-global leak). That duplication is the
adapter's one weakness: if main_agent changes, the adapter can silently diverge
and the "beat main_agent" benchmark would quietly measure a weaker opponent.

This test replays a fixed obs sequence (with real in-flight fleets, so pending
state is exercised) through both the fresh adapter and main_agent.agent() with
its global pending reset, and asserts identical moves every turn. Drift -> loud
failure. Run before each training session / in CI.
"""
import copy
import importlib

from main_agent.pending import PendingFleets
from rl.env import OrbitWarsEnv
from rl.opponents import scripted_opponent

# import the *module* (the package re-exports `agent` the function, which would
# otherwise shadow the submodule under `import main_agent.agent as ma`).
ma = importlib.import_module("main_agent.agent")
# Silence diagnostic tracing: the adapter runs with trace off (production opponent),
# so disabling it here makes agent() take the identical trace=None path AND keeps
# the test quiet/fast. (The moves match either way -- verified with tracing on.)
importlib.import_module("main_agent.trace").DEBUG_TRACE = False

SEED = 4242
TURNS = 25


def _obs_sequence():
    """Capture seat-0 raw obs over TURNS, driving seat 0 with the real agent so
    fleets launch and pending state actually evolves."""
    env = OrbitWarsEnv(num_agents=2, controlled=(0, 1))
    env.reset(seed=SEED)
    ma._pending = PendingFleets()                 # fresh for generation
    seq = []
    for _ in range(TURNS):
        raw0 = copy.deepcopy(env._raw_obs(0))
        seq.append(raw0)
        moves0 = ma.agent(raw0)
        env.env.step([moves0, []])
        if env.env.done:
            break
    return seq


def test_scripted_adapter_matches_agent():
    seq = _obs_sequence()
    assert len(seq) >= 10, "obs sequence too short to be meaningful"

    adapter = scripted_opponent("main_agent")     # fresh per-instance pending
    ma._pending = PendingFleets()                 # reset global for a fair replay

    launches_seen = 0
    for t, raw in enumerate(seq):
        m_adapter = adapter(copy.deepcopy(raw))
        m_agent = ma.agent(copy.deepcopy(raw))
        assert m_adapter == m_agent, (
            f"adapter diverged from main_agent.agent at turn {t}:\n"
            f"  adapter={m_adapter}\n  agent  ={m_agent}")
        launches_seen += len(m_agent)

    assert launches_seen > 0, "no launches in replay -- pending state not exercised"


if __name__ == "__main__":
    test_scripted_adapter_matches_agent()
    print("OK: scripted adapter is move-identical to main_agent.agent()")
