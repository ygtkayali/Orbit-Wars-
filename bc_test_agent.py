"""Loadable agent wrapper for sweeping the arena BC checkpoint in test_agent.py.

test_agent.py loads agent files by path and calls ``agent(obs)``. This wraps a
trained BC checkpoint as such an agent, with the decode knobs read from env vars
so each sweep cell is one ``test_agent.py`` invocation:

    BC_WEIGHTS    path to the .pt checkpoint  (default: arena_bc_final_boss.pt)
    BC_TEMP       softmax temperature on {HOLD|target}   (default 0.7)
    BC_HOLD_BIAS  additive HOLD-logit bias, >0 holds more (default 0.0)
    BC_ARGMAX     "1" => argmax the amount bucket          (default 0)

Example:
    BC_TEMP=0.7 BC_ARGMAX=1 python test_agent.py \
        --agent bc_test_agent.py --baseline production_high/main.py --n 10

It also tracks launches/turn (the scatter metric); test_agent.py reads it via
``get_launch_stats()`` after each game and ``reset_launch_stats()`` between games.
"""
import os

from prod_bc import arena_submission

_HERE = os.path.dirname(os.path.abspath(__file__))
_WEIGHTS = os.environ.get("BC_WEIGHTS") or os.path.join(
    _HERE, "prod_bc", "checkpoints", "arena_bc_final_boss.pt")

# Apply the sweep knobs as the submission decode's module globals.
arena_submission.DECODE_TEMP = float(os.environ.get("BC_TEMP", "0.7"))
arena_submission.DECODE_HOLD_BIAS = float(os.environ.get("BC_HOLD_BIAS", "0.0"))
arena_submission.DECODE_AMOUNT_ARGMAX = os.environ.get("BC_ARGMAX", "0") == "1"

_agent = arena_submission.make_agent(_WEIGHTS)

# launches/turn tracking (scatter metric). Reset on a new game, detected by the
# observation step counter resetting (test_agent reuses the worker across games).
_launches = 0
_turns = 0
_last_step = -1


def get_launch_stats():
    return {"launches": _launches, "turns": _turns}


def reset_launch_stats():
    global _launches, _turns, _last_step
    _launches = 0
    _turns = 0
    _last_step = -1


def agent(obs):
    global _launches, _turns, _last_step
    step = obs.get("step", 0) if hasattr(obs, "get") else getattr(obs, "step", 0)
    step = 0 if step is None else int(step)
    if step <= _last_step:                       # new game in a reused worker
        reset_launch_stats()
    _last_step = step
    moves = _agent.act(obs) or []
    _launches += len(moves)
    _turns += 1
    return moves
