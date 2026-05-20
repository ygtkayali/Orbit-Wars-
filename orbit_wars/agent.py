import sys

from .analysis import _refresh_target_ledger, _target_ledger
from .constants import DEBUG_TRACE
from .enemy_memory import update_enemy_memory
from .execution import intents_to_moves
from .state import GameState
from .strategy import plan_assignments


def agent(obs):
    global _target_ledger
    gs = GameState(obs)
    _refresh_target_ledger(gs)
    update_enemy_memory(gs)
    trace = [] if DEBUG_TRACE else None
    intents = plan_assignments(gs, trace)
    moves = intents_to_moves(intents, gs, trace)
    if DEBUG_TRACE and trace:
        print(f"\n=== Turn {gs.turn} ===", file=sys.stderr)
        print('\n'.join(trace), file=sys.stderr)
    return moves
