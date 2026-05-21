from . import trace as trace_module
from .execution import intents_to_moves
from .ledger import _refresh_target_ledger
from .state import GameState
from .strategy import plan_assignments


def agent(obs):
    gs = GameState(obs)
    _refresh_target_ledger(gs)
    trace = [] if trace_module.DEBUG_TRACE else None
    intents = plan_assignments(gs, trace)
    moves = intents_to_moves(intents, gs, trace)
    trace_module.emit_turn_trace(gs.turn, trace)
    return moves
