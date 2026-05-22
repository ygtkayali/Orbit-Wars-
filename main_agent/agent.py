from . import trace as trace_module
from .execution import intents_to_moves
from .pending import PendingFleets
from .planning.stages import plan_assignments
from .state import GameState


_pending = PendingFleets()


def agent(obs):
    gs = GameState(obs)
    _pending.refresh(gs)
    trace = [] if trace_module.DEBUG_TRACE else None
    intents = plan_assignments(gs, _pending, trace)
    moves = intents_to_moves(intents, gs, _pending, trace)
    trace_module.emit_turn_trace(gs.turn, trace)
    return moves
