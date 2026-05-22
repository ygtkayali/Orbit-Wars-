from . import trace as trace_module
from .execution import intents_to_moves
from .pending import PendingFleets
from .planning.stages import plan_assignments
from .state import GameState
from .tactical import TacticalView


_pending = PendingFleets()


def agent(obs):
    gs = GameState(obs)
    view = TacticalView.from_gamestate(gs)
    _pending.refresh(gs, view)
    trace = [] if trace_module.DEBUG_TRACE else None
    intents = plan_assignments(gs, view, _pending, trace)
    moves = intents_to_moves(intents, gs, _pending, trace)
    trace_module.emit_turn_trace(gs.turn, trace)
    return moves
