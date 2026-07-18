from . import trace as trace_module
from .execution import intents_to_moves
from .geometry import PosCache
from .pending import PendingFleets
from .planning.flow_plan import plan_waves
from .state import GameState


# Execution still records launches here; the flow planner itself reads in-flight
# fleets from the observation, so this ledger is write-only now.
_pending = PendingFleets()


def agent(obs):
    gs = GameState(obs)
    pos_cache = PosCache()
    trace = [] if trace_module.DEBUG_TRACE else None
    intents = plan_waves(gs, trace, pos_cache)
    moves = intents_to_moves(intents, gs, _pending, trace, pos_cache)
    trace_module.emit_turn_trace(gs.turn, trace)
    return moves
