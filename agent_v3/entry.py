"""End-to-end per-turn pipeline.

state -> field -> stage -> weights -> objectives -> schedule -> allocator -> moves

If `AGENT_V3_EXPLAIN` is set to a truthy value, every turn's TurnPlan is
written to stderr via `Plan.explain()`. The last TurnPlan is also kept on
`agent.last_plan` for programmatic inspection.
"""

import os
import sys

from .allocator import allocate
from .execution import launches_to_moves
from .explain import TurnPlan
from .field import field_from_state
from .objectives import enumerate_objectives
from .schedule import build_initial_schedule
from .stage import detect_stage
from .state import GameState
from .weights import weights_for


def _explain_enabled() -> bool:
    return os.environ.get("AGENT_V3_EXPLAIN", "").lower() in {"1", "true", "yes"}


def agent(obs, memory=None):
    gs = GameState(obs)
    field = field_from_state(gs)
    stage = detect_stage(gs, field)
    weights = weights_for(stage)
    ranked = enumerate_objectives(gs, field, weights)
    schedule = build_initial_schedule(gs)
    result = allocate(gs, ranked, schedule=schedule)
    moves = launches_to_moves(result.launches, gs)

    plan = TurnPlan(
        turn=int(gs.turn),
        player=int(gs.player),
        stage=stage,
        weights=weights,
        field=field,
        ranked=ranked,
        allocation=result,
        moves=moves,
    )
    agent.last_plan = plan

    if _explain_enabled():
        print(plan.explain(), file=sys.stderr, flush=True)

    return moves


agent.last_plan = None  # type: ignore[attr-defined]
