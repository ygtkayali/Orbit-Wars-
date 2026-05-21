"""Source-independent objective scoring.

Architecture contract: scoring takes an Objective and a StageWeights profile
and returns a scalar. It does *not* know which source planet might satisfy
the objective — that is the allocator's concern. Travel time, source ships,
and source-target geometry are deliberately absent here.

score(objective) = value(objective) * urgency(objective)

  value    — intrinsic worth of satisfying this objective (ships gained,
             production captured, life preserved).
  urgency  — multiplier in [urgency_floor, 1+]. Hard deadlines (Defend)
             push toward 1+; soft deadlines (long-horizon Capture) sit
             at the floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class ObjectiveKind(str, Enum):
    CAPTURE = "capture"
    DEFEND = "defend"
    REINFORCE = "reinforce"


@dataclass(frozen=True)
class StageWeights:
    """Tunable weights that shift by stage (opening/expansion/contest/endgame).

    Stage detection is `stage.py`'s job; it picks one of these profiles. The
    *shape* of scoring is fixed; only the weights move.
    """
    prod_exp: float = 1.2
    capture_owner_bonus_neutral: float = 1.0
    capture_owner_bonus_enemy: float = 1.3
    defend_value_floor: float = 50.0
    reinforce_value_share: float = 0.4   # reinforce value = share * best_downstream_value
    urgency_floor: float = 0.6
    deadline_horizon: int = 25            # turns past which a soft objective is fully decayed


def value(objective, weights: StageWeights, turns_remaining: int) -> float:
    """Intrinsic worth of satisfying the objective.

    Value uses `turns_remaining` directly (full remaining game). The
    objective's deadline is consumed by `urgency`, not `value` — keeping
    the two axes orthogonal lets the allocator reason about them
    independently.

    Capture:  prod^exp * turns_remaining * owner_bonus
    Defend:   same shape but floored so even a 1-prod planet is worth saving
    Reinforce: fraction of the best downstream value the midfield unlocks
    """
    if objective.kind == ObjectiveKind.CAPTURE:
        owner_bonus = (weights.capture_owner_bonus_enemy
                       if objective.is_enemy_owned
                       else weights.capture_owner_bonus_neutral)
        prod_term = max(1, objective.production) ** weights.prod_exp
        return prod_term * max(0, turns_remaining) * owner_bonus

    if objective.kind == ObjectiveKind.DEFEND:
        prod_term = max(1, objective.production) ** weights.prod_exp
        return max(weights.defend_value_floor, prod_term * max(0, turns_remaining))

    if objective.kind == ObjectiveKind.REINFORCE:
        return weights.reinforce_value_share * objective.downstream_value

    raise ValueError(f"unknown objective kind {objective.kind!r}")


def urgency(objective, weights: StageWeights) -> float:
    """Multiplier reflecting deadline pressure.

    Defend with deadline 1 turn out -> ~1.5 (super hot).
    Capture with deadline 25 turns out -> urgency_floor.
    """
    if objective.kind == ObjectiveKind.DEFEND:
        # Hard deadline. The closer, the hotter; uncapped on the high side
        # because losing a planet is worse than just "important".
        d = max(1, objective.deadline)
        return 1.0 + 1.0 / d
    if math.isinf(objective.deadline):
        return weights.urgency_floor
    decay = max(0.0, 1.0 - objective.deadline / max(1, weights.deadline_horizon))
    return weights.urgency_floor + (1.0 - weights.urgency_floor) * decay


def score(objective, weights: StageWeights, turns_remaining: int) -> float:
    return value(objective, weights, turns_remaining) * urgency(objective, weights)
