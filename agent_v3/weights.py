"""Per-stage StageWeights profiles.

Stage detection is purely structural. Once we know the stage, the scoring
weights shift to encode the strategic mood:

  OPENING    grab everything; high urgency floor, neutral bonus elevated.
  EXPANSION  steady build; mild prod curve, defense floor moderate.
  CONTEST    threats matter; defense floor elevated, balanced offense.
  ENDGAME    kill the opponent; enemy capture bonus way up.
"""

from __future__ import annotations

from .scoring import StageWeights
from .stage import Stage

PROFILES: dict[Stage, StageWeights] = {
    Stage.OPENING: StageWeights(
        prod_exp=1.3,
        capture_owner_bonus_neutral=1.2,
        capture_owner_bonus_enemy=1.0,
        defend_value_floor=30.0,
        reinforce_value_share=0.0,   # opening: hoard for captures, never shuffle
        urgency_floor=0.9,           # everything is a race
        deadline_horizon=15,
    ),
    Stage.EXPANSION: StageWeights(
        prod_exp=1.2,
        capture_owner_bonus_neutral=1.1,
        capture_owner_bonus_enemy=1.2,
        defend_value_floor=50.0,
        reinforce_value_share=0.45,
        urgency_floor=0.75,
        deadline_horizon=20,
    ),
    Stage.CONTEST: StageWeights(
        prod_exp=1.15,
        capture_owner_bonus_neutral=1.0,
        capture_owner_bonus_enemy=1.4,
        defend_value_floor=100.0,  # losing planets at contest cedes momentum
        reinforce_value_share=0.4,
        urgency_floor=0.65,
        deadline_horizon=25,
    ),
    Stage.ENDGAME: StageWeights(
        prod_exp=1.0,
        capture_owner_bonus_neutral=0.7,
        capture_owner_bonus_enemy=2.0,  # finish them
        defend_value_floor=120.0,
        reinforce_value_share=0.3,
        urgency_floor=0.85,
        deadline_horizon=15,
    ),
}


def weights_for(stage: Stage) -> StageWeights:
    return PROFILES[stage]
