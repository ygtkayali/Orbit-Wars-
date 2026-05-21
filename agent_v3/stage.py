"""Board-derived game stage.

Stage is a property of the board state, not the turn counter. Each stage
selects a different `StageWeights` profile via `weights.py`.

  OPENING    > 30% of planets still neutral. Race to grab production.
  EXPANSION  < 30% neutral and no contested frontier yet. Build econ.
  CONTEST    enemy and ally regions touch (frontline/outpost present).
  ENDGAME    one side controls > 65% of total production, or the
             opponent has no backline planets (no safe producers).
"""

from __future__ import annotations

from enum import Enum

from .field import Field, Role

OPENING_NEUTRAL_SHARE = 0.30
ENDGAME_PROD_DOMINANCE = 0.65


class Stage(str, Enum):
    OPENING = "opening"
    EXPANSION = "expansion"
    CONTEST = "contest"
    ENDGAME = "endgame"


def _prod_sum(planets) -> int:
    return sum(int(p.production) for p in planets)


def detect_stage(gs, field: Field) -> Stage:
    my_prod = _prod_sum(gs.my_planets)
    enemy_prod = _prod_sum(gs.enemy_planets)
    neutral_prod = _prod_sum(gs.neutral_planets)
    total_prod = my_prod + enemy_prod + neutral_prod

    # Endgame: domination or no enemy backline left.
    if not gs.enemy_planets:
        return Stage.ENDGAME
    if total_prod > 0:
        if (my_prod / total_prod) >= ENDGAME_PROD_DOMINANCE:
            return Stage.ENDGAME
        if (enemy_prod / total_prod) >= ENDGAME_PROD_DOMINANCE:
            return Stage.ENDGAME

    # Opening: lots of neutral still on the board.
    total_planets = len(gs.my_planets) + len(gs.enemy_planets) + len(gs.neutral_planets)
    if total_planets > 0:
        neutral_share = len(gs.neutral_planets) / total_planets
        if neutral_share > OPENING_NEUTRAL_SHARE:
            return Stage.OPENING

    has_contest = any(
        pf.role in (Role.FRONTLINE, Role.OUTPOST)
        for pf in field.by_planet.values()
    )
    return Stage.CONTEST if has_contest else Stage.EXPANSION
