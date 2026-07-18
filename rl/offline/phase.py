"""State-derived, game-length-invariant game phase.

Replaces the turn-bucket (_EARLY_MAX/_MID_MAX, 100/350) phase split that was a
main_agent heuristic leftover and wrong here: good games end ~150-200 turns, so
a turn>=350 "late" bucket is empty. Phase is instead read off the *state* --
expansion progress (how much of the map is still neutral) and the advantage band
(projected-final-ship share).

Used for analysis slicing only (by-phase reports). The model keeps continuous
inputs (turn_norm + shares + neutral_frac), so it bins phase itself; these
constants are rl-side analysis knobs, NOT main_agent's tuned thresholds.
"""
from .. import potential

# >= this fraction of the (non-comet) map still neutral => still expanding
EXPAND_FRAC = 0.30
# advantage-band cuts on the projected-final-ship share in [0, 1]
FINISH_ADV, PRESS_ADV, DEFEND_ADV = 0.70, 0.58, 0.42

# canonical display/iteration order (advantage ascending, expand first)
PHASES = ("expand", "defend", "contest", "press", "finish")
# the non-expansion (conflict) phases -- the gate window for inversion/BC
CONFLICT_PHASES = ("defend", "contest", "press", "finish")


def advantage_scalar(gs):
    """Projected-final-ship share in [0, 1] (phi0 re-centered)."""
    return (potential.phi0(gs) + 1.0) / 2.0


def neutral_frac(gs):
    """Fraction of non-comet planets still neutral (expansion progress)."""
    total = sum(1 for p in gs.planets if p.id not in gs.comet_planet_ids)
    return len(gs.neutral_planets) / max(1, total)


def game_phase(gs):
    if neutral_frac(gs) >= EXPAND_FRAC:
        return "expand"
    a = advantage_scalar(gs)
    if a >= FINISH_ADV:
        return "finish"
    if a >= PRESS_ADV:
        return "press"
    if a <= DEFEND_ADV:
        return "defend"
    return "contest"
