"""Flow-native committed-front selection with hysteresis (Phase D).

Pure-Python port of production_high's ``orbit_lite/objective.py`` — which is
itself the flow-native rework of the old ``planning/objective.py`` relay-front
heuristic. A front is ``(anchor, wedge)``: an owned springboard plus the
enemy/neutral planets reachable behind it. The front's value comes from the
planner's *own* per-target competitive-flow scores (the better engine), and only
the genuinely-additive pieces of the old heuristic survive:

- **regional commitment**: per-target flow is aggregated over the wedge,
  proximity-weighted (1/(1+eta)), so a forward, focused springboard beats a
  diffuse central planet whose wedge sprawls,
- **sustain**: production within SUPPORT_ETA of the anchor that can resupply a
  breakthrough, damped by the anchor's own orbital-closing exposure,
- **persistence**: hysteresis (challenger must beat the holder by SWITCH_MARGIN
  for SWITCH_PERSIST consecutive turns) so force accumulates on one side
  instead of re-scattering every turn.

State is module-level, reset on turn 0 (the established pattern; the reused-
worker harness replays turn 0 each game).
"""
import math

from ..geometry import distance, fleet_speed

WEDGE_ETA = 15           # enemy/neutral planets within this eta of the anchor form its wedge
SUPPORT_ETA = 20         # our planets within this eta of the anchor back its resupply
SUSTAIN_THREAT_K = 0.1   # anchor exposure damps sustain: sustain = backing / (1 + K*exposure)
SWITCH_MARGIN = 1.4      # a challenger front must beat the held one by this factor...
SWITCH_PERSIST = 3       # ...for this many consecutive turns before we switch

_objective = None
_challenger_id = None
_challenger_streak = 0


def reset_front_state():
    global _objective, _challenger_id, _challenger_streak
    _objective = None
    _challenger_id = None
    _challenger_streak = 0


def _eta(src, dst):
    return math.ceil(distance(src.x, src.y, dst.x, dst.y)
                     / max(1e-6, fleet_speed(max(1, int(src.ships)))))


def _score_front(anchor, gs, per_target_flow, anchor_exposure):
    """Front score + wedge for one candidate anchor, or None when its wedge
    holds no enemy planet (nothing to conquer on that side)."""
    wedge = [t for t in (gs.enemy_planets + gs.neutral_planets)
             if _eta(anchor, t) <= WEDGE_ETA]
    if not any(t.owner != -1 for t in wedge):
        return None
    value = sum(max(0.0, per_target_flow.get(t.id, 0.0)) / (1.0 + _eta(anchor, t))
                for t in wedge)
    backing = sum(p.production for p in gs.my_planets
                  if p.id == anchor.id or _eta(p, anchor) <= SUPPORT_ETA)
    sustain = backing / (1.0 + SUSTAIN_THREAT_K * anchor_exposure(anchor))
    return value * (1.0 + sustain), {t.id for t in wedge}


def select_front(gs, per_target_flow, anchor_exposure, trace=None):
    """Pick/maintain the committed front with hysteresis. Returns the objective
    dict (``anchor_id``, ``wedge_ids``, ``score``, ``committed_turns``) or None.

    ``per_target_flow``: planet_id -> best capture flow this turn.
    ``anchor_exposure``: callable planet -> orbital-closing exposure.
    """
    global _objective, _challenger_id, _challenger_streak
    if gs.turn == 0:
        reset_front_state()

    scored = {}
    best = None
    for anchor in gs.my_planets:
        result = _score_front(anchor, gs, per_target_flow, anchor_exposure)
        if result is None:
            continue
        scored[anchor.id] = result
        if best is None or result[0] > scored[best][0]:
            best = anchor.id

    action = "hold"
    if best is None:
        _objective = None
        _challenger_id = None
        _challenger_streak = 0
    elif _objective is None or _objective["anchor_id"] not in scored:
        # No objective, lost the springboard, or cleared the region -> (re)select.
        action = "select" if _objective is None else "reselect"
        _adopt(best, scored[best])
    else:
        cur_score, cur_wedge = scored[_objective["anchor_id"]]
        if best != _objective["anchor_id"] and scored[best][0] > cur_score * SWITCH_MARGIN:
            if best == _challenger_id:
                _challenger_streak += 1
            else:
                _challenger_id = best
                _challenger_streak = 1
            if _challenger_streak >= SWITCH_PERSIST:
                action = "switch"
                _adopt(best, scored[best])
            else:
                action = f"challenged(#{best} x{_challenger_streak})"
                _objective.update(score=cur_score, wedge_ids=cur_wedge)
                _objective["committed_turns"] += 1
        else:
            _challenger_id = None
            _challenger_streak = 0
            _objective.update(score=cur_score, wedge_ids=cur_wedge)
            _objective["committed_turns"] += 1

    if trace is not None:
        if _objective is None:
            trace.append(f"[front] action={action} none")
        else:
            trace.append(
                f"[front] anchor=#{_objective['anchor_id']} action={action}"
                f" score={_objective['score']:.1f}"
                f" committed={_objective['committed_turns']}"
                f" wedge={len(_objective['wedge_ids'])}"
            )
    return _objective


def _adopt(anchor_id, result):
    global _objective, _challenger_id, _challenger_streak
    score, wedge_ids = result
    _objective = {"anchor_id": anchor_id, "wedge_ids": wedge_ids,
                  "score": score, "committed_turns": 0}
    _challenger_id = None
    _challenger_streak = 0
