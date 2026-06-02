"""Front-objective selection with persistence (Phase 2 of the relay-front plan).

OBSERVE-ONLY: `select_front` computes and logs a chosen *front* each turn but does
not drive any sends. A front is `(anchor, wedge)`: the anchor is one of our planets
that serves as a springboard, the wedge is the region of enemy+neutral planets
reachable behind it. We pick the front to *conquer a side*, not a single planet --
scored by weakness (we locally out-mass them), sustainability (we can keep flowing
support after a breakthrough), and value. The choice persists across turns with
hysteresis so ships could actually accumulate instead of re-scattering every turn.

Later phases route the relay to the chosen anchor, add conversion, and migrate the
anchor forward on capture. None of that happens yet -- this phase only validates
that the selection picks a sane side and stays stable.
"""

from ..analysis import planet_value
from ..geometry import intercept_travel_turns
from ..sources import source_reserve

# Tunables (Phase 2). Wedge = enemy/neutral planets within WEDGE_ETA of the anchor;
# our reachable support force = our planets within SUPPORT_ETA of the anchor.
WEDGE_ETA = 15
SUPPORT_ETA = 20
W_CAP = 4.0            # clamp winnability so one lopsided ratio can't dominate value
SWITCH_MARGIN = 1.4   # challenger must beat current by this factor...
SWITCH_PERSIST = 3    # ...for this many consecutive turns before we switch

# Persistent state (module-level, mirrors posture.py's pattern). Reset on turn 0 and
# via reset_objective_state() for the reused-worker test harness.
_objective = None          # dict: anchor_id, wedge_ids, score, components, committed_turns
_challenger_id = None
_challenger_streak = 0


def reset_objective_state():
    global _objective, _challenger_id, _challenger_streak
    _objective = None
    _challenger_id = None
    _challenger_streak = 0


def _avail(planet, gs, view, source_contexts):
    ctx = source_contexts.get(planet.id) if source_contexts else None
    return max(0.0, planet.ships - source_reserve(planet, gs, view, ctx))


def _eta(src, dst, gs):
    return intercept_travel_turns(
        max(1, int(src.ships)), src.x, src.y, dst.id,
        gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)


def _score_front(anchor, gs, view, source_contexts):
    """Score the front anchored at `anchor`. Returns (score, wedge_ids, components)
    or None when the anchor commands no reachable enemy/neutral region."""
    wedge = [t for t in (gs.enemy_planets + gs.neutral_planets)
             if _eta(anchor, t, gs) <= WEDGE_ETA]
    enemy_wedge = [t for t in wedge if t.owner != -1]
    if not enemy_wedge:
        return None

    # Value: production worth of the region we'd be conquering.
    value = sum(planet_value(t, gs.turns_remaining) for t in wedge)

    # Weakness (winnability): our force that can mass at the anchor vs the rough
    # capture cost of the wedge's enemy planets. >1 means we locally out-mass them.
    our_force = sum(_avail(p, gs, view, source_contexts) for p in gs.my_planets
                    if p.id == anchor.id or _eta(p, anchor, gs) <= SUPPORT_ETA)
    enemy_cost = sum(t.ships + 2.0 * t.production for t in enemy_wedge)
    winnability = min(W_CAP, our_force / max(1.0, enemy_cost))

    # Dominance: how much we already control the wedge's neighborhood (target_security
    # = ally share around the planet). High = enemy is isolated/scattered here.
    dom = sum(view.target_security.get(t.id, 0.5) for t in enemy_wedge) / len(enemy_wedge)

    # Sustainability: production behind the anchor we can resupply from, discounted if
    # the anchor itself is under net threat (a springboard we might lose).
    backing_prod = sum(p.production for p in gs.my_planets
                       if p.id == anchor.id or _eta(p, anchor, gs) <= SUPPORT_ETA)
    tl, _ = view.threat.get(anchor.id, (0.0, None))
    net_threat = max(0.0, tl - view.inbound_friendly.get(anchor.id, 0))
    sustain = backing_prod / (1.0 + 0.1 * net_threat)

    score = value * winnability * (0.5 + dom) * (1.0 + sustain)
    components = {
        "V": value, "W": winnability, "dom": dom, "S": sustain,
        "force": our_force, "cost": enemy_cost, "wedge": len(wedge),
        "enemy_wedge": len(enemy_wedge),
    }
    return score, [t.id for t in enemy_wedge], components


def _best_candidate(gs, view, source_contexts):
    """Highest-scoring front over all our planets as candidate anchors."""
    best = None  # (score, anchor_id, wedge_ids, components)
    for anchor in gs.my_planets:
        scored = _score_front(anchor, gs, view, source_contexts)
        if scored is None:
            continue
        score, wedge_ids, comp = scored
        if best is None or score > best[0]:
            best = (score, anchor.id, wedge_ids, comp)
    return best


def select_front(gs, view, source_contexts, trace=None):
    """Pick/maintain the front objective with hysteresis. OBSERVE-ONLY: returns the
    current objective dict (or None) and logs it; drives no sends."""
    global _objective, _challenger_id, _challenger_streak
    if gs.turn == 0:
        reset_objective_state()

    my_ids = {p.id for p in gs.my_planets}
    candidate = _best_candidate(gs, view, source_contexts)

    action = "hold"
    if candidate is None:
        _objective = None
    elif (_objective is None
          or _objective["anchor_id"] not in my_ids
          or not [eid for eid in _objective["wedge_ids"]
                  if eid in {e.id for e in gs.enemy_planets}]):
        # No objective, lost the springboard, or cleared the region -> (re)select.
        action = "select" if _objective is None else "reselect"
        _objective = _adopt(candidate)
        _challenger_id = None
        _challenger_streak = 0
    else:
        # Recompute the held objective's score from its (still-owned) anchor.
        anchor = gs.planet_by_id[_objective["anchor_id"]]
        cur = _score_front(anchor, gs, view, source_contexts)
        cur_score = cur[0] if cur else 0.0
        cand_score, cand_anchor = candidate[0], candidate[1]
        if cand_anchor != anchor.id and cand_score > cur_score * SWITCH_MARGIN:
            if cand_anchor == _challenger_id:
                _challenger_streak += 1
            else:
                _challenger_id = cand_anchor
                _challenger_streak = 1
            if _challenger_streak >= SWITCH_PERSIST:
                action = "switch"
                _objective = _adopt(candidate)
                _challenger_id = None
                _challenger_streak = 0
            else:
                action = f"challenged(#{cand_anchor} x{_challenger_streak})"
                _objective.update(score=cur_score,
                                  components=cur[2] if cur else _objective["components"])
        else:
            _challenger_id = None
            _challenger_streak = 0
            if cur:
                _objective.update(score=cur_score, wedge_ids=cur[1], components=cur[2])
        _objective["committed_turns"] += 1

    if trace is not None:
        _trace_objective(action, candidate, trace)
    return _objective


def _adopt(candidate):
    score, anchor_id, wedge_ids, comp = candidate
    return {"anchor_id": anchor_id, "wedge_ids": wedge_ids, "score": score,
            "components": comp, "committed_turns": 0}


def _trace_objective(action, candidate, trace):
    if _objective is None:
        cand = f" best=#{candidate[1]}({candidate[0]:.0f})" if candidate else ""
        trace.append(f"[objective] turn-action={action} none{cand}")
        return
    c = _objective["components"]
    trace.append(
        f"[objective] anchor=#{_objective['anchor_id']} action={action}"
        f" score={_objective['score']:.0f} committed={_objective['committed_turns']}"
        f" wedge={len(_objective['wedge_ids'])}e"
        f" V={c['V']:.0f} W={c['W']:.2f} dom={c['dom']:.2f} S={c['S']:.0f}"
        f" (force={c['force']:.0f} cost={c['cost']:.0f})"
    )
