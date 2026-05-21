"""Objective enumeration.

For every turn, build the list of things worth doing — independent of who
might do them. Capture (neutral/enemy planets), Defend (threatened allies),
and Reinforce (stage ships at midfield planets) are the three primitives.

Pressure (sustained regional flow) is deferred until the allocator exists
and we can see whether it emerges from Capture/Reinforce stacking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .field import Field, Role
from .scoring import ObjectiveKind, StageWeights, score
from .threats import gather_threat_waves, threat_deficit


@dataclass(frozen=True)
class Objective:
    kind: ObjectiveKind
    target_id: int
    target_x: float
    target_y: float
    target_radius: float
    production: int
    owner: int
    is_enemy_owned: bool
    base_ships: int        # garrison at target now (Capture) / current defenders (Defend) / current ships (Reinforce)
    deadline: float        # turns until objective expires (math.inf for soft)
    downstream_value: float  # only used for Reinforce; 0 otherwise


_AVG_FLEET_SPEED = 3.0  # rough mid-range fleet_speed; just a deadline scale factor


def _capture_objective(planet, my_planets, player_id: int, turns_remaining: int) -> Objective:
    if my_planets:
        min_d = min(math.hypot(p.x - planet.x, p.y - planet.y) for p in my_planets)
        deadline = min_d / _AVG_FLEET_SPEED
    else:
        deadline = math.inf
    return Objective(
        kind=ObjectiveKind.CAPTURE,
        target_id=planet.id,
        target_x=planet.x,
        target_y=planet.y,
        target_radius=planet.radius,
        production=int(planet.production),
        owner=int(planet.owner),
        is_enemy_owned=(planet.owner != -1 and planet.owner != player_id),
        base_ships=int(planet.ships),
        deadline=deadline,
        downstream_value=0.0,
    )


def _defend_objective(planet, deficit: float, eta: float) -> Objective:
    return Objective(
        kind=ObjectiveKind.DEFEND,
        target_id=planet.id,
        target_x=planet.x,
        target_y=planet.y,
        target_radius=planet.radius,
        production=int(planet.production),
        owner=int(planet.owner),
        is_enemy_owned=False,
        base_ships=int(planet.ships),
        deadline=float(eta) if math.isfinite(eta) else math.inf,
        downstream_value=deficit,  # not used by value() but kept for inspection
    )


def _reinforce_objective(midfield_planet, downstream_value: float) -> Objective:
    return Objective(
        kind=ObjectiveKind.REINFORCE,
        target_id=midfield_planet.id,
        target_x=midfield_planet.x,
        target_y=midfield_planet.y,
        target_radius=midfield_planet.radius,
        production=int(midfield_planet.production),
        owner=int(midfield_planet.owner),
        is_enemy_owned=False,
        base_ships=int(midfield_planet.ships),
        deadline=math.inf,  # always soft
        downstream_value=downstream_value,
    )


def enumerate_objectives(gs, field: Field, weights: StageWeights) -> list[tuple[Objective, float]]:
    """Return [(objective, score)] sorted descending.

    Capture: every neutral and enemy planet.
    Defend: every owned planet whose enemy waves overrun its garrison.
    Reinforce: every midfield planet, valued by best Capture it can stage.
    """
    out: list[tuple[Objective, float]] = []
    turns_remaining = int(gs.turns_remaining)

    capture_objs: list[Objective] = []
    for p in gs.neutral_planets + gs.enemy_planets:
        capture_objs.append(_capture_objective(p, gs.my_planets, gs.player, turns_remaining))

    for p in gs.my_planets:
        waves = gather_threat_waves(p, gs.enemy_fleets,
                                    gs.orbiting_planet_ids, gs.angular_velocity)
        deficit, eta = threat_deficit(p, waves)
        if deficit > 0:
            out.append(_score_pair(_defend_objective(p, deficit, eta), weights, turns_remaining))

    for obj in capture_objs:
        out.append(_score_pair(obj, weights, turns_remaining))

    capture_scores_by_target = {o.target_id: s for o, s in out if o.kind == ObjectiveKind.CAPTURE}
    for p in gs.my_planets:
        pf = field.by_planet[p.id]
        if pf.role != Role.MIDFIELD:
            continue
        best_downstream = _best_unlocked_capture_score(
            p, capture_objs, capture_scores_by_target
        )
        if best_downstream > 0:
            out.append(_score_pair(
                _reinforce_objective(p, best_downstream), weights, turns_remaining
            ))

    out.sort(key=lambda pair: pair[1], reverse=True)
    return out


def _score_pair(obj: Objective, weights: StageWeights, turns_remaining: int):
    return obj, score(obj, weights, turns_remaining)


def _best_unlocked_capture_score(midfield_planet,
                                 capture_objs: list[Objective],
                                 capture_scores: dict[int, float]) -> float:
    """Score of the best nearby Capture that this midfield could *enable*.

    A capture is "unlocked" by reinforcement if doubling the midfield's
    ships would meet that capture's expected demand. If no nearby capture
    crosses that threshold, Reinforce returns 0 -> not emitted (prevents
    ship-shuttling between idle midfields).
    """
    REACH = 45.0
    AVG_FLEET_SPEED = 3.0
    midfield_ships = int(midfield_planet.ships)
    if midfield_ships <= 0:
        return 0.0
    best = 0.0
    for obj in capture_objs:
        d = math.hypot(obj.target_x - midfield_planet.x,
                       obj.target_y - midfield_planet.y)
        if d > REACH:
            continue
        eta = max(1, int(d / AVG_FLEET_SPEED))
        demand_est = obj.base_ships + obj.production * eta + 1
        # Reinforce is only useful if it actually unlocks the capture:
        # midfield ships alone wouldn't suffice, but doubled they would.
        if midfield_ships >= demand_est:
            continue                       # already feasible without reinforce
        if 2 * midfield_ships < demand_est:
            continue                       # even doubled isn't enough
        s = capture_scores.get(obj.target_id, 0.0)
        if s > best:
            best = s
    return best
