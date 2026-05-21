"""Rate-ordered allocator: process objectives by score/demand, not raw score.

Two phases:

1. Pre-compute, for every objective: per-source ETAs and the *total demand*
   at the closest source's expected arrival turn. Cache it.
2. Sort objectives by rate = score / demand (juice per ship). Walk them in
   that order, drawing from the cheapest feasible source.

The rate ordering is the key change vs. v0: a high-score expensive capture
no longer drains supply before a low-score cheap capture that gets more
value per ship spent. Multi-source coop still happens naturally because
each objective can pull from several sources until its demand is met.

A source is skipped when it equals the target (no self-launch) or when
DEFEND's hard deadline would already have passed by the source's ETA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import intercept_travel_turns
from .scoring import ObjectiveKind
from .schedule import Arrival, ArrivalSchedule
from .threats import gather_threat_waves, required_garrison


@dataclass(frozen=True)
class Launch:
    source_id: int
    target_id: int
    target_x: float
    target_y: float
    target_radius: float
    ships: int
    objective_kind: ObjectiveKind
    expected_eta: int


@dataclass(frozen=True)
class AllocationResult:
    launches: list[Launch]
    satisfied_target_ids: set[int]
    unsatisfied_target_ids: set[int]
    schedule: ArrivalSchedule


def _retention_floor(planet, enemy_fleets,
                     orbiting_planet_ids, angular_velocity) -> int:
    waves = gather_threat_waves(planet, enemy_fleets,
                                orbiting_planet_ids, angular_velocity)
    return int(math.ceil(required_garrison(planet, waves)))


def _capture_demand(target_garrison: int, production: int, eta: int,
                    already_inbound: int) -> int:
    expected_defenders = target_garrison + max(0, production) * max(0, eta)
    return max(0, expected_defenders + 1 - already_inbound)


def _defend_demand(deficit: float, already_inbound: int) -> int:
    return max(0, int(math.ceil(deficit)) - already_inbound)


def _reinforce_demand(target_ships: int, already_inbound: int) -> int:
    target_total = max(20, target_ships * 2)
    return max(0, target_total - target_ships - already_inbound)


def _demand_for(objective, schedule: ArrivalSchedule, eta: int) -> int:
    inbound = schedule.total_by(objective.target_id, deadline=eta)
    if objective.kind == ObjectiveKind.CAPTURE:
        return _capture_demand(objective.base_ships, objective.production, eta, inbound)
    if objective.kind == ObjectiveKind.DEFEND:
        deadline = objective.deadline if math.isfinite(objective.deadline) else eta
        inbound = schedule.total_by(objective.target_id, deadline=deadline)
        return _defend_demand(objective.downstream_value, inbound)
    if objective.kind == ObjectiveKind.REINFORCE:
        return _reinforce_demand(objective.base_ships, inbound)
    return 0


def _eta_from(source, target_x, target_y, target_id,
              planet_by_id, orbiting_planet_ids, angular_velocity,
              ships_used: int) -> int:
    return int(intercept_travel_turns(
        max(1, ships_used),
        source.x, source.y,
        target_id,
        planet_by_id, orbiting_planet_ids, angular_velocity,
    ))


def allocate(gs, ranked_objectives, schedule: ArrivalSchedule | None = None) -> AllocationResult:
    if schedule is None:
        schedule = ArrivalSchedule()

    available: dict[int, int] = {}
    for p in gs.my_planets:
        floor = _retention_floor(p, gs.enemy_fleets,
                                 gs.orbiting_planet_ids, gs.angular_velocity)
        available[p.id] = max(0, int(p.ships) - floor)

    # Phase 1: pre-compute per-source ETAs and initial demand for each objective.
    obj_states = []
    for obj, score in ranked_objectives:
        per_source_eta: dict[int, int] = {}
        for src in gs.my_planets:
            if src.id == obj.target_id:
                continue
            ships_guess = max(1, available.get(src.id, 0) or 1)
            per_source_eta[src.id] = _eta_from(
                src, obj.target_x, obj.target_y, obj.target_id,
                gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
                ships_used=ships_guess,
            )
        if not per_source_eta:
            continue
        first_eta = min(per_source_eta.values())
        demand = _demand_for(obj, schedule, eta=first_eta)
        if demand <= 0:
            continue
        rate = score / max(1, demand)
        obj_states.append({
            "obj": obj,
            "score": score,
            "demand": demand,
            "remaining": demand,
            "rate": rate,
            "etas": per_source_eta,
        })

    # Phase 2: sort by rate (score per ship). Walk objectives in that order.
    obj_states.sort(key=lambda s: s["rate"], reverse=True)


    launches: list[Launch] = []
    satisfied: set[int] = set()
    unsatisfied: set[int] = set()

    for state in obj_states:
        obj = state["obj"]
        etas = state["etas"]

        # Pick sources: hard-cap by deadline only for DEFEND.
        if obj.kind == ObjectiveKind.DEFEND and math.isfinite(obj.deadline):
            feasible_ids = [sid for sid, eta in etas.items()
                            if eta <= obj.deadline and available.get(sid, 0) > 0]
        else:
            feasible_ids = [sid for sid in etas if available.get(sid, 0) > 0]

        if not feasible_ids:
            unsatisfied.add(obj.target_id)
            continue

        feasible_ids.sort(key=lambda sid: etas[sid])

        # CAPTURE: refuse to commit partial ships against a defended target.
        if obj.kind == ObjectiveKind.CAPTURE:
            total_supply = sum(available[sid] for sid in feasible_ids)
            if total_supply < state["remaining"]:
                unsatisfied.add(obj.target_id)
                continue

        for sid in feasible_ids:
            if state["remaining"] <= 0:
                break
            can_send = min(available[sid], state["remaining"])
            if can_send <= 0:
                continue
            launches.append(Launch(
                source_id=sid,
                target_id=obj.target_id,
                target_x=obj.target_x,
                target_y=obj.target_y,
                target_radius=obj.target_radius,
                ships=can_send,
                objective_kind=obj.kind,
                expected_eta=etas[sid],
            ))
            schedule.add(obj.target_id, Arrival(
                source_id=sid,
                ships=can_send,
                arrival_turn=etas[sid],
                planned=True,
            ))
            available[sid] -= can_send
            state["remaining"] -= can_send

        if state["remaining"] <= 0:
            satisfied.add(obj.target_id)
        else:
            unsatisfied.add(obj.target_id)

    return AllocationResult(
        launches=launches,
        satisfied_target_ids=satisfied,
        unsatisfied_target_ids=unsatisfied,
        schedule=schedule,
    )
