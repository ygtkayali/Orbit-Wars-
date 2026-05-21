"""Per-turn decision trace.

`TurnPlan` aggregates everything the pipeline produced this turn. Its
`explain()` method renders a structured human-readable trace — the
single point of observability for the agent.

Reading order: stage → board summary → objectives → allocation → moves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .allocator import AllocationResult, Launch
from .field import Field, Role
from .scoring import ObjectiveKind, StageWeights
from .stage import Stage


@dataclass(frozen=True)
class TurnPlan:
    turn: int
    player: int
    stage: Stage
    weights: StageWeights
    field: Field
    ranked: list  # list[tuple[Objective, float]]
    allocation: AllocationResult
    moves: list

    def explain(self, top_objectives: int = 10) -> str:
        return _render(self, top_objectives)


def _render(plan: TurnPlan, top_n: int) -> str:
    lines: list[str] = []
    lines.append(f"=== Turn {plan.turn}  player={plan.player}  stage={plan.stage.value}  ===")
    lines.append(_render_pressures(plan.field))
    lines.extend(_render_roles(plan.field))
    lines.append("")
    lines.append(f"-- objectives (top {top_n} of {len(plan.ranked)}) --")
    lines.extend(_render_objectives(plan.ranked, top_n))
    lines.append("")
    lines.append("-- allocation --")
    lines.extend(_render_allocation(plan.allocation, plan.ranked))
    lines.append("")
    lines.append(f"-- moves ({len(plan.moves)}) --")
    lines.extend(_render_moves(plan.moves))
    return "\n".join(lines)


def _render_pressures(field: Field) -> str:
    return (f"ally_total={field.ally_total_strength:.1f}  "
            f"enemy_total={field.enemy_total_strength:.1f}")


def _render_roles(field: Field) -> list[str]:
    out: list[str] = []
    by_role: dict[Role, list[int]] = {}
    for pid, pf in field.by_planet.items():
        by_role.setdefault(pf.role, []).append(pid)
    for role in (Role.BACKLINE, Role.MIDFIELD, Role.FRONTLINE, Role.OUTPOST):
        ids = by_role.get(role, [])
        if not ids:
            continue
        out.append(f"  {role.value:9s} -> {sorted(ids)}")
    return out


def _render_objectives(ranked, top_n: int) -> list[str]:
    out: list[str] = []
    for obj, score in ranked[:top_n]:
        deadline = "inf" if math.isinf(obj.deadline) else f"{obj.deadline:.0f}"
        out.append(
            f"  {_kind_tag(obj.kind):8s}  target={obj.target_id:<3d}  "
            f"prod={obj.production:<2d}  garrison={obj.base_ships:<4d}  "
            f"deadline={deadline:<5s}  score={score:8.1f}"
        )
    return out


def _kind_tag(kind: ObjectiveKind) -> str:
    return {
        ObjectiveKind.CAPTURE: "CAPTURE",
        ObjectiveKind.DEFEND: "DEFEND",
        ObjectiveKind.REINFORCE: "REINFORCE",
    }[kind]


def _render_allocation(result: AllocationResult, ranked) -> list[str]:
    kind_by_target: dict[int, ObjectiveKind] = {
        obj.target_id: obj.kind for obj, _ in ranked
    }
    by_target: dict[int, list[Launch]] = {}
    for L in result.launches:
        by_target.setdefault(L.target_id, []).append(L)
    out: list[str] = []
    for tid in sorted(by_target):
        kind = kind_by_target.get(tid, "?")
        ktag = _kind_tag(kind) if isinstance(kind, ObjectiveKind) else "?"
        parts = [
            f"#{L.source_id}->{L.ships}@eta{L.expected_eta}"
            for L in by_target[tid]
        ]
        status = "OK" if tid in result.satisfied_target_ids else "PARTIAL"
        out.append(f"  {ktag:8s}  target={tid:<3d}  {status:<8s}  " + "  ".join(parts))
    if result.unsatisfied_target_ids - set(by_target):
        skipped = sorted(result.unsatisfied_target_ids - set(by_target))
        out.append(f"  SKIPPED (no feasible supply): {skipped}")
    if not by_target and not result.unsatisfied_target_ids:
        out.append("  (no launches)")
    return out


def _render_moves(moves) -> list[str]:
    out: list[str] = []
    for m in moves:
        sid, angle, ships = m
        deg = math.degrees(angle)
        out.append(f"  src=#{sid:<3d}  ships={ships:<4d}  angle={deg:7.2f}deg")
    return out
