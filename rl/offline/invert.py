"""Action inversion + hit-rate gate (RL_ROADMAP Phase-0, "DO FIRST").

A logged move is `[from_planet, angle, ships]`; the RL action schema is
`(source, target, amount)`. `first_hit_planet` recovers the `target` by
forward-simulating the fleet through the same deterministic collision/orbit
predictor the live agent uses, returning the first planet it sweeps.

`hit_rate_report` runs that over every logged launch and reports matched/total
overall, by phase, and by agent, plus amount-bucket coverage. The decision rule
(roadmap): hit-rate >~85% => BC-from-logs is viable and (source, target, amount)
is expressive enough to imitate top play; low => top agents do things the schema
can't express (intercepts / aim-at-empty-space) -> enrich the action space
before BC.

The inversion hot path simulates the launched fleet once and checks every planet
on each swept segment. That preserves the "first swept contact wins" rule without
re-running the same flight once per candidate target.
"""
import math

from .. import config
from .. import geometry
from ..geometry import fleet_speed
from ..masks import resolve_amount
from ..state import GameState
from . import phase

# A logged amount "covers" a bucket if it lands within this tolerance of the
# bucket's resolved ship count (buffer/frac rounding => allow +-1 and 2%).
_AMOUNT_TOL_ABS = 1
_AMOUNT_TOL_REL = 0.02


def first_hit_planet(gs, from_id, angle, ships, max_turns=None):
    """Planet id the fleet first sweeps, or None (hits the sun, leaves bounds,
    or never contacts a planet within `max_turns`).

    `gs` is a `GameState` built from the seat's pre-launch observation; phase
    handling mirrors `aim_angle` (turn-0 launches freeze orbits one tick)."""
    src = gs.planet_by_id.get(from_id)
    if src is None:
        return None

    speed = fleet_speed(ships)
    if max_turns is None:
        # Generous cap: a fleet can cross the board (~2*corner_dist) before we
        # call it a miss; speed >= 1 always.
        max_turns = int(math.ceil(2.0 * config.CORNER_DIST / speed)) + 5

    phase_offset = -1 if gs.turn == 0 else 0

    dx = math.cos(angle)
    dy = math.sin(angle)
    fx = src.x + dx * (src.radius + geometry.LAUNCH_CLEARANCE)
    fy = src.y + dy * (src.radius + geometry.LAUNCH_CLEARANCE)
    pos_cache = geometry.PosCache()
    candidate_ids = list(gs.planet_by_id)

    for turn in range(1, max_turns + 1):
        ph_start = max(0, turn - 1 + phase_offset)
        ph_end = max(0, turn + phase_offset)
        old_fleet = (fx, fy)
        fx += dx * speed
        fy += dy * speed
        new_fleet = (fx, fy)

        for pid in candidate_ids:
            planet = gs.planet_by_id[pid]
            start = geometry._cached_pos(
                pos_cache, pid, ph_start, gs.planet_by_id,
                gs.orbiting_planet_ids, gs.angular_velocity,
                gs.comet_groups, gs.comet_planet_ids)
            end = geometry._cached_pos(
                pos_cache, pid, ph_end, gs.planet_by_id,
                gs.orbiting_planet_ids, gs.angular_velocity,
                gs.comet_groups, gs.comet_planet_ids)
            if start is None or end is None:
                continue
            if geometry.swept_circle_hit(
                    old_fleet, new_fleet, start, end, planet.radius):
                if pid == from_id:
                    return None
                return pid
        if geometry.crosses_sun(
                old_fleet[0], old_fleet[1], new_fleet[0], new_fleet[1]):
            return None
    return None


def _covered_buckets(gs, src, tgt, ships, available):
    """Names of amount buckets whose resolved ship count matches `ships`."""
    hits = []
    for b, name in enumerate(config.AMOUNT_BUCKETS):
        resolved = resolve_amount(gs, src, tgt, b, available)
        if resolved <= 0:
            continue
        tol = max(_AMOUNT_TOL_ABS, _AMOUNT_TOL_REL * ships)
        if abs(resolved - ships) <= tol:
            hits.append(name)
    return hits


def hit_rate_report(records, verbose=False):
    """Invert every logged move in `records` (from `episodes.iter_records`).

    Returns a nested-dict report; `verbose` also prints a formatted summary.
    Each record may contain multiple launches; same-source launches in a turn
    are processed in order with availability decremented (amount coverage)."""
    def _bucket():
        return {"matched": 0, "total": 0}

    overall = _bucket()
    by_phase = {}
    by_agent = {}
    amount_total = 0           # matched moves we attempted to bucket
    amount_covered = 0         # matched moves within tol of some bucket
    bucket_hist = {name: 0 for name in config.AMOUNT_BUCKETS}
    bucket_hist["_uncovered"] = 0
    comet_targets = 0          # matched onto a comet planet (not a real target)

    for rec in records:
        action = rec.get("action") or []
        if not action:
            continue
        gs = GameState(rec["obs"])
        ph = phase.game_phase(gs)
        agent = rec.get("agent")
        committed = {}

        for mv in action:
            if not mv or len(mv) < 3:
                continue
            from_id = int(mv[0])
            angle = float(mv[1])
            ships = int(mv[2])

            overall["total"] += 1
            by_phase.setdefault(ph, _bucket())["total"] += 1
            by_agent.setdefault(agent, _bucket())["total"] += 1

            pid = first_hit_planet(gs, from_id, angle, ships)
            if pid is None:
                continue

            overall["matched"] += 1
            by_phase[ph]["matched"] += 1
            by_agent[agent]["matched"] += 1

            if pid in gs.comet_planet_ids:
                comet_targets += 1

            # amount-bucket coverage
            src = gs.planet_by_id.get(from_id)
            tgt = gs.planet_by_id.get(pid)
            if src is not None and tgt is not None:
                avail = int(src.ships) - committed.get(from_id, 0)
                committed[from_id] = committed.get(from_id, 0) + ships
                if avail > 0:
                    amount_total += 1
                    covered = _covered_buckets(gs, src, tgt, ships, avail)
                    if covered:
                        amount_covered += 1
                        for name in covered:
                            bucket_hist[name] += 1
                    else:
                        bucket_hist["_uncovered"] += 1

    report = {
        "overall": overall,
        "by_phase": by_phase,
        "by_agent": by_agent,
        "amount": {
            "total": amount_total,
            "covered": amount_covered,
            "bucket_hist": bucket_hist,
        },
        "comet_targets": comet_targets,
    }
    if verbose:
        _print_report(report)
    return report


def _rate(d):
    return d["matched"] / d["total"] if d["total"] else 0.0


def _print_report(report):
    o = report["overall"]
    print(f"\n=== Action-inversion hit-rate ===")
    print(f"overall: {o['matched']}/{o['total']}  ({_rate(o):.1%})")

    print("by phase (state-derived):")
    for ph in phase.PHASES:
        if ph in report["by_phase"]:
            d = report["by_phase"][ph]
            print(f"  {ph:8} {d['matched']:5}/{d['total']:<5} ({_rate(d):.1%})")

    print("by agent:")
    for agent, d in sorted(report["by_agent"].items(),
                           key=lambda kv: -kv[1]["total"]):
        print(f"  {str(agent):20} {d['matched']:5}/{d['total']:<5} ({_rate(d):.1%})")

    a = report["amount"]
    cov = a["covered"] / a["total"] if a["total"] else 0.0
    print(f"amount-bucket coverage: {a['covered']}/{a['total']} ({cov:.1%}) "
          f"within tol of some bucket")
    for name, n in a["bucket_hist"].items():
        if n:
            print(f"  {name:22} {n}")
    if report["comet_targets"]:
        print(f"note: {report['comet_targets']} matches landed on a comet "
              f"(not a real (source,target) edge)")

    # gate window = conflict phases (expansion launches at empty space are not
    # the BC-relevant decisions)
    cm = sum(report["by_phase"].get(ph, {}).get("matched", 0) for ph in phase.CONFLICT_PHASES)
    ct = sum(report["by_phase"].get(ph, {}).get("total", 0) for ph in phase.CONFLICT_PHASES)
    gate = cm / ct if ct else _rate(o)
    print(f"\ngate: conflict-phase hit-rate {cm}/{ct} = {gate:.1%} "
          f"({'OK (>=85%) -> BC-from-logs viable' if gate >= 0.85 else 'LOW -> enrich action space before BC'})")


if __name__ == "__main__":
    import argparse

    from . import episodes

    ap = argparse.ArgumentParser(description="Action-inversion hit-rate gate")
    ap.add_argument("folder", help="folder of *.json episode replays")
    ap.add_argument("--agent", default=None, help="filter to one TeamName")
    args = ap.parse_args()

    recs = episodes.iter_records(args.folder, agent_filter=args.agent,
                                 drop_draws=False, actions_only=True)
    hit_rate_report(recs, verbose=True)
