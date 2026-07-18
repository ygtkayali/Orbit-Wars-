#!/usr/bin/env python3
"""
Episode replay parser for Orbit Wars — N-player FFA edition.

Usage:
    python episode_parser.py <episode.json>
    python episode_parser.py <episode.json> <agent-log.json>
    python episode_parser.py <episode.json> --my-player 2
    python episode_parser.py <episode.json> <agent-log.json> --full
    python episode_parser.py <episode.json> --json
"""

import json
import math
import argparse
import os
import re
from dataclasses import dataclass
from collections import defaultdict

# ── constants ─────────────────────────────────────────────────────────────────
SUN_X, SUN_Y    = 50.0, 50.0
MAX_FLEET_SPEED = 6.0
EARLY_END, MID_END = 100, 350
SLOW_TURN_MS       = 50.0
ORBIT_MOVE_THRESHOLD = 0.05   # pixels/turn — planets moving less than this are static
TRICKLE_WINDOW     = 20       # turns — window for repeated-attack detection
TRICKLE_MIN        = 3        # minimum launches in window to flag as a trickle


# ── raw tuple accessors ───────────────────────────────────────────────────────
# Planet: [id, owner, x, y, radius, ships, production]
def p_id(p):    return p[0]
def p_owner(p): return p[1]
def p_x(p):     return p[2]
def p_y(p):     return p[3]
def p_r(p):     return p[4]
def p_ships(p): return p[5]
def p_prod(p):  return p[6]

# Fleet: [fleet_id, owner, x, y, angle, source_planet_id, ships]
def f_id(f):    return f[0]
def f_owner(f): return f[1]
def f_x(f):     return f[2]
def f_y(f):     return f[3]
def f_angle(f): return f[4]
def f_src(f):   return f[5]
def f_ships(f): return f[6]


def _fleet_speed(num_ships: int) -> float:
    if num_ships <= 1:
        return 1.0
    return min(MAX_FLEET_SPEED, 1.0 + (MAX_FLEET_SPEED - 1.0) * (math.log(num_ships) / math.log(1000)) ** 1.5)


def _stage(turn: int) -> str:
    if turn < EARLY_END:
        return "early"
    if turn < MID_END:
        return "mid"
    return "late"


def _plabel(pid: int, my_player: int | None) -> str:
    return f"P{pid}[ME]" if pid == my_player else f"P{pid}"


def _owner_label(owner: int, my_player: int | None) -> str:
    if owner == -1:
        return "neutral"
    return _plabel(owner, my_player)


def _outcome_label(rewards: list, my_player: int | None = None) -> str:
    if not rewards or all(r is None for r in rewards):
        return "unknown"
    max_r = max(r for r in rewards if r is not None)
    winners = [i for i, r in enumerate(rewards) if r == max_r]
    winner_str = ", ".join(f"P{w}" for w in winners)
    base = f"P{winners[0]} wins" if len(winners) == 1 else f"DRAW ({winner_str})"
    if my_player is not None:
        prefix = "WIN" if my_player in winners else "LOSS"
        return f"{prefix} — {base}"
    return base


def _action_count(action) -> int:
    if action is None:
        return 0
    if isinstance(action, list):
        return len(action)
    return 1


# ── data structures ───────────────────────────────────────────────────────────
@dataclass
class LaunchEvent:
    turn: int
    player: int
    from_planet: int
    ships: int
    angle: float
    target_planet: int | None
    stage: str


@dataclass
class ArrivalEvent:
    turn: int
    fleet_id_: int
    player: int
    target_planet: int | None
    ships: int
    outcome: str      # "captured" | "reinforced" | "repelled" | "unknown"
    ships_after: int


@dataclass
class OwnershipChange:
    turn: int
    planet_id_: int
    production: int
    old_owner: int
    new_owner: int
    ships_remaining: int


@dataclass
class EliminationEvent:
    turn: int
    player: int


@dataclass
class TurnSnapshot:
    turn: int
    player_ships: dict        # player_id → total ships (planet + fleet)
    player_planets: dict      # player_id → planet count
    player_fleet_ships: dict  # player_id → ships in transit
    player_production: dict   # player_id → total production rate
    neutral_planets: int


@dataclass
class TurnSummary:
    turn: int
    actions: dict             # player_id → raw action list
    action_counts: dict       # player_id → number of submitted moves
    player_ships: dict        # player_id → total ships (planet + fleet)
    player_planets: dict      # player_id → planet count
    player_fleet_ships: dict  # player_id → ships in transit
    player_fleet_counts: dict # player_id → active fleet count
    player_production: dict   # player_id → total production rate
    neutral_planets: int
    active_fleets: int


@dataclass
class AgentTurnLog:
    turn: int
    duration_s: float
    stdout: str
    stderr: str


# ── orbit helpers ─────────────────────────────────────────────────────────────
def _detect_orbiting_planets(steps: list) -> set[int]:
    """Return planet IDs that visibly move between two consecutive steps.

    Steps 0 and 1 are identical in Kaggle replays (the env duplicates the
    initial observation), so we compare steps 1 and 2 instead.
    """
    if len(steps) < 3:
        return set()
    obs0 = steps[1][0]["observation"]
    obs1 = steps[2][0]["observation"]
    pos0 = {p_id(p): (p_x(p), p_y(p)) for p in obs0["planets"]}
    pos1 = {p_id(p): (p_x(p), p_y(p)) for p in obs1["planets"]}
    orbiting = set()
    for pid, (x0, y0) in pos0.items():
        if pid in pos1:
            x1, y1 = pos1[pid]
            if math.hypot(x1 - x0, y1 - y0) > ORBIT_MOVE_THRESHOLD:
                orbiting.add(pid)
    return orbiting


# ── trajectory target resolution ──────────────────────────────────────────────
def _resolve_target(fx: float, fy: float, angle: float, num_ships: int,
                    planets: list,
                    angular_velocity: float = 0.0,
                    orbiting_pids: set | None = None) -> int | None:
    """
    Resolve a fleet's heading to a planet ID.

    For orbiting planets the fleet was aimed at the planet's *future* position,
    not its current one.  We use ray-orbit-circle intersection to estimate the
    ETA, project the planet forward, and then run the standard cross-product
    proximity check against that projected position.

    Tiebreaker logic: orbiting matches (projected) are preferred over static
    matches because the projected position is precise.  Among orbiting matches
    we pick the nearest (smallest dot); among static matches we pick the
    farthest (largest dot, preserving original behaviour for static games).
    """
    dx, dy = math.cos(angle), math.sin(angle)
    # Track orbit and static matches separately
    best_orbit_pid, best_orbit_dot = None, float("inf")
    best_static_pid, best_static_dot = None, -1.0

    for p in planets:
        px, py   = p_x(p), p_y(p)
        is_orbit = bool(orbiting_pids and p_id(p) in orbiting_pids and angular_velocity != 0.0)

        if is_orbit:
            orb_r = math.hypot(px - SUN_X, py - SUN_Y)
            ex, ey = fx - SUN_X, fy - SUN_Y
            b    = 2.0 * (ex * dx + ey * dy)
            c    = ex * ex + ey * ey - orb_r * orb_r
            disc = b * b - 4.0 * c
            if disc < 0.0:
                continue
            root   = math.sqrt(disc)
            t_near = (-b - root) * 0.5
            t_far  = (-b + root) * 0.5
            t_int  = t_far if t_near < 0.0 else t_near
            if t_int <= 0.0:
                continue
            eta   = t_int / _fleet_speed(num_ships)
            theta = math.atan2(py - SUN_Y, px - SUN_X) + angular_velocity * eta
            px    = SUN_X + orb_r * math.cos(theta)
            py    = SUN_Y + orb_r * math.sin(theta)

        to_x  = px - fx
        to_y  = py - fy
        dot   = to_x * dx + to_y * dy
        cross = abs(to_x * dy - to_y * dx)
        if dot <= 0 or cross >= p_r(p) + 2.0:
            continue

        if is_orbit:
            if dot < best_orbit_dot:           # nearest orbiting match wins
                best_orbit_dot = dot
                best_orbit_pid = p_id(p)
        else:
            if dot > best_static_dot:          # farthest static match wins
                best_static_dot = dot
                best_static_pid = p_id(p)

    # Orbiting match takes priority when present
    return best_orbit_pid if best_orbit_pid is not None else best_static_pid


# ── agent log parser ──────────────────────────────────────────────────────────
def parse_agent_log(path: str) -> list[AgentTurnLog]:
    """Load a competition agent execution log (<episode_id>-<player>.json)."""
    with open(path) as fh:
        raw = json.load(fh)
    result = []
    for t, entry in enumerate(raw):
        e = entry[0]
        result.append(AgentTurnLog(
            turn=t,
            duration_s=e.get("duration", 0.0),
            stdout=e.get("stdout", ""),
            stderr=e.get("stderr", ""),
        ))
    return result


def _detect_my_player_from_log(log_path: str) -> int | None:
    """Extract player index from filename pattern `...-N.json`."""
    m = re.search(r"-(\d+)\.json$", os.path.basename(log_path))
    return int(m.group(1)) if m else None


# ── parser ────────────────────────────────────────────────────────────────────
def parse_episode(path: str, my_player: int | None = None) -> dict:
    with open(path) as fh:
        ep = json.load(fh)

    steps       = ep["steps"]
    config      = ep.get("configuration", {})
    rewards     = ep.get("rewards", [])
    statuses    = ep.get("statuses", [])
    num_players = len(rewards)
    players     = list(range(num_players))

    angular_velocity = steps[0][0]["observation"].get("angular_velocity", 0.0)
    orbiting_pids    = _detect_orbiting_planets(steps)

    launches: list[LaunchEvent]           = []
    arrivals: list[ArrivalEvent]          = []
    ownership_changes: list[OwnershipChange] = []
    eliminations: list[EliminationEvent]  = []
    snapshots: list[TurnSnapshot]         = []
    turn_summaries: list[TurnSummary]     = []

    active_fleets: dict[int, dict]        = {}
    prev_owners: dict[int, int]           = {}
    prev_planet_counts: dict[int, int]    = {p: -1 for p in players}
    initial_obs                           = steps[0][0]["observation"]
    planet_ships_at_turn: dict[int, dict[int, int]] = {}
    planet_states_at_turn: dict[int, dict[int, list]] = {}

    for t, step in enumerate(steps):
        obs     = step[0]["observation"]
        planets = obs["planets"]
        fleets  = obs["fleets"]
        planet_map = {p_id(p): p for p in planets}
        planet_ships_at_turn[t] = {p_id(p): p_ships(p) for p in planets}
        planet_states_at_turn[t] = {p_id(p): list(p) for p in planets}
        actions = {
            p: (step[p].get("action") if p < len(step) and isinstance(step[p], dict) else None)
            for p in players
        }

        # ownership changes
        old_owners = dict(prev_owners)
        cur_owners = {p_id(p): p_owner(p) for p in planets}
        changes_this_turn: dict[int, OwnershipChange] = {}
        if prev_owners:
            for pid, owner in cur_owners.items():
                old = prev_owners.get(pid)
                if old is not None and old != owner:
                    pl = planet_map[pid]
                    change = OwnershipChange(
                        turn=t, planet_id_=pid, production=p_prod(pl),
                        old_owner=old, new_owner=owner, ships_remaining=p_ships(pl),
                    )
                    ownership_changes.append(change)
                    changes_this_turn[pid] = change
        prev_owners = cur_owners

        # fleet arrivals — fleets that vanished since last turn
        cur_fleet_ids = {f_id(f) for f in fleets}
        for fid, meta in list(active_fleets.items()):
            if fid not in cur_fleet_ids:
                tpid = meta.get("target")
                if tpid is not None and tpid in planet_map:
                    tp = planet_map[tpid]
                    change = changes_this_turn.get(tpid)
                    old_owner = old_owners.get(tpid)
                    if change is not None and change.new_owner == meta["owner"]:
                        outcome = "captured"
                    elif old_owner == meta["owner"] and p_owner(tp) == meta["owner"]:
                        outcome = "reinforced"
                    else:
                        outcome = "repelled"
                    ships_after = p_ships(tp)
                else:
                    outcome, ships_after = "unknown", 0
                arrivals.append(ArrivalEvent(
                    turn=t, fleet_id_=fid, player=meta["owner"],
                    target_planet=tpid, ships=meta["ships"],
                    outcome=outcome, ships_after=ships_after,
                ))
                del active_fleets[fid]

        # new fleets → launch events (orbit-aware target resolution)
        for fl in fleets:
            fid = f_id(fl)
            if fid not in active_fleets:
                tpid = _resolve_target(
                    f_x(fl), f_y(fl), f_angle(fl), f_ships(fl), planets,
                    angular_velocity, orbiting_pids,
                )
                active_fleets[fid] = {
                    "owner": f_owner(fl), "src": f_src(fl),
                    "ships": f_ships(fl), "target": tpid,
                }
                launches.append(LaunchEvent(
                    turn=t, player=f_owner(fl), from_planet=f_src(fl),
                    ships=f_ships(fl), angle=f_angle(fl),
                    target_planet=tpid, stage=_stage(t),
                ))

        # per-player counts
        p_ships_map: dict[int, int]  = {}
        p_planets_map: dict[int, int] = {}
        p_fleet_map: dict[int, int]  = {}
        p_fleet_count_map: dict[int, int] = {}
        p_prod_map: dict[int, int]   = {}
        for p in players:
            planet_ships = sum(p_ships(pl) for pl in planets if p_owner(pl) == p)
            fleet_ships  = sum(f_ships(fl) for fl in fleets  if f_owner(fl) == p)
            p_ships_map[p]   = planet_ships + fleet_ships
            p_planets_map[p] = sum(1 for pl in planets if p_owner(pl) == p)
            p_fleet_map[p]   = fleet_ships
            p_fleet_count_map[p] = sum(1 for fl in fleets if f_owner(fl) == p)
            p_prod_map[p]    = sum(p_prod(pl) for pl in planets if p_owner(pl) == p)

        for p in players:
            if (p_planets_map[p] == 0
                    and prev_planet_counts.get(p, -1) > 0
                    and not any(e.player == p for e in eliminations)):
                eliminations.append(EliminationEvent(turn=t, player=p))

        prev_planet_counts = p_planets_map

        snapshots.append(TurnSnapshot(
            turn=t,
            player_ships=p_ships_map,
            player_planets=p_planets_map,
            player_fleet_ships=p_fleet_map,
            player_production=p_prod_map,
            neutral_planets=sum(1 for pl in planets if p_owner(pl) == -1),
        ))
        turn_summaries.append(TurnSummary(
            turn=t,
            actions=actions,
            action_counts={p: _action_count(actions.get(p)) for p in players},
            player_ships=p_ships_map,
            player_planets=p_planets_map,
            player_fleet_ships=p_fleet_map,
            player_fleet_counts=p_fleet_count_map,
            player_production=p_prod_map,
            neutral_planets=sum(1 for pl in planets if p_owner(pl) == -1),
            active_fleets=len(fleets),
        ))

    never_arrived_ships = {
        p: sum(m["ships"] for m in active_fleets.values() if m["owner"] == p)
        for p in players
    }

    return {
        "meta": {
            "id":               ep.get("id"),
            "turns":            len(steps),
            "rewards":          rewards,
            "statuses":         statuses,
            "config":           config,
            "num_players":      num_players,
            "my_player":        my_player,
            "angular_velocity": angular_velocity,
            "orbiting_pids":    sorted(orbiting_pids),
        },
        "initial_obs":           initial_obs,
        "launches":              launches,
        "arrivals":              arrivals,
        "ownership_changes":     ownership_changes,
        "eliminations":          eliminations,
        "snapshots":             snapshots,
        "turn_summaries":        turn_summaries,
        "planet_ships_at_turn":  planet_ships_at_turn,
        "planet_states_at_turn": planet_states_at_turn,
        "never_arrived_ships":   never_arrived_ships,
    }


# ── report helpers ────────────────────────────────────────────────────────────
def _timeline_table(snapshots: list[TurnSnapshot], turns: list[int],
                    my_player: int | None = None) -> str:
    if not snapshots:
        return ""
    players  = sorted(snapshots[0].player_ships.keys())
    col_hdrs = [f"{_plabel(p, my_player)}:s(pl)" for p in players]
    col_ws   = [max(10, len(h)) for h in col_hdrs]

    hdr_parts = [f"{'Turn':>5}"]
    for h, w in zip(col_hdrs, col_ws):
        hdr_parts.append(f"{h:>{w}}")
    if len(players) == 2:
        hdr_parts.append(f"{'Δships':>8}")
    hdr_parts.append(f"{'Neutral':>7}")
    hdr = "  ".join(hdr_parts)

    rows = [hdr, "-" * len(hdr)]
    for t in turns:
        if t >= len(snapshots):
            continue
        s     = snapshots[t]
        vals  = [s.player_ships.get(p, 0) for p in players]
        parts = [f"{s.turn:>5}"]
        for p, sv, w in zip(players, vals, col_ws):
            cell = f"{sv}({s.player_planets.get(p, 0)})"
            parts.append(f"{cell:>{w}}")
        if len(players) == 2:
            delta = vals[0] - vals[1]
            parts.append(f"{delta:>+8}")
        parts.append(f"{s.neutral_planets:>7}")
        rows.append("  ".join(parts))
    return "\n".join(rows)


def _stage_breakdown(launches: list[LaunchEvent], players: list[int],
                     my_player: int | None = None) -> str:
    rows = []
    for sg in ("early", "mid", "late"):
        rows.append(f"  {sg.upper()}")
        for p in players:
            lp = [l for l in launches if l.stage == sg and l.player == p]
            rows.append(
                f"    {_plabel(p, my_player)}: {len(lp):3d} launches  "
                f"({sum(l.ships for l in lp):6d} ships)"
            )
    return "\n".join(rows)


def _arrival_efficiency(arrivals: list[ArrivalEvent], players: list[int],
                        my_player: int | None = None,
                        never_arrived_ships: dict | None = None) -> list[str]:
    lines = []
    for p in players:
        pa = [a for a in arrivals if a.player == p]
        if not pa:
            continue
        total = len(pa)
        cap   = [a for a in pa if a.outcome == "captured"]
        rep   = [a for a in pa if a.outcome == "repelled"]
        reinf = [a for a in pa if a.outcome == "reinforced"]
        cap_r = 100 * len(cap) / total if total else 0
        lost  = sum(a.ships for a in rep)
        never = (never_arrived_ships or {}).get(p, 0)
        never_str = f"  never_arrived={never}" if never else ""
        lines.append(
            f"  {_plabel(p, my_player)}: {total} arrivals  "
            f"captured={len(cap)} ({cap_r:.0f}%)  "
            f"reinforced={len(reinf)}  "
            f"repelled={len(rep)} ({lost} ships wasted)"
            f"{never_str}"
        )
    return lines


def _early_expansion(snapshots: list[TurnSnapshot],
                     ownership_changes: list[OwnershipChange],
                     initial_obs: dict, players: list[int],
                     my_player: int | None = None) -> list[str]:
    lines = []

    # First turn each player reached N planets
    for n in (3, 4, 5, 6):
        parts = []
        for p in players:
            for s in snapshots:
                if s.player_planets.get(p, 0) >= n:
                    parts.append(f"{_plabel(p, my_player)} turn {s.turn}")
                    break
            else:
                parts.append(f"{_plabel(p, my_player)} never")
        lines.append(f"  First to {n} planets: " + "  |  ".join(parts))

    # First prod≥5 capture per player
    first_prod5: dict[int, tuple | None] = {p: None for p in players}
    for c in sorted(ownership_changes, key=lambda x: x.turn):
        if c.new_owner in players and first_prod5[c.new_owner] is None and c.production >= 5:
            first_prod5[c.new_owner] = (c.turn, c.planet_id_)
    parts = []
    for p in players:
        info = first_prod5[p]
        parts.append(f"{_plabel(p, my_player)} " + (f"turn {info[0]} (#{info[1]})" if info else "never"))
    lines.append("  First prod≥5 capture: " + "  |  ".join(parts))

    # Production rate at key turns
    for threshold, label in ((min(EARLY_END, len(snapshots)) - 1, f"turn {EARLY_END}"),):
        if threshold < 0:
            continue
        s     = snapshots[threshold]
        parts = [f"{_plabel(p, my_player)} prod={s.player_production.get(p, 0)}" for p in players]
        lines.append(f"  Production at {label}: " + "  |  ".join(parts))

    return lines


def _ship_lead_changes(snapshots: list[TurnSnapshot], players: list[int],
                       my_player: int | None = None) -> list[str]:
    if len(players) != 2:
        return []
    p0, p1      = players[0], players[1]
    prev_leader = None
    changes     = []
    for s in snapshots:
        s0, s1 = s.player_ships.get(p0, 0), s.player_ships.get(p1, 0)
        leader = p0 if s0 >= s1 else p1
        if leader != prev_leader:
            delta = abs(s0 - s1)
            changes.append(
                f"  Turn {s.turn:>4}: {_plabel(leader, my_player)} takes lead  "
                f"({s0} vs {s1}, Δ={delta})"
            )
            prev_leader = leader
    return changes or ["  No lead changes."]


def _planet_contention(ownership_changes: list[OwnershipChange],
                       orbiting_pids: list[int],
                       my_player: int | None = None) -> list[str]:
    changes_per: dict[int, list] = defaultdict(list)
    for c in ownership_changes:
        if c.new_owner != -1:
            changes_per[c.planet_id_].append(c)
    contested = [(pid, cs) for pid, cs in changes_per.items() if len(cs) >= 3]
    if not contested:
        return ["  None."]
    lines = []
    for pid, cs in sorted(contested, key=lambda x: -len(x[1])):
        tag  = "○" if pid in orbiting_pids else " "
        hist = " → ".join(_owner_label(c.new_owner, my_player) for c in cs)
        lines.append(f"  {tag}#{pid} (prod={cs[0].production}): {len(cs)} captures  {hist}")
    return lines


def _trickle_attacks(launches: list[LaunchEvent],
                     planet_ships_at_turn: dict[int, dict[int, int]],
                     my_player: int | None = None) -> list[str]:
    """Flag repeated underpowered attacks on the same target within TRICKLE_WINDOW turns."""
    by_key: dict[tuple, list] = defaultdict(list)
    for l in launches:
        if l.target_planet is None:
            continue
        garrison = planet_ships_at_turn.get(l.turn, {}).get(l.target_planet, 0)
        if l.ships < garrison:
            by_key[(l.player, l.target_planet)].append(l)

    trickles = []
    for (player, target), ls in by_key.items():
        ls_sorted = sorted(ls, key=lambda x: x.turn)
        i = 0
        while i < len(ls_sorted):
            window = [ls_sorted[i]]
            j = i + 1
            while j < len(ls_sorted) and ls_sorted[j].turn - ls_sorted[i].turn <= TRICKLE_WINDOW:
                window.append(ls_sorted[j])
                j += 1
            if len(window) >= TRICKLE_MIN:
                trickles.append((player, target, window))
                i = j
            else:
                i += 1

    if not trickles:
        return ["  None detected."]
    lines = []
    for player, target, window in sorted(trickles, key=lambda x: -len(x[2])):
        total = sum(l.ships for l in window)
        span  = f"turns {window[0].turn}–{window[-1].turn}"
        lines.append(
            f"  {_plabel(player, my_player)} → #{target}: "
            f"{len(window)}× in {span}  ({total} ships total)"
        )
    return lines


def _launch_type(launch: LaunchEvent, planet_states_at_turn: dict) -> str:
    """'reinforce' if target was owned by the launching player at launch time, else 'attack'."""
    if launch.target_planet is None:
        return "unknown"
    state = planet_states_at_turn.get(launch.turn, {}).get(launch.target_planet)
    if state is None:
        return "unknown"
    return "reinforce" if p_owner(state) == launch.player else "attack"


def _launch_mix(launches: list[LaunchEvent], planet_states_at_turn: dict,
                players: list[int], my_player: int | None = None) -> list[str]:
    """Attack vs own-planet-reinforce breakdown by stage and 30-turn windows."""
    lines = []

    # by stage
    for p in players:
        pl = [l for l in launches if l.player == p]
        if not pl:
            continue
        lines.append(f"  {_plabel(p, my_player)}:")
        for sg in ("early", "mid", "late"):
            sg_l = [l for l in pl if l.stage == sg]
            if not sg_l:
                continue
            atk = [l for l in sg_l if _launch_type(l, planet_states_at_turn) == "attack"]
            rnf = [l for l in sg_l if _launch_type(l, planet_states_at_turn) == "reinforce"]
            n   = len(atk) + len(rnf)
            pct = f"{100 * len(atk) // n}% atk" if n else "—"
            lines.append(
                f"    {sg.upper():5s}: attack={len(atk):3d} ({sum(l.ships for l in atk):5d}s)  "
                f"reinforce={len(rnf):3d} ({sum(l.ships for l in rnf):5d}s)  {pct}"
            )

    # by 30-turn window for each player — highlights intra-stage shifts
    all_turns = [l.turn for l in launches]
    if not all_turns:
        return lines
    max_turn  = max(all_turns)
    window    = 30
    windows   = list(range(0, max_turn + window, window))

    lines.append("")
    for p in players:
        pl = [l for l in launches if l.player == p]
        if not pl:
            continue
        lines.append(f"  {_plabel(p, my_player)} by {window}-turn window:")
        prev_pct: int | None = None
        for w in windows:
            wl = [l for l in pl if w <= l.turn < w + window]
            if not wl:
                continue
            atk = [l for l in wl if _launch_type(l, planet_states_at_turn) == "attack"]
            rnf = [l for l in wl if _launch_type(l, planet_states_at_turn) == "reinforce"]
            n   = len(atk) + len(rnf)
            pct = 100 * len(atk) // n if n else 100
            flag = ""
            if prev_pct is not None and prev_pct - pct >= 30:
                flag = "  ◄ shift"
            elif pct < 50:
                flag = "  ◄ reinf-dominant"
            lines.append(
                f"    t={w:3d}–{w+window-1:3d}: attack={len(atk):3d} ({sum(l.ships for l in atk):5d}s)  "
                f"reinforce={len(rnf):3d} ({sum(l.ships for l in rnf):5d}s)  {pct}%{flag}"
            )
            prev_pct = pct
    return lines


def _cooperative_strikes(launches: list[LaunchEvent], planet_ships_at_turn: dict,
                         players: list[int], my_player: int | None = None) -> list[str]:
    """Detect ≥2 sources from the same player hitting the same target on the same turn."""
    groups: dict = defaultdict(list)
    for l in launches:
        if l.target_planet is not None:
            groups[(l.player, l.turn, l.target_planet)].append(l)

    strikes = sorted(
        [(k, v) for k, v in groups.items() if len(v) >= 2],
        key=lambda x: (-len(x[1]), x[0][1]),
    )
    if not strikes:
        return ["  None detected."]

    summary: dict[int, dict] = {p: {"total": 0, "powered": 0} for p in players}
    lines = []
    for (player, turn, target), group in strikes[:25]:
        total_ships = sum(l.ships for l in group)
        garrison    = planet_ships_at_turn.get(turn, {}).get(target, 0)
        powered     = total_ships > garrison
        summary[player]["total"] += 1
        if powered:
            summary[player]["powered"] += 1
        tag = "ok" if powered else "UP"
        lines.append(
            f"  {_plabel(player, my_player)} → #{target:<3} t={turn:3d}: "
            f"{len(group)}src  {total_ships:4d}s  garr={garrison:<4d}  [{tag}]"
        )
    if len(strikes) > 25:
        lines.append(f"  ... ({len(strikes) - 25} more not shown)")

    lines.append("")
    for p in players:
        s = summary[p]
        if s["total"] > 0:
            lines.append(
                f"  {_plabel(p, my_player)}: {s['total']} coop strikes  "
                f"({s['powered']} powered / {s['total'] - s['powered']} underpowered)"
            )
    return lines


def _finish_sources_for_turn(data: dict, turn: int, leader: int, victim: int, limit: int = 5) -> list[tuple]:
    planet_states = data.get("planet_states_at_turn", {}).get(turn, {})
    if not planet_states:
        return []
    leader_planets = [p for p in planet_states.values() if p_owner(p) == leader]
    victim_planets = [p for p in planet_states.values() if p_owner(p) == victim]
    options = []
    for target in victim_planets:
        for src in leader_planets:
            dist = math.hypot(p_x(src) - p_x(target), p_y(src) - p_y(target))
            eta = max(1, math.ceil(dist / _fleet_speed(max(1, p_ships(src)))))
            projected_garrison = p_ships(target) + p_prod(target) * eta
            margin = p_ships(src) - projected_garrison - 1
            if margin <= 0:
                continue
            options.append((
                margin, dist, eta,
                p_id(src), p_ships(src),
                p_id(target), p_ships(target), p_prod(target),
            ))
    return sorted(options, key=lambda x: (-x[0], x[1]))[:limit]


def _finish_stall_windows(data: dict, min_window: int = 5) -> list[dict]:
    summaries = data.get("turn_summaries", [])
    if not summaries or data["meta"].get("num_players") != 2:
        return []

    players = list(range(data["meta"]["num_players"]))
    windows = []
    current = None

    for s in summaries:
        p0, p1 = players
        ships0, ships1 = s.player_ships.get(p0, 0), s.player_ships.get(p1, 0)
        prod0, prod1 = s.player_production.get(p0, 0), s.player_production.get(p1, 0)
        if ships0 == ships1:
            current = None
            continue
        leader, victim = (p0, p1) if ships0 > ships1 else (p1, p0)
        leader_ships = s.player_ships.get(leader, 0)
        victim_ships = s.player_ships.get(victim, 0)
        leader_prod = s.player_production.get(leader, 0)
        victim_prod = s.player_production.get(victim, 0)
        finish_sources = _finish_sources_for_turn(data, s.turn, leader, victim, limit=3)
        is_stall = (
            s.player_planets.get(victim, 0) == 1
            and s.action_counts.get(leader, 0) == 0
            and s.active_fleets == 0
            and leader_ships >= max(100, victim_ships * 5)
            and leader_prod >= max(5, victim_prod * 3)
            and bool(finish_sources)
        )
        if not is_stall:
            current = None
            continue
        if current is None:
            current = {
                "start": s.turn,
                "end": s.turn,
                "leader": leader,
                "victim": victim,
                "sample_sources": finish_sources,
                "leader_ships": leader_ships,
                "victim_ships": victim_ships,
                "leader_prod": leader_prod,
                "victim_prod": victim_prod,
            }
            windows.append(current)
        else:
            current["end"] = s.turn

    return [w for w in windows if w["end"] - w["start"] + 1 >= min_window]


def _finish_stall_lines(data: dict, my_player: int | None = None) -> list[str]:
    windows = _finish_stall_windows(data)
    if not windows:
        return ["  None detected."]
    lines = []
    for w in windows[:8]:
        span = f"turns {w['start']}-{w['end']}" if w["start"] != w["end"] else f"turn {w['start']}"
        lines.append(
            f"  {span}: {_plabel(w['leader'], my_player)} idle with no fleets while "
            f"{_plabel(w['victim'], my_player)} has one planet "
            f"({w['leader_ships']} vs {w['victim_ships']} ships, "
            f"prod {w['leader_prod']} vs {w['victim_prod']})"
        )
        for margin, dist, eta, src, src_ships, target, target_ships, target_prod in w["sample_sources"]:
            lines.append(
                f"    possible finish: #{src} ships={src_ships} -> #{target} "
                f"garrison={target_ships}+{target_prod}/turn, eta~{eta}, "
                f"dist={dist:.1f}, margin~{margin:.0f}"
            )
    return lines


def _action_summary_lines(data: dict, my_player: int | None = None) -> list[str]:
    summaries = data.get("turn_summaries", [])
    players = list(range(data["meta"]["num_players"]))
    if not summaries:
        return ["  No turn summaries available."]
    lines = []
    for p in players:
        action_turns = [s.turn for s in summaries if s.action_counts.get(p, 0) > 0]
        last_action = action_turns[-1] if action_turns else "never"
        longest_idle = 0
        current_idle = 0
        for s in summaries:
            if s.action_counts.get(p, 0) == 0:
                current_idle += 1
                longest_idle = max(longest_idle, current_idle)
            else:
                current_idle = 0
        lines.append(
            f"  {_plabel(p, my_player)}: action turns={len(action_turns)}, "
            f"last action={last_action}, longest idle streak={longest_idle}"
        )
    no_fleet_turns = [s.turn for s in summaries if s.active_fleets == 0]
    if no_fleet_turns:
        lines.append(
            f"  No active fleets on {len(no_fleet_turns)}/{len(summaries)} turns "
            f"(first={no_fleet_turns[0]}, last={no_fleet_turns[-1]})"
        )
    return lines


def _diagnose(data: dict, my_player: int | None = None) -> list[str]:
    snapshots         = data["snapshots"]
    launches          = data["launches"]
    arrivals          = data["arrivals"]
    ownership_changes = data["ownership_changes"]
    eliminations      = data["eliminations"]
    initial_obs       = data["initial_obs"]
    rewards           = data["meta"]["rewards"]
    total_turns       = data["meta"]["turns"]
    players           = list(range(data["meta"]["num_players"]))
    planet_ships_at_turn = data.get("planet_ships_at_turn", {})

    findings = []

    findings.append(f"Outcome: {_outcome_label(rewards, my_player)}")
    findings.append("  " + "  ".join(f"{_plabel(i, my_player)}={rewards[i]}" for i in players))

    if eliminations:
        for e in sorted(eliminations, key=lambda x: x.turn):
            findings.append(f"  Eliminated — turn {e.turn}: {_plabel(e.player, my_player)}")
    survivors = [p for p in players if not any(e.player == p for e in eliminations)]
    if survivors:
        findings.append(f"  Survived to end: {', '.join(_plabel(p, my_player) for p in survivors)}")

    # captures gained / lost per player
    captured = [c for c in ownership_changes if c.new_owner != -1]
    findings.append(f"Planet captures: {len(captured)} total")
    for p in players:
        gained = len([c for c in captured if c.new_owner == p])
        lost   = len([c for c in captured if c.old_owner  == p])
        findings.append(f"  {_plabel(p, my_player)}: gained {gained}  lost {lost}")

    # launch activity
    findings.append("Total launches:")
    for p in players:
        pl     = [l for l in launches if l.player == p]
        active = len({l.turn for l in pl})
        findings.append(
            f"  {_plabel(p, my_player)}: {len(pl)} launches  "
            f"({sum(l.ships for l in pl)} ships)  "
            f"idle {total_turns - active}/{total_turns} turns"
        )

    # arrival efficiency
    findings.append("Arrival efficiency:")
    findings.extend(_arrival_efficiency(arrivals, players, my_player))

    # underpowered attacks using actual garrison at launch time
    underpowered = []
    for l in launches:
        if l.target_planet is None:
            continue
        garrison = planet_ships_at_turn.get(l.turn, {}).get(l.target_planet, 0)
        if garrison > l.ships:
            underpowered.append(
                f"  [UP] Turn {l.turn} {_plabel(l.player, my_player)}: "
                f"{l.ships} ships → #{l.target_planet} (garrison={garrison})"
            )
    if underpowered:
        findings.append(f"Underpowered attacks ({len(underpowered)}):")
        findings.extend(underpowered)

    # ship growth
    if snapshots:
        s0, sN = snapshots[0], snapshots[-1]
        findings.append("Ship growth (start → end):")
        for p in players:
            findings.append(
                f"  {_plabel(p, my_player)}: "
                f"{s0.player_ships.get(p, 0)} → {sN.player_ships.get(p, 0)}"
            )

    finish_stalls = _finish_stall_windows(data)
    if finish_stalls:
        findings.append(f"Finish-stall windows: {len(finish_stalls)}")
        for w in finish_stalls[:3]:
            findings.append(
                f"  turns {w['start']}-{w['end']}: {_plabel(w['leader'], my_player)} "
                f"idle/no-fleet with winning sources available"
            )

    return findings


# ── report ────────────────────────────────────────────────────────────────────
def generate_report(data: dict, agent_log: list[AgentTurnLog] | None = None,
                    include_full_timeline: bool = False) -> str:
    meta              = data["meta"]
    snapshots         = data["snapshots"]
    launches          = data["launches"]
    arrivals          = data["arrivals"]
    ownership_changes = data["ownership_changes"]
    eliminations      = data["eliminations"]
    initial_obs       = data["initial_obs"]
    players           = list(range(meta["num_players"]))
    my_player         = meta.get("my_player")
    rewards           = meta["rewards"]
    statuses          = meta["statuses"]
    orbiting_pids     = meta.get("orbiting_pids", [])
    planet_ships_at_turn = data.get("planet_ships_at_turn", {})

    W = 76
    lines: list[str] = []

    def section(title: str) -> None:
        lines.append("")
        lines.append(f"── {title} {'─' * max(0, W - len(title) - 4)}")

    # ── header ────────────────────────────────────────────────────────────────
    lines.append("=" * W)
    lines.append("  ORBIT WARS EPISODE REPORT")
    lines.append(f"  Episode  : {meta['id']}")
    lines.append(f"  Outcome  : {_outcome_label(rewards, my_player)}")
    lines.append(f"  Turns    : {meta['turns']}  |  "
                 f"ship speed={meta['config'].get('shipSpeed')}  "
                 f"comet speed={meta['config'].get('cometSpeed')}")
    lines.append(f"  Rewards  : " + "  ".join(f"{_plabel(i, my_player)}={rewards[i]}" for i in players))
    lines.append(f"  Statuses : " + "  ".join(f"{_plabel(i, my_player)}={statuses[i]}" for i in players))
    av = meta.get("angular_velocity", 0.0)
    lines.append(f"  Orbit    : ω={av:.4f} rad/turn  "
                 f"orbiting planets ({len(orbiting_pids)}): {orbiting_pids}")
    lines.append("=" * W)

    # ── initial map ───────────────────────────────────────────────────────────
    section("INITIAL MAP")
    init_planets = initial_obs["planets"]
    for p in players:
        owned = [pl for pl in init_planets if p_owner(pl) == p]
        lines.append(f"  {_plabel(p, my_player)}: " + ", ".join(
            f"#{p_id(pl)} ships={p_ships(pl)} prod={p_prod(pl)}" for pl in owned
        ))
    neutrals = [pl for pl in init_planets if p_owner(pl) == -1]
    lines.append(f"  Neutral planets: {len(neutrals)}")
    by_ships: dict[int, list] = {}
    for pl in neutrals:
        by_ships.setdefault(p_ships(pl), []).append(pl)
    for ships in sorted(by_ships):
        group = by_ships[ships]
        tags  = []
        for pl in group:
            flag = "○" if p_id(pl) in orbiting_pids else "·"
            tags.append(f"#{p_id(pl)}{flag}(prod={p_prod(pl)})")
        lines.append(f"    {ships:3d} ships: {'  '.join(tags)}")
    if orbiting_pids:
        lines.append("  (○ = orbiting)")

    # ── ship count timeline ────────────────────────────────────────────────────
    section("SHIP COUNT TIMELINE  [ships(planets)  Δ=P0−P1]")
    n      = meta["turns"]
    sample = list(range(0, n, max(1, n // 10)))
    if n - 1 not in sample:
        sample.append(n - 1)
    lines.append(_timeline_table(snapshots, sample, my_player))

    # ── early expansion ───────────────────────────────────────────────────────
    section("EARLY EXPANSION")
    lines.extend(_early_expansion(snapshots, ownership_changes, initial_obs, players, my_player))

    # ── ship lead changes ─────────────────────────────────────────────────────
    if len(players) == 2:
        section("SHIP LEAD CHANGES")
        lines.extend(_ship_lead_changes(snapshots, players, my_player))

    # ── stage breakdown ───────────────────────────────────────────────────────
    section("STAGE BREAKDOWN")
    lines.append(_stage_breakdown(launches, players, my_player))

    # ── launch mix ────────────────────────────────────────────────────────────
    section("LAUNCH MIX  (attack vs own-planet reinforce)")
    lines.extend(_launch_mix(launches, data.get("planet_states_at_turn", {}), players, my_player))

    # ── arrival efficiency ────────────────────────────────────────────────────
    section("ARRIVAL EFFICIENCY")
    lines.extend(_arrival_efficiency(arrivals, players, my_player,
                                     never_arrived_ships=data.get("never_arrived_ships")))

    # ── trickle attack detection ──────────────────────────────────────────────
    section(f"TRICKLE ATTACKS  (≥{TRICKLE_MIN}× underpowered on same target within {TRICKLE_WINDOW} turns)")
    lines.extend(_trickle_attacks(launches, planet_ships_at_turn, my_player))

    # ── cooperative strikes ───────────────────────────────────────────────────
    section("COOPERATIVE STRIKES  (≥2 sources → same target same turn)")
    lines.extend(_cooperative_strikes(launches, planet_ships_at_turn, players, my_player))

    # ── planet contention ─────────────────────────────────────────────────────
    section("CONTESTED PLANETS  (≥3 ownership changes)")
    lines.extend(_planet_contention(ownership_changes, orbiting_pids, my_player))

    # ── action and stall analysis ─────────────────────────────────────────────
    section("ACTION / STALL ANALYSIS")
    lines.extend(_action_summary_lines(data, my_player))
    lines.append("  Finish-stall candidates:")
    lines.extend(_finish_stall_lines(data, my_player))

    # ── launch log ────────────────────────────────────────────────────────────
    section("LAUNCH LOG")
    if not launches:
        lines.append("  No launches recorded.")
    else:
        hdr = f"  {'Turn':>5}  {'Player':>8}  {'Stage':>5}  {'From':>5}  {'Ships':>5}  {'→ Target':>8}  {'Garr':>5}"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for l in sorted(launches, key=lambda x: x.turn):
            tgt   = f"#{l.target_planet}" if l.target_planet is not None else "?"
            garr  = planet_ships_at_turn.get(l.turn, {}).get(l.target_planet, "?") \
                    if l.target_planet is not None else "?"
            flag  = " !" if isinstance(garr, int) and l.ships < garr else "  "
            lines.append(
                f"  {l.turn:>5}  {_plabel(l.player, my_player):>8}  {l.stage:>5}  "
                f"#{l.from_planet:>4}  {l.ships:>5}  {tgt:>8}  {str(garr):>5}{flag}"
            )

    # ── fleet arrivals ────────────────────────────────────────────────────────
    section("FLEET ARRIVALS")
    if not arrivals:
        lines.append("  No fleet arrivals recorded.")
    else:
        hdr = f"  {'Turn':>5}  {'Player':>8}  {'Target':>7}  {'Ships':>5}  {'Outcome':>10}  {'Ships left':>10}"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for a in sorted(arrivals, key=lambda x: x.turn):
            tgt = f"#{a.target_planet}" if a.target_planet is not None else "?"
            lines.append(
                f"  {a.turn:>5}  {_plabel(a.player, my_player):>8}  {tgt:>7}  "
                f"{a.ships:>5}  {a.outcome:>10}  {a.ships_after:>10}"
            )

    # ── ownership changes ─────────────────────────────────────────────────────
    section("OWNERSHIP CHANGES")
    meaningful = [c for c in ownership_changes if c.new_owner != -1]
    if not meaningful:
        lines.append("  None — no planets changed hands.")
    else:
        for c in meaningful:
            tag = "○" if c.planet_id_ in orbiting_pids else " "
            lines.append(
                f"  Turn {c.turn:>4}: {tag}#{c.planet_id_} (prod={c.production})  "
                f"{_owner_label(c.old_owner, my_player)} → "
                f"{_owner_label(c.new_owner, my_player)}  "
                f"({c.ships_remaining} ships remaining)"
            )

    # ── eliminations ──────────────────────────────────────────────────────────
    section("ELIMINATIONS")
    if not eliminations:
        lines.append("  None — all players survived to the end.")
    else:
        for e in sorted(eliminations, key=lambda x: x.turn):
            lines.append(f"  Turn {e.turn:>4}: {_plabel(e.player, my_player)} eliminated")
        survivors = [p for p in players if not any(e.player == p for e in eliminations)]
        if survivors:
            lines.append(f"  Survived: {', '.join(_plabel(p, my_player) for p in survivors)}")

    # ── diagnosis ─────────────────────────────────────────────────────────────
    section("DIAGNOSIS")
    for finding in _diagnose(data, my_player):
        lines.append(f"  {finding}")

    # ── timing ────────────────────────────────────────────────────────────────
    if agent_log:
        section("MY AGENT TIMING")
        lines.extend(_timing_lines(agent_log, my_player))

    # ── full per-turn table ───────────────────────────────────────────────────
    if include_full_timeline:
        section("FULL PER-TURN TABLE")
        lines.append(_timeline_table(snapshots, list(range(len(snapshots))), my_player))

    lines.append("")
    lines.append("=" * W)
    return "\n".join(lines)


def _timing_lines(agent_log: list[AgentTurnLog], my_player: int | None = None) -> list[str]:
    durations_ms = [e.duration_s * 1000 for e in agent_log]
    n       = len(durations_ms)
    avg_ms  = sum(durations_ms) / n
    p95_ms  = sorted(durations_ms)[int(n * 0.95)]
    max_ms  = max(durations_ms)
    max_t   = agent_log[durations_ms.index(max_ms)].turn
    slow    = [(e.turn, e.duration_s * 1000) for e in agent_log if e.duration_s * 1000 > SLOW_TURN_MS]
    stderr_turns = [(e.turn, e.stderr.strip()) for e in agent_log if e.stderr.strip()]
    stdout_turns = [(e.turn, e.stdout.strip()) for e in agent_log if e.stdout.strip()]
    lbl = f"P{my_player}[ME]" if my_player is not None else "agent"
    lines = [
        f"  Player         : {lbl}",
        f"  Turns logged   : {n}",
        f"  Avg duration   : {avg_ms:.2f} ms",
        f"  P95 duration   : {p95_ms:.2f} ms",
        f"  Max duration   : {max_ms:.2f} ms  (turn {max_t})",
    ]
    if slow:
        lines.append(f"  Slow (>{SLOW_TURN_MS:.0f} ms)  : {len(slow)} turn(s)")
        for t, ms in slow:
            lines.append(f"    turn {t}: {ms:.1f} ms")
    else:
        lines.append(f"  Slow (>{SLOW_TURN_MS:.0f} ms)  : none")
    if stderr_turns:
        lines.append(f"  Stderr output  : {len(stderr_turns)} turn(s)")
        for t, msg in stderr_turns[:5]:
            lines.append(f"    turn {t}: {msg[:100]}")
    else:
        lines.append("  Stderr output  : none")
    lines.append(f"  Stdout output  : {len(stdout_turns)} turn(s)" if stdout_turns else "  Stdout output  : none")
    return lines


# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Orbit Wars episode replay analyser")
    ap.add_argument("episode",   help="Path to episode JSON file")
    ap.add_argument("agent_log", nargs="?", default=None,
                    help="Optional agent execution log (<episode_id>-<player>.json)")
    ap.add_argument("--agent-log", dest="agent_log_flag", default=None,
                    help="Agent log path (alternative to positional argument)")
    ap.add_argument("--my-player", type=int, default=None,
                    help="Player index that is 'my' agent (auto-detected from log filename if omitted)")
    ap.add_argument("--full", action="store_true", help="Include full per-turn table")
    ap.add_argument("--json", action="store_true", help="Output raw parsed data as JSON")
    args = ap.parse_args()

    log_path  = args.agent_log_flag or args.agent_log
    my_player = args.my_player

    agent_log: list[AgentTurnLog] | None = None
    if log_path:
        agent_log = parse_agent_log(log_path)
        if my_player is None:
            my_player = _detect_my_player_from_log(log_path)

    data = parse_episode(args.episode, my_player=my_player)

    if args.json:
        def ser(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return {k: getattr(obj, k) for k in obj.__dataclass_fields__}
            if isinstance(obj, list):
                return [ser(i) for i in obj]
            if isinstance(obj, dict):
                return {k: ser(v) for k, v in obj.items()}
            return obj
        out = {k: ser(v) for k, v in data.items()}
        out["diagnostics"] = {
            "finish_stall_windows": _finish_stall_windows(data),
            "action_summary": _action_summary_lines(data, my_player),
        }
        if agent_log is not None:
            out["agent_log"] = [ser(e) for e in agent_log]
        print(json.dumps(out, indent=2, default=str))
        return

    print(generate_report(data, agent_log=agent_log, include_full_timeline=args.full))


if __name__ == "__main__":
    main()
