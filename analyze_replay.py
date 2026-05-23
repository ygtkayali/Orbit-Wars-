#!/usr/bin/env python3
"""
Trace-style analysis of Orbit Wars competition replays.

Reads one or more episode JSON files and emits per-turn output in the
shape of main_agent's planner trace: bracketed event tags, indented
under a turn header, only for turns where something happened.

Usage:
    python analyze_replay.py episode.json
    python analyze_replay.py episode.json --my-player 0
    python analyze_replay.py ep1.json ep2.json ep3.json --my-only
    python analyze_replay.py episode.json --turns 100-200
    python analyze_replay.py *.json --brief --out reports/
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from episode_parser import (
    parse_episode,
    _stage, _plabel, _owner_label, _outcome_label,
)


def _detect_my_player(path: str) -> int | None:
    """Try to extract player index from a filename like `<id>-<N>.json`."""
    m = re.search(r"-(\d+)\.json$", os.path.basename(path))
    return int(m.group(1)) if m else None


def _detect_my_player_by_name(path: str, name: str) -> int | None:
    """Look up player index by team name in the episode JSON's info section.

    Returns the first index whose name matches (case-insensitive) in either
    `info.TeamNames` or `info.Agents[*].Name`. Returns None on no match or
    on any read/parse error (best-effort detection).
    """
    if not name:
        return None
    try:
        with open(path) as fh:
            ep = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    info = ep.get("info") or {}
    target = name.casefold()
    team_names = info.get("TeamNames") or []
    for i, tn in enumerate(team_names):
        if isinstance(tn, str) and tn.casefold() == target:
            return i
    agents = info.get("Agents") or []
    for i, ag in enumerate(agents):
        if isinstance(ag, dict):
            agname = ag.get("Name")
            if isinstance(agname, str) and agname.casefold() == target:
                return i
    return None


def _parse_turn_range(s: str) -> tuple[int, int]:
    if "-" in s:
        lo, hi = s.split("-", 1)
        return int(lo), int(hi)
    n = int(s)
    return n, n


def _rank_for_index(rewards, idx) -> int:
    """1 = first place, 2 = second, ... ties share the better rank."""
    if not rewards or idx is None or idx >= len(rewards):
        return len(rewards) if rewards else 0
    reward = rewards[idx]
    if reward is None:
        return len(rewards)
    return 1 + sum(other is not None and other > reward for other in rewards)


_PLACE_SUFFIX = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}


def _place_label(rank: int) -> str:
    return _PLACE_SUFFIX.get(rank, f"{rank}th")


# ── per-turn event formatting ────────────────────────────────────────────────

def _turn_header(turn, stage, snap, my_player, num_players):
    if num_players == 2:
        me = my_player if my_player is not None else 0
        opp = 1 - me
        return (
            f"[turn={turn:3d} {stage:5s}] "
            f"my={snap.player_planets.get(me,0):2d}p/{snap.player_ships.get(me,0):4d}s "
            f"enemy={snap.player_planets.get(opp,0):2d}p/{snap.player_ships.get(opp,0):4d}s "
            f"neutral={snap.neutral_planets:2d}p "
            f"prod={snap.player_production.get(me,0):2d}/{snap.player_production.get(opp,0):2d}"
        )
    parts = [
        f"{_plabel(p, my_player)}={snap.player_planets.get(p,0):2d}p/{snap.player_ships.get(p,0):4d}s"
        for p in sorted(snap.player_ships)
    ]
    return (
        f"[turn={turn:3d} {stage:5s}] "
        + " ".join(parts)
        + f" neutral={snap.neutral_planets:2d}p"
    )


def _launch_lines(turn, launches, planet_ships_at_turn, my_player):
    lines = []
    for l in launches:
        if l.turn != turn:
            continue
        garr = planet_ships_at_turn.get(turn, {}).get(l.target_planet)
        tgt = f"#{l.target_planet}" if l.target_planet is not None else "?"
        flag = ""
        if isinstance(garr, int):
            if l.ships < garr:
                flag = " UP"   # underpowered
            elif l.ships > garr * 2 + 4:
                flag = " over" # heavily over
        garr_str = str(garr) if garr is not None else "?"
        lines.append(
            f"  [launch {_plabel(l.player, my_player):>7}:#{l.from_planet}->{tgt}] "
            f"{l.ships:4d} ships  garr={garr_str}{flag}"
        )
    return lines


def _arrival_lines(turn, arrivals, my_player):
    lines = []
    for a in arrivals:
        if a.turn != turn:
            continue
        tgt = f"#{a.target_planet}" if a.target_planet is not None else "?"
        lines.append(
            f"  [arrive {_plabel(a.player, my_player):>7}->{tgt}] "
            f"{a.ships:4d} ships : {a.outcome:10s} left={a.ships_after}"
        )
    return lines


def _capture_lines(turn, ownership_changes, orbiting_pids, my_player):
    lines = []
    for c in ownership_changes:
        if c.turn != turn or c.new_owner == -1:
            continue
        tag = "○" if c.planet_id_ in orbiting_pids else " "
        lines.append(
            f"  [capture]{tag}#{c.planet_id_} prod={c.production}: "
            f"{_owner_label(c.old_owner, my_player)} -> "
            f"{_owner_label(c.new_owner, my_player)} "
            f"(left={c.ships_remaining})"
        )
    return lines


def _elimination_lines(turn, eliminations, my_player):
    return [
        f"  [ELIMINATED] {_plabel(e.player, my_player)}"
        for e in eliminations if e.turn == turn
    ]


def _coop_lines(turn, launches, planet_ships_at_turn, my_player):
    """Detect ≥2 same-player launches at the same target same turn."""
    groups = defaultdict(list)
    for l in launches:
        if l.turn != turn or l.target_planet is None:
            continue
        groups[(l.player, l.target_planet)].append(l)
    lines = []
    for (player, target), grp in groups.items():
        if len(grp) < 2:
            continue
        total = sum(l.ships for l in grp)
        garr = planet_ships_at_turn.get(turn, {}).get(target, 0)
        tag = "ok" if total > garr else "UP"
        srcs = ", ".join(f"#{l.from_planet}({l.ships})" for l in grp)
        lines.append(
            f"  [coop {_plabel(player, my_player)}->#{target}] "
            f"{len(grp)}src [{srcs}] total={total} garr={garr} [{tag}]"
        )
    return lines


def _turn_has_my_activity(turn, my_player, launches, arrivals, ownership_changes, eliminations):
    if my_player is None:
        return True
    if any(l.turn == turn and l.player == my_player for l in launches):
        return True
    if any(a.turn == turn and a.player == my_player for a in arrivals):
        return True
    if any(
        c.turn == turn and (c.new_owner == my_player or c.old_owner == my_player)
        for c in ownership_changes
    ):
        return True
    if any(e.turn == turn and e.player == my_player for e in eliminations):
        return True
    return False


# ── per-episode report ───────────────────────────────────────────────────────

def render_trace(data, turn_filter=None, my_only=False, brief=False) -> str:
    meta = data["meta"]
    snapshots = data["snapshots"]
    launches = data["launches"]
    arrivals = data["arrivals"]
    ownership_changes = data["ownership_changes"]
    eliminations = data["eliminations"]
    planet_ships_at_turn = data.get("planet_ships_at_turn", {})
    orbiting_pids = meta.get("orbiting_pids", [])
    my_player = meta.get("my_player")
    num_players = meta["num_players"]
    rewards = meta["rewards"]
    total_turns = meta["turns"]

    out = []
    out.append("=" * 80)
    out.append(f"Episode  : {meta.get('id')}")
    out.append(f"Outcome  : {_outcome_label(rewards, my_player)}")
    out.append(
        f"Turns    : {total_turns}  |  players={num_players}  "
        f"|  my_player={my_player if my_player is not None else 'unknown'}"
    )
    out.append(
        "Rewards  : "
        + "  ".join(f"{_plabel(i, my_player)}={rewards[i]}" for i in range(num_players))
    )
    if num_players != 2 and my_player is not None and rewards:
        rank = _rank_for_index(rewards, my_player)
        out.append(f"Placement: {_place_label(rank)} of {num_players}")
    out.append("=" * 80)

    if not brief:
        lo, hi = (turn_filter or (0, total_turns - 1))
        lo, hi = max(0, lo), min(total_turns - 1, hi)
        for turn in range(lo, hi + 1):
            if my_only and not _turn_has_my_activity(
                turn, my_player, launches, arrivals, ownership_changes, eliminations
            ):
                continue
            events = []
            events.extend(_launch_lines(turn, launches, planet_ships_at_turn, my_player))
            events.extend(_arrival_lines(turn, arrivals, my_player))
            events.extend(_capture_lines(turn, ownership_changes, orbiting_pids, my_player))
            events.extend(_elimination_lines(turn, eliminations, my_player))
            events.extend(_coop_lines(turn, launches, planet_ships_at_turn, my_player))
            if not events:
                continue
            snap = snapshots[turn] if turn < len(snapshots) else snapshots[-1]
            out.append("")
            out.append(_turn_header(turn, _stage(turn), snap, my_player, num_players))
            out.extend(events)

    # per-episode summary
    out.append("")
    out.append("─" * 80)
    out.append(f"SUMMARY ({total_turns} turns)")
    for p in range(num_players):
        pl = [l for l in launches if l.player == p]
        gained = sum(1 for c in ownership_changes if c.new_owner == p)
        lost = sum(1 for c in ownership_changes if c.old_owner == p and c.new_owner != -1)
        atk = sum(l.ships for l in pl)
        ar = [a for a in arrivals if a.player == p]
        captured_arr = sum(1 for a in ar if a.outcome == "captured")
        repelled = [a for a in ar if a.outcome == "repelled"]
        wasted = sum(a.ships for a in repelled)
        out.append(
            f"  {_plabel(p, my_player)}: "
            f"{len(pl):3d} launches ({atk:5d} ships)  "
            f"captured {gained}p / lost {lost}p  "
            f"arrival_cap={captured_arr}  wasted_on_repelled={wasted}"
        )
    return "\n".join(out)


# ── cross-episode aggregate ──────────────────────────────────────────────────

def render_aggregate(episodes: list[dict]) -> str:
    n = len(episodes)
    out = []
    out.append("")
    out.append("=" * 80)
    out.append(f"CROSS-EPISODE AGGREGATE  ({n} episode{'s' if n != 1 else ''})")
    out.append("=" * 80)

    any_ffa = any(ep["meta"]["num_players"] != 2 for ep in episodes)

    wins = losses = draws = unknown = 0
    final_deltas = []
    placements: dict[int, int] = {}  # rank -> count
    rows = []
    for ep_data in episodes:
        meta = ep_data["meta"]
        rewards = meta["rewards"]
        my_p = meta.get("my_player")
        nump = meta["num_players"]
        outcome = _outcome_label(rewards, my_p)
        rank = None

        if my_p is None or not rewards:
            unknown += 1
        else:
            r = rewards[my_p]
            if r is None:
                unknown += 1
            elif r > 0:
                wins += 1
            elif r < 0:
                losses += 1
            else:
                draws += 1
            if any_ffa:
                rank = _rank_for_index(rewards, my_p)
                placements[rank] = placements.get(rank, 0) + 1

        snaps = ep_data["snapshots"]
        if snaps and my_p is not None and nump == 2:
            opp = 1 - my_p
            final = snaps[-1]
            delta = final.player_ships.get(my_p, 0) - final.player_ships.get(opp, 0)
            final_deltas.append(delta)
        rows.append((meta.get("id"), meta["turns"], nump, outcome, rank))

    out.append(f"  Wins / Losses / Draws : {wins}W / {losses}L / {draws}D  ({unknown} unknown)")

    if any_ffa and placements:
        # Show full placement distribution. Range covers all observed ranks.
        max_rank = max(placements)
        parts = [f"{_place_label(r)}={placements.get(r, 0)}" for r in range(1, max_rank + 1)]
        out.append(f"  Placement distribution: " + "  ".join(parts))

    if final_deltas:
        avg = sum(final_deltas) // len(final_deltas)
        out.append(f"  Avg final ship delta  : {avg:+d}  (2P games only)")
        out.append(f"  Worst final delta     : {min(final_deltas):+d}")
        out.append(f"  Best  final delta     : {max(final_deltas):+d}")

    out.append("")
    out.append("  Per-episode:")
    for eid, turns, nump, outcome, rank in rows:
        place_tag = f"  [{_place_label(rank)}/{nump}]" if rank is not None and nump != 2 else ""
        out.append(f"    {str(eid):>16}  turns={turns:3d}  {outcome}{place_tag}")
    return "\n".join(out)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Trace-style replay analysis")
    ap.add_argument("episodes", nargs="+", help="Path(s) to episode JSON file(s)")
    ap.add_argument("--my-player", type=int, default=None,
                    help="Player index that is 'my' agent (overrides auto-detection)")
    ap.add_argument("--player-name", default="Yigit Kayali",
                    help="Team name to match in info.TeamNames / info.Agents (default: Yigit Kayali)")
    ap.add_argument("--turns", default=None,
                    help="Turn range to show, e.g. '100-200' or '50'")
    ap.add_argument("--brief", action="store_true",
                    help="Skip per-turn trace; show only the summary")
    ap.add_argument("--my-only", action="store_true",
                    help="Only show turns with my-player activity")
    ap.add_argument("--out", default=None,
                    help="Write per-episode reports to this directory instead of stdout")
    args = ap.parse_args()

    turn_filter = _parse_turn_range(args.turns) if args.turns else None
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    parsed = []
    for ep_path in args.episodes:
        if args.my_player is not None:
            my_p = args.my_player
        else:
            my_p = _detect_my_player(ep_path)
            if my_p is None:
                my_p = _detect_my_player_by_name(ep_path, args.player_name)
            if my_p is None:
                print(f"  (note: could not auto-detect my-player for {ep_path}; "
                      f"pass --my-player or --player-name)")
        data = parse_episode(ep_path, my_player=my_p)
        parsed.append(data)
        report = render_trace(data, turn_filter=turn_filter,
                              my_only=args.my_only, brief=args.brief)
        if out_dir:
            name = Path(ep_path).stem + ".trace.txt"
            (out_dir / name).write_text(report, encoding="utf-8")
            print(f"wrote {out_dir / name}")
        else:
            print(report)
            print()

    if len(parsed) > 1:
        agg = render_aggregate(parsed)
        if out_dir:
            (out_dir / "aggregate.txt").write_text(agg, encoding="utf-8")
            print(f"wrote {out_dir / 'aggregate.txt'}")
        else:
            print(agg)


if __name__ == "__main__":
    main()
