#!/usr/bin/env python3
"""Mechanism-level metrics from Orbit Wars agent traces.

Phase 0 of the relay-front plan: replace win% with diagnosable per-turn signal so
each later relay change can be evaluated on *why* it helped or hurt, not just the
scoreboard. Reads trace files produced by `view_game.py --trace FILE` (which sets
AGENT_V3_EXPLAIN=1) and reports, per game and in aggregate:

  - posture-time breakdown (turns spent in each stage/posture)
  - advantage trajectory (at the mid boundary vs final)
  - strikes fired (solo + coop) vs failed strike attempts (no-viable-strike)
  - relay activity: sends, ships moved, and how much demand was left unfunded
  - idle bleed: consolidate turns that ran an attack pass but fired nothing

Usage:
    python tools/trace_metrics.py TRACE [TRACE ...]
    python tools/trace_metrics.py /tmp/ow_traces/*.txt
"""

import argparse
import re
import sys
from collections import Counter

PLAN_RE = re.compile(
    r"\[plan\] turn=(\d+) stage=(\w+) posture=(\w+).*?advantage=([-\d.]+)"
)
RELAY_RE = re.compile(r"\[attack relay #\d+->\d+\]:\s*(\d+)\s+toward #\d+ \(demand left (\d+)\)")
FUNNEL_RE = re.compile(r"\[funnel #\d+->\d+\]:\s*PUSH\s*(\d+)")


class GameMetrics:
    def __init__(self, name):
        self.name = name
        self.turns = 0
        self.posture_time = Counter()          # (stage, posture) -> turns
        self.adv_first_mid = None
        self.adv_final = None
        self.solo_fires = 0
        self.coop_fires = 0
        self.no_viable_strike = 0
        self.relay_sends = 0
        self.relay_ships = 0
        self.relay_demand_left = 0             # sum of trailing 'demand left' per relay line
        self.funnel_sends = 0
        self.funnel_ships = 0
        self.idle_consolidate_turns = 0        # consolidate turns: attack pass ran, 0 fires
        self.attack_turns = 0                  # turns an [attack] pass ran at all

    def summary_line(self):
        mid_total = sum(n for (s, _), n in self.posture_time.items() if s in ("mid", "late"))
        consol = sum(n for (s, p), n in self.posture_time.items()
                     if s in ("mid", "late") and p == "consolidate")
        consol_pct = (100 * consol / mid_total) if mid_total else 0.0
        funded = ""
        if self.relay_sends:
            # crude funding signal: how much demand was still open across relay lines
            funded = f" demand_left/send={self.relay_demand_left}/{self.relay_ships}"
        return (
            f"{self.name:18} turns={self.turns:4} "
            f"adv {self._f(self.adv_first_mid)}->{self._f(self.adv_final)} "
            f"consol={consol_pct:4.0f}% "
            f"fires(solo/coop)={self.solo_fires}/{self.coop_fires} "
            f"no_strike={self.no_viable_strike} "
            f"idle_consol={self.idle_consolidate_turns} "
            f"relay={self.relay_sends}({self.relay_ships}sh{funded}) "
            f"funnel={self.funnel_sends}"
        )

    @staticmethod
    def _f(v):
        return f"{v:.2f}" if v is not None else " n/a"


def parse_trace(path):
    g = GameMetrics(path.rsplit("/", 1)[-1])
    cur_stage = cur_posture = None
    turn_has_attack = turn_has_fire = False
    seen_mid = False

    def close_turn():
        nonlocal turn_has_attack, turn_has_fire
        if cur_posture is not None:
            g.posture_time[(cur_stage, cur_posture)] += 1
            if cur_posture == "consolidate" and turn_has_attack and not turn_has_fire:
                g.idle_consolidate_turns += 1
            if turn_has_attack:
                g.attack_turns += 1
        turn_has_attack = turn_has_fire = False

    for line in open(path):
        m = PLAN_RE.search(line)
        if m:
            close_turn()
            g.turns += 1
            cur_stage = m.group(2)
            cur_posture = m.group(3)
            adv = float(m.group(4))
            g.adv_final = adv
            if cur_stage in ("mid", "late") and not seen_mid:
                g.adv_first_mid = adv
                seen_mid = True
            continue
        if "[attack] pool" in line:
            turn_has_attack = True
        elif "no viable strike group" in line:
            g.no_viable_strike += 1
        elif "FIRE group" in line:
            g.coop_fires += 1
            turn_has_fire = True
        elif "]: FIRE " in line:
            g.solo_fires += 1
            turn_has_fire = True
        rm = RELAY_RE.search(line)
        if rm:
            g.relay_sends += 1
            g.relay_ships += int(rm.group(1))
            g.relay_demand_left += int(rm.group(2))
        fm = FUNNEL_RE.search(line)
        if fm:
            g.funnel_sends += 1
            g.funnel_ships += int(fm.group(1))
    close_turn()
    return g


def print_aggregate(games):
    if not games:
        return
    print("-" * 100)
    agg = GameMetrics(f"AGGREGATE ({len(games)})")
    for g in games:
        agg.turns += g.turns
        agg.solo_fires += g.solo_fires
        agg.coop_fires += g.coop_fires
        agg.no_viable_strike += g.no_viable_strike
        agg.relay_sends += g.relay_sends
        agg.relay_ships += g.relay_ships
        agg.relay_demand_left += g.relay_demand_left
        agg.funnel_sends += g.funnel_sends
        agg.idle_consolidate_turns += g.idle_consolidate_turns
        agg.posture_time.update(g.posture_time)
    print(agg.summary_line())
    print("  posture-time (mid/late only):", {
        f"{s}/{p}": n for (s, p), n in sorted(agg.posture_time.items())
        if s in ("mid", "late")
    })


def main():
    ap = argparse.ArgumentParser(description="Orbit Wars trace mechanism metrics")
    ap.add_argument("traces", nargs="+", help="trace files from view_game.py --trace")
    args = ap.parse_args()

    games = []
    for path in args.traces:
        try:
            games.append(parse_trace(path))
        except OSError as e:
            print(f"skip {path}: {e}", file=sys.stderr)
    for g in games:
        print(g.summary_line())
    if len(games) > 1:
        print_aggregate(games)


if __name__ == "__main__":
    main()
