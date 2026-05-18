#!/usr/bin/env python3
"""
Orbit Wars comparison test harness.

Runs new agent vs a saved baseline across fixed seeds, both sides.
Default: 25 seeds (range(25)) x 2 sides = 50 games.

Primary metrics: ship delta at stage boundaries, accumulated advantage, planet delta.
Win% is a secondary metric shown last.

Usage:
    python test_agent.py
    python test_agent.py --n 20
    python test_agent.py --n 50 --turns 350
    python test_agent.py --baseline snapshots/v2.py
    python test_agent.py --debug
"""

import argparse
import importlib.util
import logging
import os
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

logging.disable(logging.INFO)

from kaggle_environments import make

NEW_AGENT        = "main.py"
DEFAULT_BASELINE = "old_top_agent.py"
DEFAULT_N        = 25
SNAPSHOT_TURNS   = [15, 40, 100, 350]  # very early, opening end, early end, mid end
STALL_THRESHOLD  = 499                 # games at or beyond this turn are stalls

_AGENT_CACHE = {}


# ── helpers ───────────────────────────────────────────────────────────────────

def _obs_get(obs, field, default=None):
    if obs is None:
        return default
    if hasattr(obs, "get"):
        return obs.get(field, default)
    return getattr(obs, field, default)


def _ships(step_obj, player_id):
    """Non-comet planet ship total for player_id."""
    try:
        obs       = step_obj.observation
        planets   = _obs_get(obs, "planets", [])
        comet_ids = set(_obs_get(obs, "comet_planet_ids", []))
        return sum(int(p[5]) for p in planets
                   if int(p[1]) == player_id and int(p[0]) not in comet_ids)
    except Exception:
        return -1


def _planets(step_obj, player_id):
    """Non-comet planet count for player_id."""
    try:
        obs       = step_obj.observation
        planets   = _obs_get(obs, "planets", [])
        comet_ids = set(_obs_get(obs, "comet_planet_ids", []))
        return sum(1 for p in planets
                   if int(p[1]) == player_id and int(p[0]) not in comet_ids)
    except Exception:
        return -1


def _production(step_obj, player_id):
    """Non-comet planet production sum for player_id."""
    try:
        obs       = step_obj.observation
        planets   = _obs_get(obs, "planets", [])
        comet_ids = set(_obs_get(obs, "comet_planet_ids", []))
        return sum(int(p[6]) for p in planets
                   if int(p[1]) == player_id and int(p[0]) not in comet_ids)
    except Exception:
        return -1


def _load_agent(path, slot):
    """Load an agent file once per worker/slot so game-level state can be reset."""
    resolved = str(Path(path).resolve())
    cache_key = (slot, resolved)
    cached = _AGENT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    module_name = f"_orbit_wars_agent_{slot}_{abs(hash(resolved))}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load agent file: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    agent_fn = getattr(module, "agent", None)
    if agent_fn is None:
        raise RuntimeError(f"Agent file does not define agent(obs): {path}")

    cached = (module, agent_fn)
    _AGENT_CACHE[cache_key] = cached
    return cached


def _reset_agent_state(module):
    ledger = getattr(module, "_target_ledger", None)
    if hasattr(ledger, "clear"):
        ledger.clear()


def run_episode(agent_paths, seed, debug=False, turns=None):
    """Run one episode and return a metrics dict."""
    try:
        modules = []
        agents = []
        for slot, path in enumerate(agent_paths):
            module, agent_fn = _load_agent(path, slot)
            modules.append(module)
            agents.append(agent_fn)
        for module in modules:
            _reset_agent_state(module)

        configuration = {"seed": seed}
        if turns is not None:
            configuration["episodeSteps"] = turns

        env = make("orbit_wars", configuration=configuration, debug=debug)
        env.run(agents)
        all_steps = env.steps
        final     = all_steps[-1]
        game_len  = len(all_steps) - 1

        rewards  = [s.reward for s in final]
        statuses = [s.status for s in final]

        p0_final = final[0]
        ships    = [_ships(p0_final, i)      for i in range(2)]
        planets  = [_planets(p0_final, i)    for i in range(2)]
        prods    = [_production(p0_final, i) for i in range(2)]

        # Per-stage snapshots — clamp to game_len if game ended early
        snapshots = {}
        for t in SNAPSHOT_TURNS:
            snap = all_steps[min(t, game_len)][0]
            snapshots[t] = {
                "ships":      [_ships(snap, i)      for i in range(2)],
                "planets":    [_planets(snap, i)     for i in range(2)],
                "production": [_production(snap, i)  for i in range(2)],
            }

        # Accumulated ship advantage from P0 perspective across all turns
        accumulated = sum(
            _ships(all_steps[t][0], 0) - _ships(all_steps[t][0], 1)
            for t in range(len(all_steps))
        )

        return dict(
            rewards=rewards,
            statuses=statuses,
            ships=ships,
            planets=planets,
            production=prods,
            game_len=game_len,
            snapshots=snapshots,
            accumulated=accumulated,
            error=None,
        )
    except Exception:
        return dict(error=traceback.format_exc())


# ── formatting ────────────────────────────────────────────────────────────────

def _fmt_reward(r):
    if r is None:
        return " ?"
    return "+1" if r > 0 else ("-1" if r < 0 else " 0")


def _print_row(seed, side, data):
    label = f"seed={seed:4d}  {side:<8}"
    if data.get("error"):
        print(f"  {label}  ERROR: {data['error'].strip().splitlines()[-1][:70]}")
        return
    rewards, statuses, ships = data["rewards"], data["statuses"], data["ships"]
    p0 = f"P0={_fmt_reward(rewards[0])} ({statuses[0]:<6})"
    p1 = f"P1={_fmt_reward(rewards[1])} ({statuses[1]:<6})"
    sh = f"ships [{ships[0]:5d} vs {ships[1]:5d}]"
    print(f"  {label}  {p0}  {p1}  {sh}  t={data['game_len']}")


def _avg(lst):
    return int(sum(lst) / len(lst)) if lst else 0


def _median(lst):
    if not lst:
        return 0
    s = sorted(lst)
    n = len(s)
    return int(s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) // 2)


def _sfmt(v):
    return f"+{v}" if v >= 0 else str(v)


# ── comparison suite ──────────────────────────────────────────────────────────

def suite_compare(baseline, seeds, debug, workers=None, turns=None):
    wins = losses = draws = errors = 0

    # Per-game outcome lists (from new agent's perspective)
    ship_deltas      = []
    planet_deltas    = []
    prod_deltas      = []
    game_lengths     = []
    accumulated_list = []

    # Stage snapshots: t → list of (ship_delta, planet_delta, prod_delta)
    snap_ships  = {t: [] for t in SNAPSHOT_TURNS}
    snap_pl     = {t: [] for t in SNAPSHOT_TURNS}
    snap_prod   = {t: [] for t in SNAPSHOT_TURNS}

    # Side-split tracking
    side_results = {"new=P0": {"W": 0, "L": 0, "D": 0, "ships": []},
                    "new=P1": {"W": 0, "L": 0, "D": 0, "ships": []}}

    # Per-outcome ship deltas
    outcome_ships = {"W": [], "L": [], "D": []}

    # Game-length buckets
    quick_games  = 0   # < 100 turns
    normal_games = 0   # 100 – STALL_THRESHOLD-1
    stall_games  = 0   # >= STALL_THRESHOLD

    jobs = []
    for seed in seeds:
        for new_is_p1 in (False, True):
            agents     = [baseline, NEW_AGENT] if new_is_p1 else [NEW_AGENT, baseline]
            new_idx    = 1 if new_is_p1 else 0
            opp_idx    = 1 - new_idx
            side_label = "new=P1" if new_is_p1 else "new=P0"
            jobs.append((seed, side_label, agents, new_idx, opp_idx))

    n_workers = workers or min(len(jobs), os.cpu_count() or 4)
    turn_label = f", max {turns} turns" if turns is not None else ""
    print(f"\n=== new vs {baseline} (both sides, {len(jobs)} games{turn_label}, {n_workers} workers) ===")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(run_episode, agents, seed, debug, turns)
                   for seed, side_label, agents, new_idx, opp_idx in jobs]

    for (seed, side_label, agents, new_idx, opp_idx), future in zip(jobs, futures):
        data = future.result()
        _print_row(seed, side_label, data)

        if data.get("error"):
            errors += 1
            continue

        r = data["rewards"][new_idx]
        outcome = "W" if r > 0 else ("L" if r < 0 else "D")
        if outcome == "W":   wins   += 1
        elif outcome == "L": losses += 1
        else:                draws  += 1

        ships   = data["ships"]
        planets = data["planets"]
        prods   = data["production"]
        gl      = data["game_len"]

        sd = ships[new_idx]   - ships[opp_idx]   if ships[new_idx]   != -1 and ships[opp_idx]   != -1 else None
        pd = planets[new_idx] - planets[opp_idx] if planets[new_idx] != -1 and planets[opp_idx] != -1 else None
        rd = prods[new_idx]   - prods[opp_idx]   if prods[new_idx]   != -1 and prods[opp_idx]   != -1 else None

        if sd is not None: ship_deltas.append(sd)
        if pd is not None: planet_deltas.append(pd)
        if rd is not None: prod_deltas.append(rd)

        game_lengths.append(gl)
        if gl < 100:                  quick_games  += 1
        elif gl < STALL_THRESHOLD:    normal_games += 1
        else:                         stall_games  += 1

        acc = data["accumulated"]
        accumulated_list.append(acc if new_idx == 0 else -acc)

        for t, snap in data["snapshots"].items():
            sv = snap["ships"]
            pv = snap["planets"]
            dv = snap["production"]
            if sv[new_idx] != -1 and sv[opp_idx] != -1:
                snap_ships[t].append(sv[new_idx] - sv[opp_idx])
            if pv[new_idx] != -1 and pv[opp_idx] != -1:
                snap_pl[t].append(pv[new_idx] - pv[opp_idx])
            if dv[new_idx] != -1 and dv[opp_idx] != -1:
                snap_prod[t].append(dv[new_idx] - dv[opp_idx])

        # Side and outcome tracking
        sr = side_results[side_label]
        sr[outcome] += 1
        if sd is not None:
            sr["ships"].append(sd)
        if sd is not None:
            outcome_ships[outcome].append(sd)

    # ── summary ───────────────────────────────────────────────────────────────
    total   = wins + losses + draws + errors
    n_clean = wins + losses + draws

    print(f"\n  ── snapshot metrics (new agent perspective, {total} games) ──")
    print(f"  {'turn':>6}   {'ships Δ':>8}   {'planets Δ':>10}   {'prod Δ':>7}")
    print(f"  {'------':>6}   {'--------':>8}   {'----------':>10}   {'-------':>7}")
    for t in SNAPSHOT_TURNS:
        actual = min(t, _avg(game_lengths)) if game_lengths else t
        s_lbl  = f"≤{t}" if stall_games > 0 else str(t)
        print(f"  {s_lbl:>6}   {_sfmt(_avg(snap_ships[t])):>8}   "
              f"{_sfmt(_avg(snap_pl[t])):>10}   {_sfmt(_avg(snap_prod[t])):>7}")
    print(f"  {'final':>6}   {_sfmt(_avg(ship_deltas)):>8}   "
          f"{_sfmt(_avg(planet_deltas)):>10}   {_sfmt(_avg(prod_deltas)):>7}")

    print(f"\n  ── accumulated advantage ──")
    print(f"  avg {_sfmt(_avg(accumulated_list))}   median {_sfmt(_median(accumulated_list))}")

    print(f"\n  ── game length distribution ──")
    print(f"  quick  (<100 turns)  : {quick_games:3d} games")
    print(f"  normal (100-{STALL_THRESHOLD-1} turns): {normal_games:3d} games")
    print(f"  stall  (≥{STALL_THRESHOLD} turns)  : {stall_games:3d} games")
    if game_lengths:
        print(f"  avg {_avg(game_lengths)} turns   median {_median(game_lengths)} turns")

    print(f"\n  ── side performance ──")
    for side in ("new=P0", "new=P1"):
        sr = side_results[side]
        n_side = sr["W"] + sr["L"] + sr["D"]
        pct    = 100.0 * sr["W"] / n_side if n_side else 0.0
        s_avg  = _sfmt(_avg(sr["ships"])) if sr["ships"] else "n/a"
        print(f"  {side}: {sr['W']}W / {sr['L']}L / {sr['D']}D  "
              f"win%={pct:.0f}%   avg ship_Δ {s_avg}")

    print(f"\n  ── ship delta by outcome ──")
    for outcome, label in (("W", "wins"), ("L", "losses"), ("D", "draws")):
        lst = outcome_ships[outcome]
        if lst:
            print(f"  {label:7}: avg {_sfmt(_avg(lst))}   median {_sfmt(_median(lst))}")

    win_pct = 100.0 * wins / n_clean if n_clean > 0 else 0.0
    print(f"\n  ── win/loss (secondary) ──")
    print(f"  {wins}W / {losses}L / {draws}D / {errors}E  "
          f"win%={win_pct:.1f}%  ({total} games vs {baseline})")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Orbit Wars comparison test harness")
    parser.add_argument(
        "--n", type=int, default=DEFAULT_N,
        help=f"Number of seeds; seeds are range(n), total games = n x 2 (default: {DEFAULT_N})",
    )
    parser.add_argument(
        "--baseline", default=DEFAULT_BASELINE,
        help=f"Path to baseline agent file (default: {DEFAULT_BASELINE})",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Pass debug=True to kaggle-environments",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Parallel workers (default: CPU count)",
    )
    parser.add_argument(
        "--turns", type=int, default=None,
        help="Optional max episode steps for faster metric screening (default: full game)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.baseline):
        print(f"Baseline agent not found: {args.baseline}")
        print("Create it with:  cp main.py old_top_agent.py")
        return

    seeds = list(range(args.n))
    print(f"New agent : {NEW_AGENT}")
    print(f"Baseline  : {args.baseline}")
    print(f"Seeds     : range({args.n})  ->  {len(seeds) * 2} total games")

    suite_compare(args.baseline, seeds, args.debug, args.workers, args.turns)


if __name__ == "__main__":
    main()
