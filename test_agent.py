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
    python test_agent.py --players 4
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
FOUR_PLAYER_AGENTS = ["main.py", "new_agent.py", "old_top_agent.py", "static_league/heuristic_1100.py"]
DEFAULT_N        = 25
SNAPSHOT_TURNS   = [15, 40, 100,200, 350]  # very early, opening end, early end, mid end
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


def _reset_pending_from_agent_fn(agent_fn):
    globals_ = getattr(agent_fn, "__globals__", {}) if agent_fn is not None else {}
    pending = globals_.get("_pending")
    pending_cls = globals_.get("PendingFleets")
    if pending_cls is not None:
        globals_["_pending"] = pending_cls()
        return True
    elif hasattr(pending, "by_target"):
        pending.by_target.clear()
        return True
    return False


def _reset_agent_state(module):
    ledger = getattr(module, "_target_ledger", None)
    if hasattr(ledger, "clear"):
        ledger.clear()
    reset_shot_log = getattr(module, "reset_shot_log", None)
    if callable(reset_shot_log):
        reset_shot_log()
    reset_shot_validator_stats = getattr(module, "reset_shot_validator_stats", None)
    if callable(reset_shot_validator_stats):
        reset_shot_validator_stats()
    reset_launch_stats = getattr(module, "reset_launch_stats", None)
    if callable(reset_launch_stats):
        reset_launch_stats()
    agent_fn = getattr(module, "agent", None)
    _reset_pending_from_agent_fn(agent_fn)
    globals_ = getattr(agent_fn, "__globals__", {}) if agent_fn is not None else {}
    _reset_pending_from_agent_fn(globals_.get("_agent"))
    try:
        from main_agent.posture import reset_combat_posture_state
        from main_agent.trace import reset_trace_state
        reset_combat_posture_state()
        reset_trace_state()
    except ImportError:
        pass


def _configure_agent_module(module, shot_threshold=None):
    if shot_threshold is not None and hasattr(module, "SHOT_VALIDATOR_THRESHOLD"):
        module.SHOT_VALIDATOR_THRESHOLD = float(shot_threshold)


def _agent_validator_stats(module):
    get_stats = getattr(module, "get_shot_validator_stats", None)
    if not callable(get_stats):
        return None
    try:
        return get_stats()
    except Exception as exc:
        return {"load_error": "stats failed: " + repr(exc)}


def _agent_launch_stats(module):
    """Per-game {launches, turns} for agents that expose get_launch_stats()
    (e.g. bc_test_agent) — drives the launches/turn scatter metric. None otherwise."""
    get_stats = getattr(module, "get_launch_stats", None)
    if not callable(get_stats):
        return None
    try:
        return get_stats()
    except Exception:
        return None


def run_episode(agent_paths, seed, debug=False, turns=None, shot_threshold=None):
    """Run one episode and return a metrics dict."""
    try:
        num_players = len(agent_paths)
        modules = []
        agents = []
        for slot, path in enumerate(agent_paths):
            module, agent_fn = _load_agent(path, slot)
            _configure_agent_module(module, shot_threshold)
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
        ships    = [_ships(p0_final, i)      for i in range(num_players)]
        planets  = [_planets(p0_final, i)    for i in range(num_players)]
        prods    = [_production(p0_final, i) for i in range(num_players)]

        # Per-stage snapshots — clamp to game_len if game ended early
        snapshots = {}
        for t in SNAPSHOT_TURNS:
            snap = all_steps[min(t, game_len)][0]
            snapshots[t] = {
                "ships":      [_ships(snap, i)      for i in range(num_players)],
                "planets":    [_planets(snap, i)     for i in range(num_players)],
                "production": [_production(snap, i)  for i in range(num_players)],
            }

        # Accumulated ship advantage from P0 perspective across all turns
        accumulated = sum(
            _ships(all_steps[t][0], 0) - _avg([
                _ships(all_steps[t][0], i) for i in range(1, num_players)
            ])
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
            agent_stats=[_agent_validator_stats(module) for module in modules],
            launch_stats=[_agent_launch_stats(module) for module in modules],
            error=None,
        )
    except Exception:
        return dict(error=traceback.format_exc())


# ── formatting ────────────────────────────────────────────────────────────────

def _fmt_reward(r):
    if r is None:
        return " ?"
    return "+1" if r > 0 else ("-1" if r < 0 else " 0")


def _outcome_for_reward(r):
    if r is None:
        return "D"
    return "W" if r > 0 else ("L" if r < 0 else "D")


def _has_error_status(data):
    return any(status == "ERROR" for status in data.get("statuses", ()))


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


def _print_4p_row(seed, slot_label, main_idx, agent_paths, data):
    label = f"seed={seed:4d}  {slot_label:<8}"
    if data.get("error"):
        print(f"  {label}  ERROR: {data['error'].strip().splitlines()[-1][:70]}")
        return
    rewards = data["rewards"]
    statuses = data["statuses"]
    ships = data["ships"]
    place = _placement_for_index(data, main_idx)
    reward_bits = " ".join(
        f"P{i}={_fmt_reward(rewards[i])}({statuses[i]:<6})"
        for i in range(len(rewards))
    )
    ship_bits = " ".join(f"P{i}:{ships[i]:4d}" for i in range(len(ships)))
    opponents = ", ".join(
        f"P{i}={Path(path).name}" for i, path in enumerate(agent_paths)
        if i != main_idx
    )
    print(
        f"  {label}  place={place}  main_reward={_fmt_reward(rewards[main_idx])}  "
        f"{reward_bits}  ships [{ship_bits}]  {opponents}  t={data['game_len']}"
    )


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


def _fmt_pct(value):
    return f"{100.0 * value:.1f}%"


def _fmt_prob(value):
    return "n/a" if value is None else f"{value:.3f}"


def _stage_drop_bits(stats):
    if not stats:
        return []
    stage_totals = {
        "early": {"considered": 0, "dropped": 0},
        "mid": {"considered": 0, "dropped": 0},
        "late": {"considered": 0, "dropped": 0},
    }
    for key, bucket in (stats.get("buckets") or {}).items():
        stage = str(key).split("|", 1)[0]
        if stage not in stage_totals:
            continue
        stage_totals[stage]["considered"] += int(bucket.get("considered") or 0)
        stage_totals[stage]["dropped"] += int(bucket.get("dropped") or 0)
    bits = []
    for stage in ("early", "mid", "late"):
        considered = stage_totals[stage]["considered"]
        dropped = stage_totals[stage]["dropped"]
        if considered:
            bits.append(f"{stage}={_fmt_pct(dropped / considered)} ({dropped}/{considered})")
        else:
            bits.append(f"{stage}=n/a")
    return bits


def _print_game_validator_drops(stats):
    bits = _stage_drop_bits(stats)
    if bits:
        print("    drops by stage: " + "  ".join(bits))


def _empty_validator_totals():
    return {
        "games": 0,
        "considered": 0,
        "dropped": 0,
        "kept": 0,
        "prob_sum_dropped": 0.0,
        "prob_sum_kept": 0.0,
        "load_errors": 0,
        "load_error_samples": {},
        "buckets": {},
        "drop_samples": [],
    }


def _add_validator_stats(totals, stats):
    if not stats:
        return
    totals["games"] += 1
    totals["considered"] += int(stats.get("considered") or 0)
    totals["dropped"] += int(stats.get("dropped") or 0)
    totals["kept"] += int(stats.get("kept") or 0)
    totals["prob_sum_dropped"] += float(stats.get("prob_sum_dropped") or 0.0)
    totals["prob_sum_kept"] += float(stats.get("prob_sum_kept") or 0.0)
    load_error = stats.get("load_error")
    if load_error:
        totals["load_errors"] += 1
        load_error = str(load_error)
        totals["load_error_samples"][load_error] = (
            totals["load_error_samples"].get(load_error, 0) + 1
        )
    for key, bucket in (stats.get("buckets") or {}).items():
        out = totals["buckets"].setdefault(key, {
            "considered": 0,
            "dropped": 0,
            "kept": 0,
            "prob_sum_dropped": 0.0,
            "prob_sum_kept": 0.0,
        })
        for field in ("considered", "dropped", "kept"):
            out[field] += int(bucket.get(field) or 0)
        for field in ("prob_sum_dropped", "prob_sum_kept"):
            out[field] += float(bucket.get(field) or 0.0)
    samples = totals["drop_samples"]
    for sample in stats.get("drop_samples") or ():
        if len(samples) >= 20:
            break
        samples.append(dict(sample))


def _print_validator_summary(totals):
    if not totals["games"]:
        return
    considered = totals["considered"]
    dropped = totals["dropped"]
    kept = totals["kept"]
    drop_rate = dropped / considered if considered else 0.0
    avg_considered = considered / totals["games"] if totals["games"] else 0.0
    avg_dropped = dropped / totals["games"] if totals["games"] else 0.0
    avg_prob_dropped = totals["prob_sum_dropped"] / dropped if dropped else None
    avg_prob_kept = totals["prob_sum_kept"] / kept if kept else None
    print(f"\n  ── shot validator ──")
    print(
        f"  games={totals['games']}  considered={considered}  "
        f"dropped={dropped}  kept={kept}  drop%={_fmt_pct(drop_rate)}"
    )
    print(
        f"  shots/game={avg_considered:.2f}  drops/game={avg_dropped:.2f}  "
        f"p_drop={_fmt_prob(avg_prob_dropped)}  p_keep={_fmt_prob(avg_prob_kept)}  "
        f"load_errors={totals['load_errors']}"
    )
    if totals["load_error_samples"]:
        print("  load_error samples:")
        for message, count in sorted(
            totals["load_error_samples"].items(),
            key=lambda item: (-item[1], item[0]),
        )[:3]:
            print(f"    {count}x {message[:180]}")
    if totals["buckets"]:
        print("\n  ── validator buckets ──")
        for key, bucket in sorted(totals["buckets"].items()):
            considered_b = bucket["considered"]
            dropped_b = bucket["dropped"]
            kept_b = bucket["kept"]
            avg_drop_p = (
                bucket["prob_sum_dropped"] / dropped_b
                if dropped_b else None
            )
            avg_keep_p = (
                bucket["prob_sum_kept"] / kept_b
                if kept_b else None
            )
            print(
                f"  {key:22s} n={considered_b:5d} "
                f"drop={_fmt_pct(dropped_b / considered_b if considered_b else 0.0):>6s} "
                f"p_drop={_fmt_prob(avg_drop_p)} p_keep={_fmt_prob(avg_keep_p)}"
            )
    if totals["drop_samples"]:
        print("\n  ── validator drop samples ──")
        for sample in totals["drop_samples"][:10]:
            print(
                "  "
                f"t={sample.get('turn')} {sample.get('stage')} {sample.get('priority')} "
                f"#{sample.get('source_id')}->{sample.get('target_id')} "
                f"ships={sample.get('ships')} eta={sample.get('eta')} "
                f"p={_fmt_prob(sample.get('prob'))} th={_fmt_prob(sample.get('threshold'))} "
                f"score={_sfmt(round(sample.get('biased_score') or 0))} "
                f"need={sample.get('capture_need')} mult={_fmt_prob(sample.get('send_mult'))} "
                f"prod={sample.get('target_production')} "
                f"src_after={sample.get('source_after_send_ships')} "
                f"src_margin={sample.get('source_after_send_reserve_margin')}"
            )


def _rank_for_index(rewards, idx):
    reward = rewards[idx]
    if reward is None:
        return len(rewards)
    return 1 + sum(other is not None and other > reward for other in rewards)


def _placement_for_index(data, idx):
    keys = []
    for player_idx, reward in enumerate(data["rewards"]):
        keys.append((
            reward if reward is not None else -10**9,
            data["production"][player_idx],
            data["planets"][player_idx],
            data["ships"][player_idx],
        ))
    mine = keys[idx]
    return 1 + sum(key > mine for key in keys)


def _delta_vs_others(values, idx):
    if values[idx] == -1:
        return None
    others = [value for i, value in enumerate(values) if i != idx and value != -1]
    if not others:
        return None
    return values[idx] - _avg(others)


# ── comparison suite ──────────────────────────────────────────────────────────

def suite_compare(baseline, seeds, debug, workers=None, turns=None, shot_threshold=None):
    wins = losses = draws = errors = 0

    # Per-game outcome lists (from new agent's perspective)
    ship_deltas      = []
    planet_deltas    = []
    prod_deltas      = []
    game_lengths     = []
    accumulated_list = []
    launch_totals    = {"launches": 0, "turns": 0, "games": 0}  # new-agent scatter metric

    # Stage snapshots: t → list of (ship_delta, planet_delta, prod_delta)
    snap_ships  = {t: [] for t in SNAPSHOT_TURNS}
    snap_pl     = {t: [] for t in SNAPSHOT_TURNS}
    snap_prod   = {t: [] for t in SNAPSHOT_TURNS}
    snap_ships_by_outcome = {o: {t: [] for t in SNAPSHOT_TURNS} for o in ("W", "L", "D")}

    # Side-split tracking
    side_results = {"new=P0": {"W": 0, "L": 0, "D": 0, "ships": []},
                    "new=P1": {"W": 0, "L": 0, "D": 0, "ships": []}}

    # Per-outcome ship deltas
    outcome_ships = {"W": [], "L": [], "D": []}
    validator_totals = _empty_validator_totals()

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
        futures = [executor.submit(run_episode, agents, seed, debug, turns, shot_threshold)
                   for seed, side_label, agents, new_idx, opp_idx in jobs]

    for (seed, side_label, agents, new_idx, opp_idx), future in zip(jobs, futures):
        data = future.result()
        _print_row(seed, side_label, data)

        if data.get("error") or _has_error_status(data):
            errors += 1
            continue

        agent_stats = data.get("agent_stats") or []
        if new_idx < len(agent_stats):
            _print_game_validator_drops(agent_stats[new_idx])
            _add_validator_stats(validator_totals, agent_stats[new_idx])

        launch_stats = data.get("launch_stats") or []
        ls = launch_stats[new_idx] if new_idx < len(launch_stats) else None
        if ls and ls.get("turns"):
            launch_totals["launches"] += int(ls["launches"])
            launch_totals["turns"] += int(ls["turns"])
            launch_totals["games"] += 1

        r = data["rewards"][new_idx]
        outcome = _outcome_for_reward(r)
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
                snap_ships_by_outcome[outcome][t].append(sv[new_idx] - sv[opp_idx])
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

    if losses > 0:
        print(f"\n  ── snapshot ships (losses only, {losses} games) ──")
        print(f"  {'turn':>6}   {'ships Δ':>8}")
        print(f"  {'------':>6}   {'--------':>8}")
        for t in SNAPSHOT_TURNS:
            lst = snap_ships_by_outcome["L"][t]
            if lst:
                print(f"  {t:>6}   {_sfmt(_avg(lst)):>8}")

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
    sr0 = side_results["new=P0"]
    sr1 = side_results["new=P1"]
    n0  = sr0["W"] + sr0["L"] + sr0["D"]
    n1  = sr1["W"] + sr1["L"] + sr1["D"]
    p0_pct = 100.0 * sr0["W"] / n0 if n0 else 0.0
    p1_pct = 100.0 * sr1["W"] / n1 if n1 else 0.0
    if abs(p0_pct - p1_pct) > 15:
        print(f"  !! side asymmetry: {abs(p0_pct - p1_pct):.0f}pp gap"
              f" (P0={p0_pct:.0f}% vs P1={p1_pct:.0f}%)")

    print(f"\n  ── ship delta by outcome ──")
    for outcome, label in (("W", "wins"), ("L", "losses"), ("D", "draws")):
        lst = outcome_ships[outcome]
        if lst:
            print(f"  {label:7}: avg {_sfmt(_avg(lst))}   median {_sfmt(_median(lst))}")

    _print_validator_summary(validator_totals)

    if launch_totals["games"]:
        lpt = launch_totals["launches"] / max(1, launch_totals["turns"])
        print(f"\n  ── launches/turn (new agent, {launch_totals['games']} games) ──")
        print(f"  {lpt:.2f} launches/turn  "
              f"({launch_totals['launches']} launches / {launch_totals['turns']} turns)")

    win_pct = 100.0 * wins / n_clean if n_clean > 0 else 0.0
    print(f"\n  ── win/loss (secondary) ──")
    print(f"  {wins}W / {losses}L / {draws}D / {errors}E  "
          f"win%={win_pct:.1f}%  ({total} games vs {baseline})")


def suite_compare_four_player(agent_paths, seeds, debug, workers=None, turns=None, shot_threshold=None):
    errors = 0
    wins = 0
    place_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    places = []
    ship_deltas = []
    planet_deltas = []
    prod_deltas = []
    game_lengths = []
    slot_results = {
        f"main=P{slot}": {"wins": 0, "games": 0, "places": [], "ships": []}
        for slot in range(4)
    }
    snap_ships = {t: [] for t in SNAPSHOT_TURNS}
    snap_pl = {t: [] for t in SNAPSHOT_TURNS}
    snap_prod = {t: [] for t in SNAPSHOT_TURNS}
    validator_totals = _empty_validator_totals()

    opponents = [path for path in agent_paths if path != NEW_AGENT]
    jobs = []
    for seed in seeds:
        for main_idx in range(4):
            agents = []
            opp_iter = iter(opponents)
            for slot in range(4):
                agents.append(NEW_AGENT if slot == main_idx else next(opp_iter))
            jobs.append((seed, f"main=P{main_idx}", agents, main_idx))

    n_workers = workers or min(len(jobs), os.cpu_count() or 4)
    turn_label = f", max {turns} turns" if turns is not None else ""
    print(f"\n=== 4-player suite ({len(jobs)} games{turn_label}, {n_workers} workers) ===")
    print("Agents:")
    for path in agent_paths:
        print(f"  - {path}")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(run_episode, agents, seed, debug, turns, shot_threshold)
            for seed, slot_label, agents, main_idx in jobs
        ]

    for (seed, slot_label, agents, main_idx), future in zip(jobs, futures):
        data = future.result()
        _print_4p_row(seed, slot_label, main_idx, agents, data)

        if data.get("error"):
            errors += 1
            continue

        agent_stats = data.get("agent_stats") or []
        if main_idx < len(agent_stats):
            _print_game_validator_drops(agent_stats[main_idx])
            _add_validator_stats(validator_totals, agent_stats[main_idx])

        rewards = data["rewards"]
        place = _placement_for_index(data, main_idx)
        place_counts[place] = place_counts.get(place, 0) + 1
        places.append(place)
        if _rank_for_index(rewards, main_idx) == 1:
            wins += 1

        ships = data["ships"]
        planets = data["planets"]
        prods = data["production"]
        gl = data["game_len"]
        game_lengths.append(gl)

        sd = _delta_vs_others(ships, main_idx)
        pd = _delta_vs_others(planets, main_idx)
        rd = _delta_vs_others(prods, main_idx)
        if sd is not None:
            ship_deltas.append(sd)
        if pd is not None:
            planet_deltas.append(pd)
        if rd is not None:
            prod_deltas.append(rd)

        for t, snap in data["snapshots"].items():
            sd_t = _delta_vs_others(snap["ships"], main_idx)
            pd_t = _delta_vs_others(snap["planets"], main_idx)
            rd_t = _delta_vs_others(snap["production"], main_idx)
            if sd_t is not None:
                snap_ships[t].append(sd_t)
            if pd_t is not None:
                snap_pl[t].append(pd_t)
            if rd_t is not None:
                snap_prod[t].append(rd_t)

        sr = slot_results[slot_label]
        sr["games"] += 1
        sr["wins"] += 1 if _rank_for_index(rewards, main_idx) == 1 else 0
        sr["places"].append(place)
        if sd is not None:
            sr["ships"].append(sd)

    clean = len(places)
    total = clean + errors
    avg_place = sum(places) / clean if clean else 0.0
    win_pct = 100.0 * wins / clean if clean else 0.0

    print(f"\n  ── snapshot metrics (main.py vs average opponent, {total} games) ──")
    print(f"  {'turn':>6}   {'ships Δ':>8}   {'planets Δ':>10}   {'prod Δ':>7}")
    print(f"  {'------':>6}   {'--------':>8}   {'----------':>10}   {'-------':>7}")
    for t in SNAPSHOT_TURNS:
        print(f"  {t:>6}   {_sfmt(_avg(snap_ships[t])):>8}   "
              f"{_sfmt(_avg(snap_pl[t])):>10}   {_sfmt(_avg(snap_prod[t])):>7}")
    print(f"  {'final':>6}   {_sfmt(_avg(ship_deltas)):>8}   "
          f"{_sfmt(_avg(planet_deltas)):>10}   {_sfmt(_avg(prod_deltas)):>7}")

    print(f"\n  ── placement performance ──")
    print(f"  avg place {avg_place:.2f}   reward-wins {wins}/{clean} ({win_pct:.1f}%)   errors {errors}")
    print("  placement tie-break: reward, then production, planets, ships")
    for place in sorted(place_counts):
        print(f"  place {place}: {place_counts[place]:3d} games")

    print(f"\n  ── slot performance ──")
    for slot_label in sorted(slot_results):
        sr = slot_results[slot_label]
        avg_slot_place = sum(sr["places"]) / len(sr["places"]) if sr["places"] else 0.0
        slot_win_pct = 100.0 * sr["wins"] / sr["games"] if sr["games"] else 0.0
        s_avg = _sfmt(_avg(sr["ships"])) if sr["ships"] else "n/a"
        print(
            f"  {slot_label}: avg_place={avg_slot_place:.2f}  "
            f"wins={sr['wins']}/{sr['games']} ({slot_win_pct:.0f}%)  "
            f"avg ship_Δ {s_avg}"
        )

    print(f"\n  ── game length ──")
    if game_lengths:
        print(f"  avg {_avg(game_lengths)} turns   median {_median(game_lengths)} turns")

    _print_validator_summary(validator_totals)


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    global NEW_AGENT
    parser = argparse.ArgumentParser(description="Orbit Wars comparison test harness")
    parser.add_argument(
        "--agent", default=NEW_AGENT,
        help=f"Agent-under-test file (default: {NEW_AGENT})",
    )
    parser.add_argument(
        "--n", type=int, default=DEFAULT_N,
        help=f"Number of seeds; seeds are range(n) (default: {DEFAULT_N})",
    )
    parser.add_argument(
        "--players", type=int, choices=(2, 4), default=2,
        help="Run the 2-player baseline suite or 4-player battle royale suite (default: 2)",
    )
    parser.add_argument(
        "--baseline", default=DEFAULT_BASELINE,
        help=f"2-player baseline agent file (default: {DEFAULT_BASELINE})",
    )
    parser.add_argument(
        "--four-agents", nargs=4, default=FOUR_PLAYER_AGENTS,
        metavar=("MAIN", "OPP1", "OPP2", "OPP3"),
        help="4-player agents; MAIN is rotated through all slots",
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
    parser.add_argument(
        "--shot-threshold", type=float, default=None,
        help=(
            "Override SHOT_VALIDATOR_THRESHOLD for agents that define it "
            "(default: use the agent file value)"
        ),
    )
    parser.add_argument(
        "--canary", default=None,
        metavar="PATH",
        help="Run a second suite vs this baseline after the main one (absolute-strength check)",
    )
    args = parser.parse_args()

    NEW_AGENT = args.agent
    seeds = list(range(args.n))

    if args.players == 4:
        missing = [path for path in args.four_agents if not os.path.exists(path)]
        if missing:
            print(f"4-player agent file(s) not found: {', '.join(missing)}")
            return
        if args.four_agents[0] != NEW_AGENT:
            print(f"4-player MAIN must be {NEW_AGENT}; got {args.four_agents[0]}")
            return
        print(f"New agent : {NEW_AGENT}")
        print(f"Opponents : {', '.join(args.four_agents[1:])}")
        print(f"Seeds     : range({args.n})  ->  {len(seeds) * 4} total games")
        if args.shot_threshold is not None:
            print(f"Shot threshold override: {args.shot_threshold:.2f}")
        suite_compare_four_player(
            args.four_agents, seeds, args.debug, args.workers,
            args.turns, args.shot_threshold,
        )
        return

    if not os.path.exists(args.baseline):
        print(f"Baseline agent not found: {args.baseline}")
        print("Create it with:  cp main.py old_top_agent.py")
        return

    print(f"New agent : {NEW_AGENT}")
    print(f"Baseline  : {args.baseline}")
    print(f"Seeds     : range({args.n})  ->  {len(seeds) * 2} total games")
    if args.shot_threshold is not None:
        print(f"Shot threshold override: {args.shot_threshold:.2f}")
    suite_compare(
        args.baseline, seeds, args.debug, args.workers,
        args.turns, args.shot_threshold,
    )

    if args.canary:
        if not os.path.exists(args.canary):
            print(f"\nCanary baseline not found: {args.canary}")
        else:
            print(f"\nNew agent : {NEW_AGENT}")
            print(f"Canary    : {args.canary}")
            print(f"Seeds     : range({args.n})  ->  {len(seeds) * 2} total games")
            if args.shot_threshold is not None:
                print(f"Shot threshold override: {args.shot_threshold:.2f}")
            suite_compare(
                args.canary, seeds, args.debug, args.workers,
                args.turns, args.shot_threshold,
            )


if __name__ == "__main__":
    main()
