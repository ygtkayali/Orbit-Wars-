#!/usr/bin/env python3
"""Tune main_agent constants with paired-seed Orbit Wars evaluations.

The script keeps tuning isolated from source edits. Candidate values are passed
through ORBIT_WARS_CONSTANT_OVERRIDES, so main_agent/constants.py only changes
when a human copies an accepted result back into the file.
"""

import argparse
import json
import math
import os
import random
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from main_agent import constants
from test_agent import (
    DEFAULT_BASELINE,
    NEW_AGENT,
    SNAPSHOT_TURNS,
    STALL_THRESHOLD,
    run_episode,
)
import test_agent


SEED_SPLITS = {
    "smoke": tuple(range(0, 5)),
    "tune": tuple(range(1000, 1100)),
    "validation": tuple(range(2000, 2050)),
    "holdout": tuple(range(3000, 3075)),
}

INTEGER_CONSTANTS = {
    "EARLY_END",
    "MID_END",
    "OPENING_SAFE_END",
    "OPENING_END",
    "MAX_INBOUND_ETA",
    "STATIC_BUFFER_PROD_THRESHOLD",
    "LOCAL_STRIKE_GROUP_SIZE",
    "LOCAL_STRIKE_CANDIDATES",
    "LOCAL_STRIKE_FINISH_PLANETS",
    "LOCAL_STRIKE_BIG_TARGET",
    "COOP_MIN_PRODUCTION",
    "COOP_MAX_ETA",
    "COOP_MIN_MEMBER_SEND",
    "BR_POSTURE_MIN_TURN",
    "DEFENSIVE_THREAT_COUNT",
    "DEFENSIVE_HARD_THREAT_COUNT",
    "FUTURE_THREAT_HORIZON",
    "EXPOSURE_HORIZON",
    "CRITICAL_FIRE_BUFFER",
    "CRITICAL_ATTACK_MIN_PROD",
    "MIN_SHIPS_REINFORCE",
    "FUNNEL_MIN_SEND",
    "FUNNEL_MAX_ETA",
    "TARGET_CHECK_LIMIT",
    "BR_ENEMY_BATTLE_MAX_ETA",
    "BR_ENEMY_BATTLE_WEAK_SHIPS",
    "BR_OPENING_NEUTRAL_TURN_LIMIT",
    "BR_ROTATING_NEUTRAL_LONG_TRAVEL",
}

MIN_VALUES = {
    "OPENING_SAFE_END": 1,
    "OPENING_END": 5,
    "EARLY_END": 30,
    "MID_END": 150,
    "MAX_INBOUND_ETA": 10,
    "HOLD_HALFLIFE": 1.0,
    "HOLD_HALFLIFE_EARLY": 1.0,
    "ORBITAL_BUFFER_AV_REF": 0.001,
    "SECURITY_HALFLIFE": 1.0,
    "EXPOSED_SECURITY_THRESHOLD": 0.05,
    "FUTURE_THREAT_HORIZON": 1,
    "EXPOSURE_HORIZON": 1,
    "FUNNEL_SEND_FRAC": 0.05,
    "FUNNEL_MIN_SEND": 1,
    "FUNNEL_MAX_ETA": 1,
    "INBOUND_THREAT_WEIGHT": 0.0,
    "EXPOSURE_WEIGHT": 0.0,
    "CLOSING_THREAT_WEIGHT": 0.0,
    "CRITICAL_FIRE_BUFFER": 0,
    "CRITICAL_ATTACK_MIN_PROD": 1,
    "MIN_SHIPS_REINFORCE": 1,
    "NEUTRAL_BUFFER_DIST_CAP": 1.0,
    "NEUTRAL_BUFFER_MIN_MULT": 1.0,
    "TARGET_CHECK_LIMIT": 1,
}

MAX_VALUES = {
    "EXPOSED_SECURITY_THRESHOLD": 0.95,
    "TARGET_CHECK_LIMIT": 8,
    "STATIC_BUFFER_PROD_THRESHOLD": 8,
    "LOCAL_STRIKE_GROUP_SIZE": 10,
    "LOCAL_STRIKE_CANDIDATES": 16,
    "LOCAL_STRIKE_FINISH_PLANETS": 10,
    "DEFENSIVE_THREAT_COUNT": 6,
    "DEFENSIVE_HARD_THREAT_COUNT": 8,
    "FUTURE_THREAT_HORIZON": 30,
    "EXPOSURE_HORIZON": 45,
    "FUNNEL_SEND_FRAC": 1.0,
    "FUNNEL_MIN_SEND": 40,
    "FUNNEL_MAX_ETA": 50,
    "CRITICAL_FIRE_BUFFER": 8,
    "CRITICAL_ATTACK_MIN_PROD": 8,
    "MIN_SHIPS_REINFORCE": 40,
}


def _base_value(name):
    return getattr(constants, name)


def _range_for(name):
    value = _base_value(name)
    if name in INTEGER_CONSTANTS:
        lo = int(math.floor(value * 0.7))
        hi = int(math.ceil(value * 1.3))
        if value == 0:
            hi = 4
        lo = max(MIN_VALUES.get(name, 0), lo)
        hi = min(MAX_VALUES.get(name, max(lo + 1, hi)), hi)
        return lo, max(lo, hi)

    lo = float(value) * 0.7
    hi = float(value) * 1.3
    if value == 0:
        hi = 0.5
    lo = max(MIN_VALUES.get(name, 0.0), lo)
    hi = min(MAX_VALUES.get(name, max(lo + 0.001, hi)), hi)
    return lo, max(lo, hi)


def _sample_value(name, rng):
    lo, hi = _range_for(name)
    if name in INTEGER_CONSTANTS:
        return rng.randint(int(lo), int(hi))
    return round(rng.uniform(float(lo), float(hi)), 4)


def sample_overrides(batch_names, rng):
    names = []
    for batch_name in batch_names:
        names.extend(constants.TUNING_BATCHES[batch_name])
    return {name: _sample_value(name, rng) for name in names}


def _clear_agent_modules():
    test_agent._AGENT_CACHE.clear()
    for module_name in list(sys.modules):
        if module_name == "main" or module_name.startswith("main_agent"):
            sys.modules.pop(module_name, None)


def _is_new_agent_path(path):
    try:
        return Path(path).resolve() == (REPO_ROOT / NEW_AGENT).resolve()
    except OSError:
        return path == NEW_AGENT


def _set_override_env(overrides):
    if overrides:
        os.environ["ORBIT_WARS_CONSTANT_OVERRIDES"] = json.dumps(overrides, sort_keys=True)
    else:
        os.environ.pop("ORBIT_WARS_CONSTANT_OVERRIDES", None)


def run_episode_with_overrides(agent_paths, seed, overrides, debug=False, turns=None):
    """Run one episode with overrides scoped to NEW_AGENT only."""
    old_env = os.environ.get("ORBIT_WARS_CONSTANT_OVERRIDES")
    try:
        num_players = len(agent_paths)
        modules = []
        agents = []
        for slot, path in enumerate(agent_paths):
            if _is_new_agent_path(path):
                _set_override_env(overrides)
            else:
                os.environ.pop("ORBIT_WARS_CONSTANT_OVERRIDES", None)
            module, agent_fn = test_agent._load_agent(path, slot)
            modules.append(module)
            agents.append(agent_fn)
        os.environ.pop("ORBIT_WARS_CONSTANT_OVERRIDES", None)

        for module in modules:
            test_agent._reset_agent_state(module)

        configuration = {"seed": seed}
        if turns is not None:
            configuration["episodeSteps"] = turns

        env = test_agent.make("orbit_wars", configuration=configuration, debug=debug)
        env.run(agents)
        all_steps = env.steps
        final = all_steps[-1]
        game_len = len(all_steps) - 1

        rewards = [s.reward for s in final]
        statuses = [s.status for s in final]

        p0_final = final[0]
        ships = [test_agent._ships(p0_final, i) for i in range(num_players)]
        planets = [test_agent._planets(p0_final, i) for i in range(num_players)]
        prods = [test_agent._production(p0_final, i) for i in range(num_players)]

        snapshots = {}
        for turn in SNAPSHOT_TURNS:
            snap = all_steps[min(turn, game_len)][0]
            snapshots[turn] = {
                "ships": [test_agent._ships(snap, i) for i in range(num_players)],
                "planets": [test_agent._planets(snap, i) for i in range(num_players)],
                "production": [test_agent._production(snap, i) for i in range(num_players)],
            }

        accumulated = sum(
            test_agent._ships(all_steps[t][0], 0) - test_agent._avg([
                test_agent._ships(all_steps[t][0], i) for i in range(1, num_players)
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
            error=None,
        )
    except Exception:
        return dict(error=traceback.format_exc())
    finally:
        if old_env is None:
            os.environ.pop("ORBIT_WARS_CONSTANT_OVERRIDES", None)
        else:
            os.environ["ORBIT_WARS_CONSTANT_OVERRIDES"] = old_env


def _run_job(job):
    seed, new_is_p1, overrides, baseline, debug, turns = job
    _clear_agent_modules()

    agents = [baseline, NEW_AGENT] if new_is_p1 else [NEW_AGENT, baseline]
    new_idx = 1 if new_is_p1 else 0
    opp_idx = 1 - new_idx
    data = run_episode_with_overrides(agents, seed, overrides, debug=debug, turns=turns)
    return seed, new_idx, opp_idx, data


def _avg(values):
    return sum(values) / len(values) if values else 0.0


def _outcome_for_reward(reward):
    if reward is None:
        return "draw"
    if reward > 0:
        return "win"
    if reward < 0:
        return "loss"
    return "draw"


def _is_terminal_game(data, turns):
    if turns is not None and data["game_len"] >= max(0, turns - 1):
        return False
    statuses = data.get("statuses") or []
    if all(status == "DONE" for status in statuses):
        return True
    return False


def _is_stall_game(data):
    return data["game_len"] >= STALL_THRESHOLD


_PAIRED_BOOTSTRAP_SEED = 20260531
_PAIRED_BOOTSTRAP_ITERS = 2000


def _bootstrap_ci(diffs, iters=_PAIRED_BOOTSTRAP_ITERS, alpha=0.05):
    """Percentile bootstrap CI for the mean of paired per-seed differences.

    Seeded so the same diffs always yield the same interval (reproducible runs).
    """
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(_PAIRED_BOOTSTRAP_SEED)
    means = []
    for _ in range(iters):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[int((1 - alpha / 2) * iters)]
    return lo, hi


def _paired_stats(candidate_per_game, reference_per_game):
    """Compare a candidate to the current reference on matched (seed, side) pairs.

    Uses Common Random Numbers: each pair faces the same deterministic opponent on
    the same map for both runs, so the per-game win-indicator difference isolates
    the effect of the constant change and cancels map-to-map variance.
    """
    keys = sorted(set(candidate_per_game) & set(reference_per_game))
    matched = len(keys)
    if matched == 0:
        return {
            "matched": 0, "wins_gained": 0, "wins_lost": 0, "net": 0,
            "win_rate_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0,
            "significant": False,
        }
    diffs = []
    gained = lost = 0
    for key in keys:
        cand_win = 1 if candidate_per_game[key] > 0 else 0
        ref_win = 1 if reference_per_game[key] > 0 else 0
        diff = cand_win - ref_win
        diffs.append(diff)
        if diff > 0:
            gained += 1
        elif diff < 0:
            lost += 1
    net = gained - lost
    lo, hi = _bootstrap_ci(diffs)
    return {
        "matched": matched,
        "wins_gained": gained,
        "wins_lost": lost,
        "net": net,
        "win_rate_delta": round(net / matched, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "significant": lo > 0,
    }


def _improvement_score(metrics, current_metrics):
    """Selection score for a candidate vs current, with guardrails.

    A candidate counts as an improvement only when it does not regress the
    error/stall guardrails and its paired win-rate gain is significant (bootstrap
    CI lower bound above zero). Otherwise it scores -inf, so noise inside the CI is
    never selected over leaving the constants unchanged.
    """
    paired = metrics.get("paired") or {}
    eligible = (
        metrics["errors"] <= current_metrics["errors"]
        and metrics["stall_count"] <= current_metrics["stall_count"]
    )
    improved = bool(eligible and paired.get("significant") and paired.get("net", 0) > 0)
    score = paired.get("win_rate_delta", 0.0) if improved else float("-inf")
    return score, improved, eligible


def _rank_improvements(records, current_metrics):
    """Records that are significant improvements vs current, best paired delta first."""
    scored = []
    for record in records:
        score, improved, _eligible = _improvement_score(record["metrics"], current_metrics)
        if improved:
            scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [record for _score, record in scored]


def _evaluate_split(records, split, args):
    """Re-evaluate each record's overrides on a fresh split with its own reference.

    Returns (entries, current_metrics). Each entry carries the paired stats and the
    improvement decision for that record against this split's current reference.
    """
    seeds = SEED_SPLITS[split]
    current = evaluate_overrides({}, seeds, args.baseline, args.debug, args.workers, args.turns)
    reference = current.pop("per_game")
    current["paired"] = None
    entries = []
    for record in records:
        metrics = evaluate_overrides(
            record["overrides"], seeds, args.baseline, args.debug, args.workers, args.turns
        )
        metrics["paired"] = _paired_stats(metrics.pop("per_game"), reference)
        score, improved, eligible = _improvement_score(metrics, current)
        entries.append({
            "trial": record["trial"],
            "overrides": record["overrides"],
            "score": None if score == float("-inf") else round(score, 4),
            "improved": improved,
            "eligible": eligible,
            "paired": metrics["paired"],
            "objective": metrics["objective"],
            "win_rate": metrics["win_rate"],
            "stall_count": metrics["stall_count"],
            "errors": metrics["errors"],
        })
    return entries, current


def gate_candidates(payload, args):
    """Confirm search winners on held-out splits to defeat winner's-curse overfitting.

    Protocol: rank the search-split improvements, take the top-K, re-rank them on the
    validation split (cull lucky candidates), then confirm the single validation
    winner once on the holdout split. A candidate is only accepted if it is still a
    significant, guardrail-clean improvement on holdout.
    """
    trials = payload["trials"]
    current_search = next((t["metrics"] for t in trials if t.get("trial") == "current"), None)
    candidates = [t for t in trials if t.get("trial") != "current"]
    result = {
        "top_k": args.top_k,
        "search_split": args.split,
        "tune_top": [],
        "stages": [],
        "accepted": None,
        "note": None,
    }
    if current_search is None or not candidates:
        result["note"] = "no candidates to gate"
        return result

    top = _rank_improvements(candidates, current_search)[: args.top_k]
    result["tune_top"] = [t["trial"] for t in top]
    if not top:
        result["note"] = f"no candidate was a significant improvement on the {args.split} split"
        return result

    # Stage A: validation re-ranking of the top-K.
    val_split = "validation" if args.split != "validation" else "tune"
    val_entries, _ = _evaluate_split(top, val_split, args)
    val_passed = sorted(
        (e for e in val_entries if e["improved"]), key=lambda e: e["score"], reverse=True
    )
    result["stages"].append({
        "split": val_split,
        "candidates": val_entries,
        "passed": [e["trial"] for e in val_passed],
    })
    if not val_passed:
        result["note"] = f"no top-{args.top_k} candidate confirmed on {val_split}"
        return result
    winner = val_passed[0]

    # Stage B: single-shot holdout confirmation of the validation winner.
    hold_split = "holdout" if args.split != "holdout" else "validation"
    hold_entries, _ = _evaluate_split([winner], hold_split, args)
    entry = hold_entries[0]
    result["stages"].append({
        "split": hold_split,
        "candidates": hold_entries,
        "passed": [entry["trial"]] if entry["improved"] else [],
    })
    if entry["improved"]:
        result["accepted"] = {
            "trial": winner["trial"],
            "overrides": winner["overrides"],
            "validation": winner["paired"],
            "holdout": entry["paired"],
        }
    else:
        result["note"] = f"validation winner trial {winner['trial']} did not confirm on {hold_split}"
    return result


def _print_gating(gating):
    print(f"  search-split top-{gating['top_k']}: {gating['tune_top']}")
    for stage in gating["stages"]:
        print(f"  [{stage['split']}] passed={stage['passed']}")
        for entry in stage["candidates"]:
            paired = entry["paired"]
            mark = "*" if entry["improved"] else ("x" if not entry["eligible"] else " ")
            print(
                f"    trial={entry['trial']}{mark} "
                f"delta={paired['win_rate_delta']:+.4f} net={paired['net']:+d} "
                f"(+{paired['wins_gained']}/-{paired['wins_lost']}) "
                f"ci=[{paired['ci_low']:+.4f},{paired['ci_high']:+.4f}] sig={paired['significant']}"
            )
    accepted = gating["accepted"]
    if accepted:
        hold = accepted["holdout"]
        print(
            f"  ACCEPTED trial={accepted['trial']} on holdout: "
            f"delta={hold['win_rate_delta']:+.4f} ci=[{hold['ci_low']:+.4f},{hold['ci_high']:+.4f}] "
            f"-> copy these overrides into constants.py"
        )
        print(f"  accepted overrides: {json.dumps(accepted['overrides'], sort_keys=True)}")
    else:
        print(f"  ACCEPTED none ({gating['note']})")


def evaluate_overrides(overrides, seeds, baseline, debug=False, workers=None, turns=None):
    jobs = [
        (seed, new_is_p1, overrides, baseline, debug, turns)
        for seed in seeds
        for new_is_p1 in (False, True)
    ]
    max_workers = workers or min(len(jobs), os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_run_job, jobs))

    raw_wins = raw_losses = raw_draws = 0
    wins = losses = draws = errors = 0
    truncated_count = 0
    stall_count = 0
    terminal_count = 0
    scored_count = 0
    status_counts = {}
    ship_deltas = []
    planet_deltas = []
    prod_deltas = []
    accumulated = []
    game_lengths = []
    per_game = {}
    snap_ships = {turn: [] for turn in SNAPSHOT_TURNS}
    snap_planets = {turn: [] for turn in SNAPSHOT_TURNS}
    snap_prod = {turn: [] for turn in SNAPSHOT_TURNS}
    side = {
        "new=P0": {"wins": 0, "losses": 0, "draws": 0, "raw_wins": 0, "raw_losses": 0, "raw_draws": 0},
        "new=P1": {"wins": 0, "losses": 0, "draws": 0, "raw_wins": 0, "raw_losses": 0, "raw_draws": 0},
    }

    for seed, new_idx, opp_idx, data in results:
        if data.get("error"):
            errors += 1
            continue
        reward = data["rewards"][new_idx]
        side_key = "new=P1" if new_idx == 1 else "new=P0"
        raw_outcome = _outcome_for_reward(reward)
        if raw_outcome == "win":
            raw_wins += 1
            side[side_key]["raw_wins"] += 1
        elif raw_outcome == "loss":
            raw_losses += 1
            side[side_key]["raw_losses"] += 1
        else:
            raw_draws += 1
            side[side_key]["raw_draws"] += 1

        # Common Random Numbers key: same (seed, side) faces the same deterministic
        # opponent on the same map, so this outcome is paired across candidate runs.
        per_game[(seed, new_idx)] = 1 if raw_outcome == "win" else (-1 if raw_outcome == "loss" else 0)

        terminal = _is_terminal_game(data, turns)
        stalled = _is_stall_game(data)
        if terminal:
            terminal_count += 1
        else:
            truncated_count += 1
        if stalled:
            stall_count += 1
        status_key = ",".join(str(status) for status in data.get("statuses", ()))
        status_counts[status_key] = status_counts.get(status_key, 0) + 1

        if terminal and not stalled:
            scored_count += 1
            if raw_outcome == "win":
                wins += 1
                side[side_key]["wins"] += 1
            elif raw_outcome == "loss":
                losses += 1
                side[side_key]["losses"] += 1
            else:
                draws += 1
                side[side_key]["draws"] += 1

        ships = data["ships"]
        planets = data["planets"]
        prods = data["production"]
        ship_deltas.append(ships[new_idx] - ships[opp_idx])
        planet_deltas.append(planets[new_idx] - planets[opp_idx])
        prod_deltas.append(prods[new_idx] - prods[opp_idx])
        game_lengths.append(data["game_len"])
        accumulated.append(data["accumulated"] if new_idx == 0 else -data["accumulated"])

        for turn, snap in data["snapshots"].items():
            if data["game_len"] < turn:
                continue
            snap_ships[turn].append(snap["ships"][new_idx] - snap["ships"][opp_idx])
            snap_planets[turn].append(snap["planets"][new_idx] - snap["planets"][opp_idx])
            snap_prod[turn].append(snap["production"][new_idx] - snap["production"][opp_idx])

    raw_clean = raw_wins + raw_losses + raw_draws
    raw_win_rate = raw_wins / raw_clean if raw_clean else 0.0
    win_rate = wins / scored_count if scored_count else 0.0
    side_gap = abs(side["new=P0"]["wins"] - side["new=P1"]["wins"])
    objective = (
        1000.0 * win_rate
        + 0.02 * _avg(accumulated)
        + 2.0 * _avg(snap_prod.get(100, []))
        + 1.0 * _avg(snap_prod.get(350, []))
        + 0.2 * _avg(ship_deltas)
        - 500.0 * errors
        - 35.0 * stall_count
        - 10.0 * truncated_count
        - 10.0 * side_gap
    )

    return {
        "per_game": per_game,
        "objective": round(objective, 4),
        "games": len(results),
        "clean_games": raw_clean,
        "terminal_games": terminal_count,
        "scored_games": scored_count,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "raw_wins": raw_wins,
        "raw_losses": raw_losses,
        "raw_draws": raw_draws,
        "errors": errors,
        "win_rate": round(win_rate, 4),
        "raw_win_rate": round(raw_win_rate, 4),
        "avg_ship_delta": round(_avg(ship_deltas), 2),
        "avg_planet_delta": round(_avg(planet_deltas), 2),
        "avg_prod_delta": round(_avg(prod_deltas), 2),
        "avg_accumulated": round(_avg(accumulated), 2),
        "avg_game_len": round(_avg(game_lengths), 2),
        "stall_count": stall_count,
        "truncated_count": truncated_count,
        "status_counts": status_counts,
        "side": side,
        "snapshots": {
            str(turn): {
                "games": len(snap_ships[turn]),
                "ship_delta": round(_avg(snap_ships[turn]), 2),
                "planet_delta": round(_avg(snap_planets[turn]), 2),
                "prod_delta": round(_avg(snap_prod[turn]), 2),
            }
            for turn in SNAPSHOT_TURNS
        },
    }


def print_batches():
    for batch_name, names in constants.TUNING_BATCHES.items():
        print(batch_name)
        for name in names:
            lo, hi = _range_for(name)
            print(f"  {name} = {_base_value(name)!r}  range=[{lo}, {hi}]")


def _load_overrides(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "overrides" in data:
        return data["overrides"]
    return data


def _write_result(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def random_search(args):
    rng = random.Random(args.random_seed)
    seeds = SEED_SPLITS[args.split]
    trials = []

    current = evaluate_overrides({}, seeds, args.baseline, args.debug, args.workers, args.turns)
    reference = current.pop("per_game")
    current["paired"] = None
    best = {"trial": "current", "overrides": {}, "metrics": current}
    best_score = 0.0
    trials.append(best)
    print(
        f"current objective={current['objective']} "
        f"scored={current['wins']}W/{current['losses']}L/{current['draws']}D "
        f"raw={current['raw_wins']}W/{current['raw_losses']}L/{current['raw_draws']}D "
        f"truncated={current['truncated_count']} stalls={current['stall_count']} "
        f"errors={current['errors']} [paired reference]"
    )

    for trial_idx in range(args.trials):
        overrides = sample_overrides(args.batch, rng)
        metrics = evaluate_overrides(overrides, seeds, args.baseline, args.debug, args.workers, args.turns)
        metrics["paired"] = _paired_stats(metrics.pop("per_game"), reference)
        record = {"trial": trial_idx, "overrides": overrides, "metrics": metrics}
        trials.append(record)
        score, improved, eligible = _improvement_score(metrics, current)
        if score > best_score:
            best_score = score
            best = record
        paired = metrics["paired"]
        flag = "*" if improved else ("x" if not eligible else " ")
        print(
            f"trial={trial_idx:03d}{flag} paired_delta={paired['win_rate_delta']:+.4f} "
            f"net={paired['net']:+d} (+{paired['wins_gained']}/-{paired['wins_lost']}) "
            f"ci=[{paired['ci_low']:+.4f},{paired['ci_high']:+.4f}] sig={paired['significant']} "
            f"objective={metrics['objective']} "
            f"scored={metrics['wins']}W/{metrics['losses']}L/{metrics['draws']}D "
            f"stalls={metrics['stall_count']} errors={metrics['errors']} best_delta={best_score:+.4f}"
        )

    return {"method": "random", "split": args.split, "batches": args.batch, "best": best, "trials": trials}


def optuna_search(args):
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("Optuna is not installed. Use --method random or install optuna.") from exc

    seeds = SEED_SPLITS[args.split]
    trial_records = []

    current = evaluate_overrides({}, seeds, args.baseline, args.debug, args.workers, args.turns)
    reference = current.pop("per_game")
    current["paired"] = None

    def objective(trial):
        overrides = {}
        for batch_name in args.batch:
            for name in constants.TUNING_BATCHES[batch_name]:
                lo, hi = _range_for(name)
                if name in INTEGER_CONSTANTS:
                    overrides[name] = trial.suggest_int(name, int(lo), int(hi))
                else:
                    overrides[name] = trial.suggest_float(name, float(lo), float(hi))
        metrics = evaluate_overrides(overrides, seeds, args.baseline, args.debug, args.workers, args.turns)
        metrics["paired"] = _paired_stats(metrics.pop("per_game"), reference)
        trial_records.append({"trial": trial.number, "overrides": overrides, "metrics": metrics})
        score, _improved, _eligible = _improvement_score(metrics, current)
        # Optuna maximizes; map "not an improvement" (-inf) to a finite floor.
        return score if score != float("-inf") else -1.0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=args.trials)

    best = {"trial": "current", "overrides": {}, "metrics": current}
    best_score = 0.0
    for record in trial_records:
        score, _improved, _eligible = _improvement_score(record["metrics"], current)
        if score > best_score:
            best_score = score
            best = record
    return {"method": "optuna", "split": args.split, "batches": args.batch, "best": best, "trials": trial_records}


def main():
    parser = argparse.ArgumentParser(description="Tune Orbit Wars main_agent constants")
    parser.add_argument("--list-batches", action="store_true", help="Show tuning batches and default ranges")
    parser.add_argument("--batch", action="append", choices=sorted(constants.TUNING_BATCHES), help="Batch to tune; repeatable")
    parser.add_argument("--method", choices=("random", "optuna"), default="random")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--split", choices=sorted(SEED_SPLITS), default="tune")
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--turns", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--random-seed", type=int, default=1729)
    parser.add_argument("--top-k", type=int, default=5, help="Top search-split candidates carried into holdout gating")
    parser.add_argument("--skip-gate", action="store_true", help="Skip validation/holdout gating of search winners")
    parser.add_argument("--evaluate-overrides", help="Evaluate a JSON override file instead of searching")
    parser.add_argument("--output", default="tools/tuning_results/latest.json")
    args = parser.parse_args()

    if args.list_batches:
        print_batches()
        return

    if args.evaluate_overrides:
        overrides = _load_overrides(args.evaluate_overrides)
        metrics = evaluate_overrides(
            overrides, SEED_SPLITS[args.split], args.baseline, args.debug, args.workers, args.turns
        )
        metrics.pop("per_game", None)  # tuple-keyed; not JSON-serializable and unused without a reference
        payload = {"method": "evaluate", "split": args.split, "overrides": overrides, "metrics": metrics}
        _write_result(REPO_ROOT / args.output, payload)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    if not args.batch:
        raise SystemExit("Choose at least one --batch, or use --list-batches.")

    if args.method == "optuna":
        payload = optuna_search(args)
    else:
        payload = random_search(args)

    if not args.skip_gate:
        print(f"gating top-{args.top_k} search winners on held-out splits...")
        gating = gate_candidates(payload, args)
        payload["gating"] = gating
        _print_gating(gating)

    _write_result(REPO_ROOT / args.output, payload)
    print(f"wrote {args.output}")
    print("search best (on search split):")
    print(json.dumps(payload["best"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
