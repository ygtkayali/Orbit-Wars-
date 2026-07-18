#!/usr/bin/env python3
"""
Run local Orbit Wars model testing and write one analysis report.

This script combines:
- local head-to-head testing against a baseline,
- replay JSON capture,
- aggregate metric reporting,
- basic loss/collapse analysis.

Usage:
    python analyze_agent.py
    python analyze_agent.py --seed 12
    python analyze_agent.py --seeds 12 335008949 --both-sides --workers 2
    python analyze_agent.py --agent main.py --baseline old_top_agent.py
"""

import argparse
import datetime as dt
import json
import os
import statistics
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from kaggle_environments import make
from episode_parser import generate_report, parse_episode


DEFAULT_AGENT = "main.py"
DEFAULT_BASELINE = "old_top_agent.py"
DEFAULT_SEED = 0
SNAPSHOT_TURNS = [40, 100, 350]


def _obs_get(obs, field, default=None):
    if obs is None:
        return default
    if hasattr(obs, "get"):
        return obs.get(field, default)
    return getattr(obs, field, default)


def _step_obs(ep, turn):
    idx = min(turn, len(ep["steps"]) - 1)
    return ep["steps"][idx][0]["observation"]


def _ships_from_obs(obs, player_id):
    planets = _obs_get(obs, "planets", [])
    fleets = _obs_get(obs, "fleets", [])
    comet_ids = set(_obs_get(obs, "comet_planet_ids", []))
    planet_ships = sum(
        int(p[5]) for p in planets
        if int(p[1]) == player_id and int(p[0]) not in comet_ids
    )
    fleet_ships = sum(int(f[6]) for f in fleets if int(f[1]) == player_id)
    return planet_ships + fleet_ships


def _planet_count_from_obs(obs, player_id):
    planets = _obs_get(obs, "planets", [])
    comet_ids = set(_obs_get(obs, "comet_planet_ids", []))
    return sum(
        1 for p in planets
        if int(p[1]) == player_id and int(p[0]) not in comet_ids
    )


def _run_episode(job):
    seed, new_is_p1, agent, baseline, debug = job
    try:
        agents = [baseline, agent] if new_is_p1 else [agent, baseline]
        new_idx = 1 if new_is_p1 else 0
        opp_idx = 1 - new_idx
        side = "new=P1" if new_is_p1 else "new=P0"

        env = make("orbit_wars", configuration={"seed": seed}, debug=debug)
        env.run(agents)
        ep = env.toJSON()
        metrics = _episode_metrics(ep, seed, side, new_idx, opp_idx)
        return {"metrics": metrics, "episode": ep, "error": None}
    except Exception:
        return {
            "metrics": {
                "seed": seed,
                "side": "new=P1" if new_is_p1 else "new=P0",
                "new_idx": 1 if new_is_p1 else 0,
                "opp_idx": 0 if new_is_p1 else 1,
            },
            "episode": None,
            "error": traceback.format_exc(),
        }


def _episode_metrics(ep, seed, side, new_idx, opp_idx):
    rewards = ep.get("rewards", [])
    statuses = ep.get("statuses", [])
    turns = len(ep["steps"]) - 1
    final_obs = _step_obs(ep, turns)

    new_reward = rewards[new_idx] if len(rewards) > new_idx else None
    opp_reward = rewards[opp_idx] if len(rewards) > opp_idx else None
    final_ship_delta = _ships_from_obs(final_obs, new_idx) - _ships_from_obs(final_obs, opp_idx)
    final_planet_delta = _planet_count_from_obs(final_obs, new_idx) - _planet_count_from_obs(final_obs, opp_idx)

    snapshots = {}
    for t in SNAPSHOT_TURNS:
        obs = _step_obs(ep, t)
        snapshots[t] = {
            "ship_delta": _ships_from_obs(obs, new_idx) - _ships_from_obs(obs, opp_idx),
            "planet_delta": _planet_count_from_obs(obs, new_idx) - _planet_count_from_obs(obs, opp_idx),
            "new_ships": _ships_from_obs(obs, new_idx),
            "opp_ships": _ships_from_obs(obs, opp_idx),
            "new_planets": _planet_count_from_obs(obs, new_idx),
            "opp_planets": _planet_count_from_obs(obs, opp_idx),
        }

    accumulated = 0
    for turn in range(len(ep["steps"])):
        obs = _step_obs(ep, turn)
        accumulated += _ships_from_obs(obs, new_idx) - _ships_from_obs(obs, opp_idx)

    return {
        "seed": seed,
        "side": side,
        "new_idx": new_idx,
        "opp_idx": opp_idx,
        "turns": turns,
        "rewards": rewards,
        "statuses": statuses,
        "new_reward": new_reward,
        "opp_reward": opp_reward,
        "final_ship_delta": final_ship_delta,
        "final_planet_delta": final_planet_delta,
        "snapshots": snapshots,
        "accumulated": accumulated,
    }


def _fmt_signed(value):
    return f"+{value}" if value >= 0 else str(value)


def _avg_int(values):
    return int(sum(values) / len(values)) if values else 0


def _median_int(values):
    return int(statistics.median(values)) if values else 0


def _write_episode(out_dir, metrics, episode):
    side = "P1" if metrics["new_idx"] == 1 else "P0"
    path = out_dir / "replays" / f"seed{metrics['seed']:04d}_new{side}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(episode), encoding="utf-8")
    return path


def _write_parsed_report(out_dir, metrics, replay_path):
    side = "P1" if metrics["new_idx"] == 1 else "P0"
    data = parse_episode(str(replay_path), my_player=metrics["new_idx"])
    report = generate_report(data)
    path = out_dir / "parsed_reports" / f"seed{metrics['seed']:04d}_new{side}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    return path


def _classify_losses(results):
    losses = [r for r in results if r["new_reward"] is not None and r["new_reward"] < 0]
    categories = {
        "behind_at_100": [],
        "ahead_at_100_then_lost": [],
        "ahead_at_350_then_lost": [],
        "ended_before_350": [],
        "long_loss": [],
    }
    for r in losses:
        d100 = r["snapshots"][100]["ship_delta"]
        d350 = r["snapshots"][350]["ship_delta"]
        if d100 < 0:
            categories["behind_at_100"].append(r)
        if d100 > 0:
            categories["ahead_at_100_then_lost"].append(r)
        if d350 > 0:
            categories["ahead_at_350_then_lost"].append(r)
        if r["turns"] < 350:
            categories["ended_before_350"].append(r)
        else:
            categories["long_loss"].append(r)
    return categories


def _top_examples(rows, key, limit=5):
    return sorted(rows, key=key)[:limit]


def _report(results, errors, args, out_dir):
    clean = [r for r in results if r.get("new_reward") is not None]
    wins = [r for r in clean if r["new_reward"] > 0]
    losses = [r for r in clean if r["new_reward"] < 0]
    draws = [r for r in clean if r["new_reward"] == 0]
    total = len(clean) + len(errors)

    lines = []
    lines.append("# Orbit Wars Local Analysis Report")
    lines.append("")
    lines.append(f"- Agent: `{args.agent}`")
    lines.append(f"- Baseline: `{args.baseline}`")
    side_desc = "both sides" if args.both_sides else f"new={args.new_side.upper()}"
    lines.append(f"- Seeds: `{', '.join(str(s) for s in args.seeds)}`, {side_desc}, {total} scheduled game(s)")
    lines.append(f"- Workers: `{args.workers or os.cpu_count() or 4}`")
    lines.append(f"- Output directory: `{out_dir}`")
    lines.append("")

    win_pct = 100.0 * len(wins) / len(clean) if clean else 0.0
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Result: `{len(wins)}W / {len(losses)}L / {len(draws)}D / {len(errors)}E`, win% `{win_pct:.1f}%`")
    lines.append(f"- Avg game length: `{_avg_int([r['turns'] for r in clean])}` turns")
    lines.append(f"- Median game length: `{_median_int([r['turns'] for r in clean])}` turns")
    lines.append("")

    lines.append("## Margin Metrics")
    lines.append("")
    for t in SNAPSHOT_TURNS:
        vals = [r["snapshots"][t]["ship_delta"] for r in clean]
        lines.append(f"- Ship delta @ turn {t}: `{_fmt_signed(_avg_int(vals))}`")
    lines.append(f"- Ship delta final: `{_fmt_signed(_avg_int([r['final_ship_delta'] for r in clean]))}`")
    lines.append(f"- Planet delta final: `{_fmt_signed(_avg_int([r['final_planet_delta'] for r in clean]))}`")
    lines.append(f"- Accumulated advantage: `{_fmt_signed(_avg_int([r['accumulated'] for r in clean]))}`")
    lines.append("")

    lines.append("## Side Split")
    lines.append("")
    for side in ("new=P0", "new=P1"):
        side_rows = [r for r in clean if r["side"] == side]
        side_wins = [r for r in side_rows if r["new_reward"] > 0]
        side_pct = 100.0 * len(side_wins) / len(side_rows) if side_rows else 0.0
        lines.append(
            f"- {side}: `{len(side_wins)}W / {len(side_rows) - len(side_wins)}L`, "
            f"win% `{side_pct:.1f}%`, final ship delta "
            f"`{_fmt_signed(_avg_int([r['final_ship_delta'] for r in side_rows]))}`"
        )
    lines.append("")

    categories = _classify_losses(clean)
    lines.append("## Loss Analysis")
    lines.append("")
    lines.append(f"- Losses behind at turn 100: `{len(categories['behind_at_100'])}`")
    lines.append(f"- Losses ahead at turn 100 then lost: `{len(categories['ahead_at_100_then_lost'])}`")
    lines.append(f"- Losses ahead at turn 350 then lost: `{len(categories['ahead_at_350_then_lost'])}`")
    lines.append(f"- Losses ended before turn 350: `{len(categories['ended_before_350'])}`")
    lines.append(f"- Long losses reaching turn 350+: `{len(categories['long_loss'])}`")
    lines.append("")

    lines.append("## Worst Losses")
    lines.append("")
    worst = _top_examples(losses, key=lambda r: r["final_ship_delta"])
    if not worst:
        lines.append("- None.")
    for r in worst:
        replay = r.get("replay_path", "")
        parsed = r.get("parsed_report_path", "")
        lines.append(
            f"- seed `{r['seed']}` {r['side']}: final `{_fmt_signed(r['final_ship_delta'])}`, "
            f"turn100 `{_fmt_signed(r['snapshots'][100]['ship_delta'])}`, "
            f"turn350 `{_fmt_signed(r['snapshots'][350]['ship_delta'])}`, "
            f"turns `{r['turns']}`, replay `{replay}`, parsed `{parsed}`"
        )
    lines.append("")

    lines.append("## Collapse Candidates")
    lines.append("")
    collapse_rows = [
        r for r in losses
        if r["snapshots"][100]["ship_delta"] > 0 or r["snapshots"][350]["ship_delta"] > 0
    ]
    if not collapse_rows:
        lines.append("- No losses had a positive turn-100 or turn-350 ship delta.")
    for r in sorted(collapse_rows, key=lambda x: x["final_ship_delta"])[:8]:
        replay = r.get("replay_path", "")
        parsed = r.get("parsed_report_path", "")
        lines.append(
            f"- seed `{r['seed']}` {r['side']}: turn100 "
            f"`{_fmt_signed(r['snapshots'][100]['ship_delta'])}`, turn350 "
            f"`{_fmt_signed(r['snapshots'][350]['ship_delta'])}`, final "
            f"`{_fmt_signed(r['final_ship_delta'])}`, replay `{replay}`, parsed `{parsed}`"
        )
    lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    if clean:
        d100 = _avg_int([r["snapshots"][100]["ship_delta"] for r in clean])
        d350 = _avg_int([r["snapshots"][350]["ship_delta"] for r in clean])
        dfinal = _avg_int([r["final_ship_delta"] for r in clean])
        if d100 >= 0 and d350 < 0:
            lines.append("- Early game is roughly stable, but losses accumulate in midgame before turn 350.")
        elif d350 >= 0 and dfinal < 0:
            lines.append("- Midgame position is often acceptable, but late conversion or finishing is weak.")
        elif d350 >= 0 and dfinal >= 0:
            lines.append("- Aggregate margins are positive by turn 350 and at final; inspect losses for tactical collapse cases.")
        else:
            lines.append("- Aggregate margins are negative before turn 350; prioritize early/mid stability before late finishing.")
    lines.append("- Replays and parsed reports are saved for every clean game.")
    lines.append("")

    if errors:
        lines.append("## Errors")
        lines.append("")
        for err in errors:
            m = err["metrics"]
            lines.append(f"- seed `{m.get('seed')}` {m.get('side')}: `{err['error'].splitlines()[-1]}`")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run local Orbit Wars testing and analysis report")
    parser.add_argument("--agent", default=DEFAULT_AGENT)
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--seed", type=int, default=None, help="Single seed to run; default is 0.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="One or more explicit seeds to run.")
    parser.add_argument("--new-side", choices=("p0", "p1"), default="p0",
                        help="Side for the new agent in single-side mode. Default: p0.")
    parser.add_argument("--both-sides", action="store_true",
                        help="Run each seed twice, with the new agent as P0 and P1.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    if not Path(args.agent).exists():
        raise SystemExit(f"Agent not found: {args.agent}")
    if not Path(args.baseline).exists():
        raise SystemExit(f"Baseline not found: {args.baseline}")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir or f"Reports/local_analysis_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.seeds is not None:
        seeds = args.seeds
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [DEFAULT_SEED]

    args.seeds = seeds
    sides = (False, True) if args.both_sides else (args.new_side == "p1",)
    jobs = [
        (seed, new_is_p1, args.agent, args.baseline, args.debug)
        for seed in seeds
        for new_is_p1 in sides
    ]
    workers = args.workers or min(len(jobs), os.cpu_count() or 4)
    args.workers = workers

    print(f"Agent    : {args.agent}")
    print(f"Baseline : {args.baseline}")
    print(f"Seeds    : {', '.join(str(s) for s in seeds)}")
    print(f"Side     : {'both' if args.both_sides else args.new_side.upper()}")
    print(f"Games    : {len(jobs)}")
    print(f"Workers  : {workers}")
    print(f"Out dir  : {out_dir}")

    results = []
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for item in executor.map(_run_episode, jobs):
            if item["error"]:
                errors.append(item)
                m = item["metrics"]
                print(f"ERROR seed={m.get('seed')} {m.get('side')}: {item['error'].splitlines()[-1]}")
                continue
            metrics = item["metrics"]
            replay_path = _write_episode(out_dir, metrics, item["episode"])
            parsed_report_path = _write_parsed_report(out_dir, metrics, replay_path)
            metrics["replay_path"] = str(replay_path)
            metrics["parsed_report_path"] = str(parsed_report_path)
            results.append(metrics)
            reward = metrics["new_reward"]
            outcome = "W" if reward and reward > 0 else ("L" if reward and reward < 0 else "D")
            print(
                f"seed={metrics['seed']:4d} {metrics['side']:<6} {outcome} "
                f"final={_fmt_signed(metrics['final_ship_delta'])} "
                f"t100={_fmt_signed(metrics['snapshots'][100]['ship_delta'])} "
                f"t350={_fmt_signed(metrics['snapshots'][350]['ship_delta'])} "
                f"turns={metrics['turns']}"
            )

    (out_dir / "results.json").write_text(
        json.dumps({"results": results, "errors": errors}, indent=2),
        encoding="utf-8",
    )
    report = _report(results, errors, args, out_dir)
    report_path = out_dir / "analysis_report.md"
    report_path.write_text(report, encoding="utf-8")

    print("")
    print(report)
    print("")
    print(f"Wrote report: {report_path}")


if __name__ == "__main__":
    main()
