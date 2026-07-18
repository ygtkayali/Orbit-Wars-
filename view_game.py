#!/usr/bin/env python3
"""
Run one Orbit Wars episode and open it in a browser as an interactive HTML replay.
1670393043
Usage:
    python view_game.py
    python view_game.py --players 4
    python view_game.py --seed 7
    python view_game.py --seed 7 --p0 main.py --p1 old_top_agent.py
    python view_game.py --seed 7 --players 4 --p0 main.py --p1 orbit_1200.py --p2 example.py --p3 old_top_agent.py
    python view_game.py --seed 7 --out /tmp/my_game.html
    python view_game.py --seed 7 --out /tmp/my_game.html --no-open
    python view_game.py --seed 7 --trace trace.txt          # P0 trace
    python view_game.py --seed 7 --trace trace.txt --trace-player 1
    python view_game.py --seed 7 --p0 shot_validator_model.py --ml-trace ml.txt
"""

import argparse
import os
import sys
import tempfile
import webbrowser

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "orbit-wars"))
sys.path.insert(0, _ROOT)  # so a .pt player can import prod_bc.arena_submission

from kaggle_environments import make  # noqa: E402


def _resolve_agent(path):
    """A player arg is either a .py agent file / builtin name (passed through as a
    string for kaggle to exec) or a .pt checkpoint, which we load in-process via the
    arena BC stack and wrap as a callable. The `*_` swallows the configuration arg
    kaggle passes positionally (a 2-param callable would otherwise bind it over obj)."""
    if not path.endswith(".pt"):
        return path
    from prod_bc.arena_submission import make_agent
    obj = make_agent(path)

    def _agent(obs, *_):
        return obj.act(obs) or []

    return _agent


COLORS = [
    "\033[94m",  # blue
    "\033[91m",  # red
    "\033[92m",  # green
    "\033[95m",  # magenta
]
BOLD = "\033[1m"
RESET = "\033[0m"


def _player_label(idx, path):
    color = COLORS[idx % len(COLORS)]
    return f"{color}{BOLD}P{idx} {path}{RESET}"


def _result(reward, label):
    if reward is None:
        return f"{label} ?"
    if reward > 0:
        return f"{BOLD}WIN{RESET}  {label}"
    if reward < 0:
        return f"LOSS {label}"
    return f"DRAW {label}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Orbit Wars interactive HTML viewer")
    ap.add_argument("--seed", type=int, default=0, help="Episode seed (default: 0)")
    ap.add_argument("--players", type=int, choices=[2, 4], default=2,
                    help="Number of players to run (default: 2)")
    ap.add_argument("--p0", default="main.py", help="Agent for player 0 (default: main.py)")
    ap.add_argument("--p1", default=None, help="Agent for player 1")
    ap.add_argument("--p2", default="example.py", help="Agent for player 2 in 4P (default: example.py)")
    ap.add_argument("--p3", default="old_top_agent.py",
                    help="Agent for player 3 in 4P (default: old_top_agent.py)")
    ap.add_argument("--out", default=None, help="HTML output path (default: temp file)")
    ap.add_argument("--no-open", action="store_true",
                    help="Write the HTML replay without opening a browser")
    ap.add_argument("--width",  type=int, default=900)
    ap.add_argument("--height", type=int, default=700)
    ap.add_argument("--trace", default=None, metavar="FILE",
                    help="Write agent stderr trace to FILE instead of losing it")
    ap.add_argument("--trace-player", type=int, default=0, choices=[0, 1, 2, 3],
                    help="Which player's trace to capture (default: 0)")
    ap.add_argument("--ml-trace", default=None, metavar="FILE",
                    help="Write shot-validator ML decisions for trace-player to FILE")
    ap.add_argument("--ml-trace-kept", action="store_true",
                    help="Include kept ML decisions too; default logs drops only")
    args = ap.parse_args()

    if args.p1 is None:
        args.p1 = "orbit_1200.py" if args.players == 4 else "old_top_agent.py"
    if args.trace_player >= args.players:
        ap.error("--trace-player must be lower than --players")

    if args.trace:
        os.environ["AGENT_V3_EXPLAIN"] = "1"
    if args.ml_trace:
        os.environ["ORBIT_WARS_ML_TRACE"] = "all" if args.ml_trace_kept else "drops"

    paths = [args.p0, args.p1]
    if args.players == 4:
        paths.extend([args.p2, args.p3])
    labels = [_player_label(idx, path) for idx, path in enumerate(paths)]
    agents = [_resolve_agent(path) for path in paths]

    print(f"seed={args.seed}  players={args.players}")
    for label in labels:
        print(f"  {label}")
    env = make("orbit_wars", configuration={"seed": args.seed}, debug=False)
    env.run(agents)

    rewards  = [s.reward  for s in env.steps[-1]]
    statuses = [s.status  for s in env.steps[-1]]
    turns    = len(env.steps) - 1

    print(f"done — {turns} turns")
    for idx, label in enumerate(labels):
        status = statuses[idx] if idx < len(statuses) else "?"
        print(f"  {_result(rewards[idx], label)}  status={status}")

    if args.trace:
        player_idx = args.trace_player
        lines = []
        for step_logs in env.logs:
            if player_idx < len(step_logs):
                stderr = step_logs[player_idx].get("stderr", "")
                if stderr:
                    lines.append(stderr)
        with open(args.trace, "w") as fh:
            fh.write("".join(lines))
        print(f"trace  → {args.trace}  ({len(lines)} turns logged)")

    if args.ml_trace:
        player_idx = args.trace_player
        lines = []
        for step_logs in env.logs:
            if player_idx < len(step_logs):
                stderr = step_logs[player_idx].get("stderr", "")
                if stderr:
                    lines.extend(
                        line + "\n"
                        for line in stderr.splitlines()
                        if "[ml-validator]" in line
                    )
        with open(args.ml_trace, "w") as fh:
            fh.write("".join(lines))
        print(f"ml trace → {args.ml_trace}  ({len(lines)} decisions logged)")

    html = env.render(mode="html", width=args.width, height=args.height)

    if args.out:
        out_path = args.out
    else:
        fd, out_path = tempfile.mkstemp(suffix=".html", prefix="orbit_wars_")
        os.close(fd)

    with open(out_path, "w") as fh:
        fh.write(html)

    print(f"replay → {out_path}")
    if not args.no_open:
        webbrowser.open(f"file://{os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
