"""Watch a trained BCPolicy play OrbitWars against a Python agent script.

Diagnostic only: BC is a warm-start imitation target, not the deployed agent.
Puts the BC net on one seat and a normal Orbit Wars script on the other via
OrbitWarsEnv, plays full games, prints per-turn launches / ship shares plus the
result, and writes an interactive HTML replay.

  python tools/watch_bc_game.py rl/checkpoints/bc_policy.pt --opponent main.py
  python tools/watch_bc_game.py <ckpt> --opponent old_top_agent.py --seed 7 --no-open
  python -m tools.watch_bc_game <ckpt> --sample --seed 7 --horizon 120
"""
import argparse
import contextlib
import io
import importlib.util
import os
import sys
import tempfile
import webbrowser
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "orbit-wars"):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from rl.env import OrbitWarsEnv
from rl.policies import bc


def _resolve_script_path(script_name):
    path = Path(script_name)
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, ROOT / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    checked = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find opponent script {script_name!r}; checked {checked}")


def _load_agent_script(script_name):
    path = _resolve_script_path(script_name)
    module_name = f"_watch_bc_agent_{path.stem}_{abs(hash(str(path))) & 0xffffffff:x}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import opponent script {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    agent = getattr(module, "agent", None)
    if not callable(agent):
        raise AttributeError(f"Opponent script {path} must define a callable agent(obs)")
    return agent, path


def _without_stderr(agent):
    def wrapped(obs):
        with contextlib.redirect_stderr(io.StringIO()):
            return agent(obs)
    return wrapped


def _shares(gs):
    """Per-owner share of planet ships (cheap readout for a watch tool)."""
    total = sum(gs.owner_strength.values()) or 1
    return {o: s / total for o, s in sorted(gs.owner_strength.items())}


def _seat_summary(gs, player):
    planets = [p for p in gs.planets if p.owner == player]
    return {
        "planets": len(planets),
        "prod": sum(p.production for p in planets),
        "ships": sum(p.ships for p in planets),
    }


def _summ(values):
    if not values:
        return "n=0"
    arr = np.asarray(values, dtype=np.float64)
    return (
        f"n={arr.size} mean={arr.mean():.3f} "
        f"p50={np.percentile(arr, 50):.3f} "
        f"p90={np.percentile(arr, 90):.3f}"
    )


def _hist_bits(counter):
    return " ".join(f"{k}:{counter[k]}" for k in sorted(counter))


def _print_rollout_diag(prefix, diag):
    turns = max(1, diag["turns"])
    print(
        f"{prefix} rollout: turns={diag['turns']} launches={diag['launches']} "
        f"launches/turn={diag['launches'] / turns:.2f} "
        f"first_launch={diag['first_launch_turn']} illegal={diag['illegal']}"
    )
    print(f"{prefix} term counts: {_hist_bits(diag['terms'])}")
    print(f"{prefix} launch hist: {_hist_bits(diag['launch_hist'])}")
    print(f"{prefix} p_stop: {_summ(diag['stop_probs'])}")
    print(f"{prefix} first-step p_stop: {_summ(diag['first_stop_probs'])}")
    if diag["launch_sends"]:
        print(f"{prefix} send ships: {_summ(diag['launch_sends'])}")
    print(
        f"{prefix} seat start->end: "
        f"planets {diag['start']['planets']}->{diag['end']['planets']} "
        f"prod {diag['start']['prod']}->{diag['end']['prod']} "
        f"ships {diag['start']['ships']}->{diag['end']['ships']}"
    )


def _merge_diag(total, part):
    total["turns"] += part["turns"]
    total["launches"] += part["launches"]
    total["illegal"] += part["illegal"]
    total["terms"].update(part["terms"])
    total["launch_hist"].update(part["launch_hist"])
    total["stop_probs"].extend(part["stop_probs"])
    total["first_stop_probs"].extend(part["first_stop_probs"])
    total["launch_sends"].extend(part["launch_sends"])
    if total["first_launch_turn"] is None:
        total["first_launch_turn"] = part["first_launch_turn"]
    elif part["first_launch_turn"] is not None:
        total["first_launch_turn"] = min(total["first_launch_turn"], part["first_launch_turn"])
    for key in ("planets", "prod", "ships"):
        total["start"][key] += part["start"][key]
        total["end"][key] += part["end"][key]


def _empty_diag(start=None):
    return {
        "turns": 0,
        "launches": 0,
        "illegal": 0,
        "terms": Counter(),
        "launch_hist": Counter(),
        "stop_probs": [],
        "first_stop_probs": [],
        "launch_sends": [],
        "first_launch_turn": None,
        "start": start or {"planets": 0, "prod": 0, "ships": 0},
        "end": {"planets": 0, "prod": 0, "ships": 0},
    }


def _game_out_path(base_out, seed, game_idx, total_games):
    if base_out is None:
        fd, path = tempfile.mkstemp(suffix=".html", prefix=f"orbit_wars_bc_{seed}_")
        os.close(fd)
        return path
    if total_games == 1:
        return base_out
    path = Path(base_out)
    suffix = path.suffix or ".html"
    return str(path.with_name(f"{path.stem}_{game_idx}{suffix}"))


def _write_replay(env, out_path, width, height, no_open):
    html = env.env.render(mode="html", width=width, height=height)
    with open(out_path, "w") as fh:
        fh.write(html)
    print(f"replay -> {out_path}")
    if not no_open:
        webbrowser.open(f"file://{os.path.abspath(out_path)}")


def play(model, device, seed, bc_seat, opponent_agent, opponent_label, horizon,
         greedy, stop_threshold, stop_bias, verbose, stop_debug, replay_path,
         width, height, no_open):
    opp_seat = 1 - bc_seat
    env = OrbitWarsEnv(num_agents=2, controlled=(bc_seat,),
                       opponents={opp_seat: opponent_agent}, horizon=horizon)
    obs = env.reset(seed=seed)
    diag = _empty_diag(start=_seat_summary(obs[bc_seat].gs, bc_seat))
    rng = np.random.default_rng(seed)
    done = False
    info = {"turn": 0}
    total_launches = 0
    while not done:
        po = obs[bc_seat]
        decode_stats = {}
        action = bc.act(po, model, device=device, greedy=greedy, rng=rng,
                        stop_threshold=stop_threshold, stop_bias=stop_bias,
                        stats=decode_stats)
        obs, _rewards, done, info = env.step({bc_seat: action})
        total_launches += len(action)
        diag["turns"] += 1
        diag["launches"] += len(action)
        diag["illegal"] += info["illegal"]
        diag["terms"][decode_stats.get("term", "unknown")] += 1
        diag["launch_hist"][len(action)] += 1
        stop_probs = decode_stats.get("stop_probs", [])
        diag["stop_probs"].extend(stop_probs)
        if stop_probs:
            diag["first_stop_probs"].append(stop_probs[0])
        diag["launch_sends"].extend(int(row[2]) for row in decode_stats.get("confirmed", []))
        if action and diag["first_launch_turn"] is None:
            diag["first_launch_turn"] = info["turn"]
        if verbose and (stop_debug or action or info["turn"] % 25 == 0):
            bits = " ".join(f"p{o}={v:.0%}" for o, v in _shares(po.gs).items())
            debug = ""
            if stop_debug:
                probs = ",".join(f"{p:.2f}" for p in decode_stats.get("stop_probs", []))
                debug = f" term={decode_stats.get('term')} p_stop=[{probs}]"
            print(f"  t{info['turn']:3d} bc_launches={len(action):2d} "
                  f"illegal={info['illegal']} shares[{bits}]{debug}")

    rewards = [env.env.state[p].get("reward") for p in range(2)]
    if rewards and None not in rewards and rewards[0] != rewards[1]:
        winner = int(np.argmax(rewards))
        result = "WIN" if winner == bc_seat else "LOSS"
    else:
        result = "DRAW"
    print(f"seed={seed} BC(seat {bc_seat}) vs {opponent_label}(seat {opp_seat}) "
          f"{result}  rewards={rewards}  "
          f"turns={info['turn']}  bc_total_launches={total_launches}")
    diag["end"] = _seat_summary(obs[bc_seat].gs, bc_seat)
    _print_rollout_diag(f"seed={seed}", diag)
    _write_replay(env, replay_path, width, height, no_open)
    return result, diag


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="train_bc checkpoint (.pt)")
    ap.add_argument("--opponent", default="main.py",
                    help="Python agent script for the non-BC seat (default: main.py)")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="base seed; game i uses seed+i")
    ap.add_argument("--bc-seat", type=int, default=0, choices=(0, 1))
    ap.add_argument("--horizon", type=int, default=None,
                    help="truncate after N turns (faster watching)")
    ap.add_argument("--sample", action="store_true",
                    help="sample heads instead of greedy argmax")
    ap.add_argument("--stop-threshold", type=float, default=0.99,
                    help="greedy: stop the turn when P(stop) >= this")
    ap.add_argument("--stop-bias", type=float, default=0.0,
                    help="additive logit bias for STOP; negative launches more")
    ap.add_argument("--stop-debug", action="store_true",
                    help="print per-turn autoregressive P(stop) sequence")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quiet", action="store_true", help="only print per-game result")
    ap.add_argument("--out", default=None, help="HTML output path (default: temp file)")
    ap.add_argument("--no-open", action="store_true",
                    help="Write the HTML replay without opening a browser")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--height", type=int, default=700)
    args = ap.parse_args()

    opponent_agent, opponent_path = _load_agent_script(args.opponent)
    opponent_agent = _without_stderr(opponent_agent)
    model, ckpt = bc.load(args.checkpoint, device=args.device)
    print(f"loaded {args.checkpoint}  hidden={ckpt.get('hidden')} "
          f"contract={ckpt.get('contract_version')} agent={ckpt.get('agent')} "
          f"test_metrics={ckpt.get('test_metrics', {}).get('stop_acc', 'n/a')}")
    print(f"opponent={opponent_path}")

    tally = {"WIN": 0, "LOSS": 0, "DRAW": 0}
    aggregate = _empty_diag()
    for i in range(args.games):
        seed = args.seed + i
        replay_path = _game_out_path(args.out, seed, i, args.games)
        result, diag = play(model, args.device, seed, args.bc_seat,
                            opponent_agent, opponent_path.name, args.horizon,
                            greedy=not args.sample,
                            stop_threshold=args.stop_threshold,
                            stop_bias=args.stop_bias, verbose=not args.quiet,
                            stop_debug=args.stop_debug,
                            replay_path=replay_path,
                            width=args.width, height=args.height,
                            no_open=args.no_open)
        tally[result] += 1
        _merge_diag(aggregate, diag)
    print(f"\n=== BC vs {opponent_path.name} over {args.games} games: "
          f"{tally['WIN']}W / {tally['LOSS']}L / {tally['DRAW']}D ===")
    if args.games > 1:
        _print_rollout_diag("aggregate", aggregate)


if __name__ == "__main__":
    main()
