"""Held-out eval: the learner vs full-strength main_agent + new_agent.

The league's in-loop win-rate (vs a self-balanced, handicapped pool) is a training
*control* signal, not progress -- it's regulated toward ~0.5 by construction. The
only signal of "getting better" is win-rate vs FIXED, full-strength benchmarks on a
seed band the policy never trained on:

  - seeds >= EVAL_SEED_MIN (9e8), disjoint from the train band (< 8e8),
  - opponents at FULL strength (no handicap), NOT in the training pool
    (`new_agent` especially -- training against it would contaminate this metric),
  - PAIRED seeds: each map is played with the learner on seat 0 AND seat 1, so the
    map's built-in asymmetry cancels (antithetic variance reduction),
  - GREEDY learner (argmax) so the number reflects the policy, not sample noise,
  - Wilson 95% CI (draws counted as half a win).

Leak-safety: both raw opponents keep module-global state, so each game gets a fresh
instance (main_agent via the pinned `scripted_opponent`; new_agent re-exec'd into a
private namespace per game, like `static_opponent`).

Run:  python -m rl.eval_heldout --ckpt rl/checkpoints/league.pt --seeds 100
        [--opponents main_agent,new_agent] [--device cpu]
"""
import argparse
import importlib.util
import itertools
import math
import os
import pathlib
import tempfile
import webbrowser

import numpy as np
import torch

from . import config
from . import policy as npol
from .env import OrbitWarsEnv
from .model import ActorCritic, _actor_flags
from .opponents import scripted_opponent

_NEW_AGENT_PATH = pathlib.Path(__file__).resolve().parent.parent / "new_agent.py"
_load_counter = itertools.count()


def _fresh_new_agent():
    """A leak-safe new_agent fn: re-exec into a private namespace per game so its
    module-global state starts clean (mirrors `static_opponent`)."""
    name = f"_new_agent_{next(_load_counter)}"
    spec = importlib.util.spec_from_file_location(name, _NEW_AGENT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    agent = mod.agent

    def fn(obs):
        try:
            return agent(obs) or []                      # new_agent.agent(obs, config=None)
        except Exception:
            return []
    return fn


def _opponent_factory(name):
    if name == "main_agent":
        return lambda: scripted_opponent("main_agent")
    if name == "new_agent":
        return _fresh_new_agent
    raise ValueError(f"unknown opponent {name!r}")


@torch.no_grad()
def _play(env, learner, learner_seat, opp_fn, seed, device, max_launches):
    """Play one full game; return the learner's outcome (1 win / 0.5 draw / 0 loss)."""
    env.opponents = {1 - learner_seat: opp_fn}            # fresh raw fn this game
    obs = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        actions = {p: npol.act(po, learner, device=device, greedy=True, collect=False,
                               max_launches=max_launches) for p, po in obs.items()}
        obs, _, done, info = env.step(actions)
    tr = info["terminal_reward"][learner_seat]           # eval runs to terminal (no horizon)
    return 1.0 if tr > 0 else (0.5 if tr == 0 else 0.0)


def _wilson(k, n, z=1.96):
    """Wilson score interval for `k` effective wins out of `n` games."""
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def evaluate(learner, opponents, n_seeds, device="cpu",
             max_launches=config.K_MAX_LAUNCHES, seed_min=config.EVAL_SEED_MIN):
    """Paired-seed eval of `learner` vs each opponent. Returns {name: stats}."""
    learner.eval()
    # one reusable env per learner seat (the opponent occupies the other seat)
    envs = {st: OrbitWarsEnv(num_agents=2, controlled=(st,), horizon=None)
            for st in (0, 1)}
    seeds = [seed_min + i for i in range(n_seeds)]
    out = {}
    for name in opponents:
        make_opp = _opponent_factory(name)
        results = []
        for s in seeds:
            for st in (0, 1):                            # paired: learner on each seat
                results.append(_play(envs[st], learner, st, make_opp(), s, device, max_launches))
        arr = np.array(results, dtype=np.float64)
        n = len(arr)
        wins = int((arr == 1.0).sum())
        draws = int((arr == 0.5).sum())
        wr = float(arr.mean())                           # draws count as 0.5
        lo, hi = _wilson(wins + 0.5 * draws, n)
        out[name] = {"games": n, "wins": wins, "draws": draws, "losses": n - wins - draws,
                     "win_rate": wr, "ci95": (lo, hi)}
    return out


def _write_replay(env, out_path, width, height, no_open):
    html = env.env.render(mode="html", width=width, height=height)
    if out_path is None:
        fd, out_path = tempfile.mkstemp(suffix=".html", prefix="orbit_wars_heldout_")
        os.close(fd)
    pathlib.Path(out_path).write_text(html)
    print(f"replay -> {out_path}", flush=True)
    if not no_open:
        webbrowser.open(f"file://{os.path.abspath(out_path)}")


def watch_one(learner, opponent, seed, learner_seat, device="cpu",
              max_launches=config.K_MAX_LAUNCHES, out_path=None, no_open=False,
              width=900, height=700):
    """Run and render one exact held-out eval game."""
    learner.eval()
    make_opp = _opponent_factory(opponent)
    env = OrbitWarsEnv(num_agents=2, controlled=(learner_seat,), horizon=None)
    result = _play(env, learner, learner_seat, make_opp(), seed, device, max_launches)
    turns = len(env.env.steps) - 1
    rewards = [env.env.state[p].get("reward") for p in range(2)]
    label = "WIN" if result == 1.0 else ("DRAW" if result == 0.5 else "LOSS")
    print(f"[watch] seed={seed} opponent={opponent} learner_seat={learner_seat} "
          f"{label} turns={turns} rewards={rewards}", flush=True)
    _write_replay(env, out_path, width, height, no_open)


def load_learner(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = ActorCritic(**_actor_flags(ckpt)).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model


def main():
    ap = argparse.ArgumentParser(description="Held-out eval vs full-strength benchmarks")
    ap.add_argument("--ckpt", default="rl/checkpoints/league.pt")
    ap.add_argument("--opponents", default="main_agent,new_agent",
                    help="comma-separated; both are full-strength and held out of the pool")
    ap.add_argument("--seeds", type=int, default=config.EVAL_QUICK_COUNT // 2,
                    help="distinct held-out seeds; each is played both seats (2 games)")
    ap.add_argument("--seed-min", type=int, default=config.EVAL_SEED_MIN)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-launches", type=int, default=config.K_MAX_LAUNCHES)
    ap.add_argument("--watch", action="store_true",
                    help="After eval, render one exact held-out game as HTML")
    ap.add_argument("--watch-opponent", default=None,
                    help="Opponent to render; default: first --opponents entry")
    ap.add_argument("--watch-seed", type=int, default=None,
                    help="Seed to render; default: --seed-min")
    ap.add_argument("--watch-seat", type=int, choices=(0, 1), default=0,
                    help="Learner seat to render; paired eval also plays seat 1")
    ap.add_argument("--watch-out", default=None,
                    help="HTML output path for --watch; default: temp file")
    ap.add_argument("--no-open", action="store_true",
                    help="Write the HTML replay without opening a browser")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--height", type=int, default=700)
    args = ap.parse_args()

    opponents = [o for o in args.opponents.split(",") if o.strip()]
    learner = load_learner(args.ckpt, device=args.device)
    n_params = sum(p.numel() for p in learner.parameters())
    print(f"[eval] ckpt={args.ckpt} hidden={learner.hidden} params={n_params:,} "
          f"seeds={args.seeds} (x2 seats) opp={opponents} band>={args.seed_min}", flush=True)

    stats = evaluate(learner, opponents, args.seeds, device=args.device,
                     max_launches=args.max_launches, seed_min=args.seed_min)
    for name, st in stats.items():
        lo, hi = st["ci95"]
        print(f"[eval] {name:>10}: win_rate={st['win_rate']:.3f} "
              f"[{lo:.3f}, {hi:.3f}]  (W{st['wins']}/D{st['draws']}/L{st['losses']} "
              f"of {st['games']})", flush=True)

    if args.watch or args.watch_out:
        watch_one(learner, args.watch_opponent or opponents[0],
                  args.watch_seed if args.watch_seed is not None else args.seed_min,
                  args.watch_seat, device=args.device,
                  max_launches=args.max_launches, out_path=args.watch_out,
                  no_open=args.no_open, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
