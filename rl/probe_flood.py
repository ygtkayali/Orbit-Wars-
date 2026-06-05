"""Phi_win flood probe: does modeled P(win) drop when you strip planets into a wave?

The league's LAUNCH>4 abort flag assumes over-launching is a *failure*. But the
shaping can only penalize flooding if Phi_win actually falls when ships move from
planets into in-flight fleets. `potential._projected_strength` sums planet ships
AND in-flight fleet ships into `proj_me`, so a launch *conserves* proj_me -- which
predicts Phi is ~invariant to a flood, i.e. LAUNCH>4 would be a FALSE prior (the
shaping never had an anti-flood signal to begin with; see the contrast analysis).

This probe measures that directly: take real mid-game states, synthetically strip a
fraction `f` of each owned planet's ships into an outbound fleet aimed at the
nearest enemy, and read P(win) = (Phi+1)/2 across f in [0, 1].

  - Flat curve (|dP| ~ 0)  => Phi invariant to flooding => LAUNCH>4 is a FALSE prior.
  - P(win) drops with f    => flooding really is modeled-bad => LAUNCH>4 is REAL.

No physics is simulated (ships teleport into fleets); this isolates Phi's *view* of
a flood, which is exactly what shaping reinforces. ~touches nothing: reads Phi only.

Run:  python -m rl.probe_flood [--pwin PATH] [--states 8] [--turns 60] [--seed 0]
"""
import argparse
import copy
import math
import random

import numpy as np

from . import config
from .env import OrbitWarsEnv
from .model import load_potential
from .opponents import scripted_opponent
from .state import GameState

FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _midgame_state(seed, turns):
    """A seat-0 raw obs after `turns` of main_agent vs main_agent self-play."""
    env = OrbitWarsEnv(num_agents=2, controlled=(0, 1))
    env.reset(seed=seed)
    a0, a1 = scripted_opponent("main_agent"), scripted_opponent("main_agent")
    for _ in range(turns):
        if env.env.done:
            break
        env.env.step([a0(env._raw_obs(0)), a1(env._raw_obs(1))])
    return copy.deepcopy(env._raw_obs(0))


def _flood(obs, frac):
    """Move `frac` of each owned planet's ships into an outbound fleet at the nearest
    enemy (planet/fleet field orders: Planet=(id,owner,x,y,radius,ships,production),
    Fleet=(id,owner,x,y,angle,from_planet_id,ships))."""
    obs = copy.deepcopy(obs)
    me = obs.get("player", 0)
    planets, fleets = obs["planets"], obs["fleets"]
    enemies = [p for p in planets if p[1] not in (me, -1)]
    if not enemies:
        return obs
    next_id = (max((f[0] for f in fleets), default=-1) + 1)
    for p in planets:
        if p[1] != me or p[5] <= 1:
            continue
        send = int(p[5] * frac)
        if send < 1:
            continue
        ex, ey = min(((e[2], e[3]) for e in enemies),
                     key=lambda xy: (xy[0] - p[2]) ** 2 + (xy[1] - p[3]) ** 2)
        ang = math.atan2(ey - p[3], ex - p[2])
        p[5] -= send
        fleets.append([next_id, me, p[2], p[3], ang, p[0], send])
        next_id += 1
    return obs


def _pwin(potential, obs):
    return 0.5 * (float(potential(GameState(obs))) + 1.0)


def main():
    ap = argparse.ArgumentParser(description="Phi_win flood probe")
    ap.add_argument("--pwin", default="", help="Phi_win model path (default: model._DEFAULT_PWIN)")
    ap.add_argument("--states", type=int, default=8, help="mid-game states to probe")
    ap.add_argument("--turns", type=int, default=60, help="self-play turns to reach mid-game")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    potential, pwin_used = load_potential(args.pwin) if args.pwin else load_potential()
    print(f"[probe] Phi_win={pwin_used} states={args.states} turns={args.turns}", flush=True)
    print("[probe]  state | " + "  ".join(f"f={f:.2f}" for f in FRACTIONS) + " |   dP(f0->f1)")

    seed_rng = random.Random(args.seed)
    deltas = []
    for i in range(args.states):
        s = seed_rng.randrange(config.EVAL_SEED_MIN, config.EVAL_SEED_MIN + 10_000_000)
        obs = _midgame_state(s, args.turns)
        if sum(1 for p in obs["planets"] if p[1] == obs.get("player", 0)) == 0:
            continue                                   # no owned planets to strip
        ps = [_pwin(potential, _flood(obs, f)) for f in FRACTIONS]
        d = ps[-1] - ps[0]
        deltas.append(d)
        print(f"[probe]   {i:3d}  | " + "  ".join(f"{p:5.3f}" for p in ps) + f" |  {d:+.4f}")

    if deltas:
        md = float(np.mean(deltas))
        verdict = ("FLAT -> Phi ~invariant to flooding: LAUNCH>4 is a FALSE prior "
                   "(shaping carries no anti-flood signal)" if abs(md) < 0.02 else
                   "P(win) DROPS with flooding: LAUNCH>4 is a REAL failure signal"
                   if md < 0 else
                   "P(win) RISES with flooding: model rewards waves (check teacher bias)")
        print(f"[probe] mean dP(full flood) = {md:+.4f} over {len(deltas)} states -> {verdict}",
              flush=True)
    else:
        print("[probe] no usable states (all eliminated?) -- raise --states / lower --turns")


if __name__ == "__main__":
    main()
