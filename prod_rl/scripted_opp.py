"""Bridge: run kaggle-native rule-based agents (the Agents/ dataset) as opponents inside
the fast tensor-arena PPO rollout — route A.

The arena trains in tensor space (`BatchedEngine`), but the rule-based agents are kaggle
`agent(obs)` callables. `arena_to_obs` reverses `arena_submission._ObsState` (engine state
-> the 6 obs keys these agents actually read), and `inject_scripted` runs an agent per
scripted opponent lane and MERGES its launches into the NN driver's launch dict, by lane.

This lets the learner train against a DIVERSE field of real opponents — the piece every
self-play / proxy experiment was missing — without porting each agent to the arena. The
engine re-validates ownership/ship-count on every launch, so a loose agent move is safe.
"""
from __future__ import annotations

import importlib.util
import math

import torch

from prod_rl.arena.engine import M_CAP


def load_scripted(path):
    """Load a kaggle `agent(obs)` callable from a .py file path (same loader as the
    Agents/ round-robin)."""
    spec = importlib.util.spec_from_file_location(f"scripted_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.agent


def arena_to_obs(eng, b, seat, A, cache):
    """Build a kaggle obs (the 6 keys the rule-based agents read: planets, fleets,
    angular_velocity, player, step, num_players) from engine game `b`. Planets/fleets are
    shared across a game's seats, so cache per game and only swap `player`."""
    if b not in cache:
        pid = eng.pid[b].tolist(); own = eng.owner[b].tolist()
        px = eng.pos[b, :, 0].tolist(); py = eng.pos[b, :, 1].tolist()
        rad = eng.radius[b].tolist(); shp = eng.ships[b].tolist()
        prd = eng.prod[b].tolist(); al = eng.alive[b].tolist()
        pl = [[int(pid[i]), int(own[i]), float(px[i]), float(py[i]),
               float(rad[i]), float(shp[i]), float(prd[i])]
              for i in range(len(al)) if al[i]]
        fa = eng.f_alive[b].tolist(); fid = eng.f_id[b].tolist(); fo = eng.f_owner[b].tolist()
        fx = eng.f_pos[b, :, 0].tolist(); fy = eng.f_pos[b, :, 1].tolist()
        fdx = eng.f_dir[b, :, 0].tolist(); fdy = eng.f_dir[b, :, 1].tolist()
        ff = eng.f_from[b].tolist(); fs = eng.f_ships[b].tolist()
        fl = [[int(fid[j]), int(fo[j]), float(fx[j]), float(fy[j]),
               math.atan2(float(fdy[j]), float(fdx[j])), int(ff[j]), float(fs[j])]
              for j in range(len(fa)) if fa[j]]
        cache[b] = (pl, fl, float(eng.angvel[b]), int(eng.step_count[b]))
    pl, fl, av, step = cache[b]
    return {"planets": pl, "fleets": fl, "angular_velocity": av,
            "player": int(seat), "step": step, "num_players": int(A)}


@torch.no_grad()
def inject_scripted(launches, eng, scripted, planner, pid, game_of, A):
    """Overwrite the scripted opponent lanes in the NN launch dict with their agents'
    moves. `scripted`: {global_lane_n -> agent}. Returns the merged launch dict (same
    keys/shape as `launches`: src_pid/angle/ships/valid [B,A,M_CAP])."""
    if not scripted:
        return launches
    device = pid.device
    N = pid.shape[0]
    B = N // A
    src = torch.zeros(N, M_CAP, dtype=torch.long, device=device)
    ang = torch.zeros(N, M_CAP, dtype=torch.float32, device=device)
    snd = torch.zeros(N, M_CAP, dtype=torch.float32, device=device)
    val = torch.zeros(N, M_CAP, dtype=torch.bool, device=device)
    cache = {}
    for n, agent in scripted.items():
        b, seat = n // A, n % A
        try:
            moves = agent(arena_to_obs(eng, b, seat, A, cache)) or []
        except Exception:
            moves = []                       # a broken agent turn -> HOLD (engine handles it)
        for l, mv in enumerate(moves[:M_CAP]):
            if not mv or len(mv) < 3:
                continue
            src[n, l] = int(mv[0]); ang[n, l] = float(mv[1])
            snd[n, l] = float(mv[2]); val[n, l] = True
    scd = planner._launch_tensors(src, ang, snd, val, pid, game_of)   # [B,A,M_CAP]
    is_s = torch.zeros(B, A, dtype=torch.bool, device=device)
    for n in scripted:
        is_s[n // A, n % A] = True
    m = is_s.unsqueeze(-1)
    return {k: torch.where(m, scd[k].to(launches[k].dtype), launches[k])
            for k in ("src_pid", "angle", "ships", "valid")}
