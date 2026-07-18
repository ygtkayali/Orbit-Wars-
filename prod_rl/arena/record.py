"""V0: reference recorder — the parity contract for every arena phase.

Plays games through the CURRENT trusted stack (kaggle interpreter + prod_high
runtimes via seat_observation) and records, per turn:

  - the full engine state (planets [P,7], fleets [F,7] raw rows),
  - every seat's submitted moves,
  - and final rewards.

The batched engine (V1) replays the recorded MOVES and must reproduce the
recorded states exactly; the batched planner (V3) replays the recorded STATES
and must reproduce the recorded moves.

Run:  python -m prod_rl.arena.record --out prod_rl/arena/reference.pt
"""
from __future__ import annotations

import argparse
import time

import torch

from ..loader import import_kaggle_make, load_production_high, seat_observation


def record_game(seed: int, players: int = 2, max_turns: int | None = None) -> dict:
    mod = load_production_high()
    make = import_kaggle_make()
    env = make("orbit_wars")
    env.configuration.seed = seed
    env.info = None
    env.reset(num_agents=players)
    runtimes = [mod.ProducerLiteRuntime() for _ in range(players)]

    states, moves_log = [], []
    obs0 = env.state[0]["observation"]
    meta = {
        "seed": seed, "players": players,
        "angular_velocity": float(obs0["angular_velocity"]),
        "initial_planets": [list(map(float, p)) for p in obs0["initial_planets"]],
        "episode_seed": dict(env.info or {}).get("seed"),
    }
    def snap_comets(obs):
        return [{"planet_ids": list(g["planet_ids"]),
                 "paths": [[list(map(float, pt)) for pt in path] for path in g["paths"]],
                 "path_index": int(g["path_index"])}
                for g in obs.get("comets", [])]

    turn = 0
    while not env.done and (max_turns is None or turn < max_turns):
        obs = env.state[0]["observation"]
        states.append({
            "planets": [list(map(float, p)) for p in obs["planets"]],
            "fleets": [list(map(float, f)) for f in obs.get("fleets", [])],
            "comet_planet_ids": list(obs.get("comet_planet_ids", [])),
            "comets": snap_comets(obs),
            "initial_planets": [list(map(float, p)) for p in obs["initial_planets"]],
            "step": int(obs.get("step", turn)),
        })
        mv = []
        for p in range(players):
            raw = seat_observation(env, p)
            ot = mod.single_obs_to_tensor(raw, player_id=p)
            with torch.no_grad():
                row = runtimes[p].tensor_action(ot)
            mv.append(mod.sparse_action_row_to_moves(row, raw, player_id=p))
        moves_log.append(mv)
        env.step(mv)
        turn += 1
    # terminal state too
    obs = env.state[0]["observation"]
    states.append({
        "planets": [list(map(float, p)) for p in obs["planets"]],
        "fleets": [list(map(float, f)) for f in obs.get("fleets", [])],
        "comet_planet_ids": list(obs.get("comet_planet_ids", [])),
        "comets": snap_comets(obs),
        "initial_planets": [list(map(float, p)) for p in obs["initial_planets"]],
        "step": int(obs.get("step", turn)),
    })
    return {"meta": meta, "states": states, "moves": moves_log,
            "rewards": [env.state[p].get("reward") for p in range(players)],
            "done": bool(env.done)}


def main():
    ap = argparse.ArgumentParser(description="arena V0 reference recorder")
    ap.add_argument("--out", default="prod_rl/arena/reference.pt")
    ap.add_argument("--seeds2p", type=int, default=30)
    ap.add_argument("--seeds4p", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=555_000)
    args = ap.parse_args()
    games = []
    t0 = time.time()
    for i in range(args.seeds2p):
        games.append(record_game(args.seed0 + i, players=2))
        print(f"[record] 2p {i+1}/{args.seeds2p} turns={len(games[-1]['moves'])} "
              f"({time.time()-t0:.0f}s)", flush=True)
    for i in range(args.seeds4p):
        games.append(record_game(args.seed0 + 10_000 + i, players=4))
        print(f"[record] 4p {i+1}/{args.seeds4p} turns={len(games[-1]['moves'])} "
              f"({time.time()-t0:.0f}s)", flush=True)
    torch.save({"games": games}, args.out)
    print(f"[record] saved {len(games)} reference games -> {args.out}")


if __name__ == "__main__":
    main()
