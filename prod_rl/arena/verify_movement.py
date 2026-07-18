"""V2 gate: BatchedView must reproduce the single-game movement pipeline.

For sampled turns of reference games: build the ORIGINAL PlanetMovement fresh
from the recorded obs (adapter -> from_obs_tensors -> garrison_status +
distance cache) and compare every planner-facing tensor against a BatchedView
built from a replayed engine at the same turn.

Run:  python -m prod_rl.arena.verify_movement
"""
from __future__ import annotations

import argparse

import torch

from ..loader import load_production_high
from .engine import BatchedEngine
from .movement_view import BatchedView

H2, H4 = 18, 13     # config.horizon per player count


def raw_obs_from_state(state, meta):
    return {
        "planets": state["planets"],
        "fleets": state["fleets"],
        "initial_planets": state["initial_planets"],
        "comets": state["comets"],
        "comet_planet_ids": state["comet_planet_ids"],
        "step": state["step"],
        "angular_velocity": meta["angular_velocity"],
        "next_fleet_id": 0,
        "episode_steps": 500,
        "remainingOverageTime": 2.0,
        "player": 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="prod_rl/arena/reference.pt")
    ap.add_argument("--games", type=int, nargs="*", default=[0, 1, 2, 30, 31])
    ap.add_argument("--every", type=int, default=9)
    args = ap.parse_args()
    mod = load_production_high()
    import sys
    ol = sys.modules[[m for m in sys.modules if m.endswith("orbit_lite.movement")][0]] \
        if any(m.endswith("orbit_lite.movement") for m in sys.modules) else None
    from orbit_lite.movement import MovementConfig, PlanetMovement  # noqa
    from orbit_lite.distance_cache import build_distance_cache  # noqa

    games = torch.load(args.ref, weights_only=False)["games"]
    worst = {}
    n_checked = 0
    for gi in args.games:
        g = games[gi]
        players = g["meta"]["players"]
        H = H2 if players == 2 else H4
        seed = g["meta"]["episode_seed"] or g["meta"]["seed"]
        eng = BatchedEngine([seed], players=players)
        for t in range(len(g["moves"]) + 1):
            if t % args.every == 0:
                state = g["states"][t]
                raw = raw_obs_from_state(state, g["meta"])
                ot = mod.single_obs_to_tensor(raw, player_id=0)
                cfg = MovementConfig(movement_horizon=H, drift_epsilon=1e-3,
                                     track_fleets=True, player_count=players,
                                     max_tracked_fleets=128)
                mv = PlanetMovement.from_obs_tensors(ot, config=cfg)
                status = mv.garrison_status(max_horizon=H)
                cache = build_distance_cache(mv, max_k=H)

                view = BatchedView(eng, horizon=H).build()
                n = len(state["planets"])

                def upd(name, a, b):
                    dv = (a.to(torch.float64) - b.to(torch.float64)).abs().max()
                    worst[name] = max(worst.get(name, 0.0), float(dv))

                upd("x", mv.x[:, :n], view.x[0, :, :n])
                upd("y", mv.y[:, :n], view.y[0, :, :n])
                upd("alive", mv.alive_by_step[:, :n].to(torch.float32),
                    view.alive_by_step[0, :, :n].to(torch.float32))
                upd("buckets", mv.fleet_buckets[:n], view.fleet_buckets[0, :n])
                upd("g_owner", status.owner[:n].to(torch.float32),
                    view.g_owner[0, :n].to(torch.float32))
                upd("g_ships", status.ships[:n], view.g_ships[0, :n])
                upd("pre_owner", status.pre_combat_owner[:n].to(torch.float32),
                    view.g_pre_owner[0, :n].to(torch.float32))
                upd("pre_ships", status.pre_combat_ships[:n], view.g_pre_ships[0, :n])
                upd("arrivals", status.arrivals_by_owner[:n, 1:],
                    view.fleet_buckets[0, :n])
                upd("cross", cache.cross_dist[:, :n, :n], view.cross_dist[0, :, :n, :n])
                n_checked += 1
            if t < len(g["moves"]):
                eng.step([g["moves"][t]])
        print(f"game {gi} done ({players}p)", flush=True)

    print(f"\nchecked {n_checked} states; max |diff| per tensor:")
    bad = False
    for k, v in sorted(worst.items()):
        flag = "  OK" if v == 0.0 else ("  ~ok" if v < 1e-4 else "  *** DIVERGED")
        if v >= 1e-4:
            bad = True
        print(f"  {k:>10}: {v:.3e}{flag}")
    print("\nV2 GATE:", "FAILED" if bad else "PASSED")


if __name__ == "__main__":
    main()
