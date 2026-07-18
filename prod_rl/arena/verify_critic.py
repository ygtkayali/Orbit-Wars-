"""V4.2 gate: batched phi0 + critic features == single-game on recorded states.

For sampled (game, turn, seat): build the arena engine/view (ground truth) and
compare rewards_batched.phi_lane / critic_features against potential.phi0 /
critic.featurize computed from the recorded obs framed for that seat. Planets
aligned by planet id (order-robust).

Run:  python -m prod_rl.arena.verify_critic
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from ..critic import featurize as single_featurize
from ..potential import phi0 as single_phi0
from .engine import BatchedEngine
from .movement_view import BatchedView
from .rewards_batched import critic_features, phi_lane
from .verify_movement import raw_obs_from_state

H2, H4 = 18, 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="prod_rl/arena/reference.pt")
    ap.add_argument("--cases", default="0:40:0,0:120:1,1:60:0,2:200:1,3:90:0,30:50:0,30:50:2,31:100:3,38:80:1")
    args = ap.parse_args()
    games = torch.load(args.ref, weights_only=False)["games"]
    worst_phi = worst_pl = worst_gl = 0.0
    for case in args.cases.split(","):
        gi, T, seat = map(int, case.split(":"))
        g = games[gi]; players = g["meta"]["players"]
        if T >= len(g["moves"]) or seat >= players:
            continue
        H = H2 if players == 2 else H4
        eng = BatchedEngine([g["meta"]["episode_seed"] or g["meta"]["seed"]], players=players)
        for t in range(T):
            eng.step([g["moves"][t]])
        view = BatchedView(eng, horizon=H).build()
        pid = torch.arange(players); go = torch.zeros(players, dtype=torch.long)
        bphi = float(phi_lane(view, eng, pid, go)[seat])
        bf = critic_features(view, eng, pid, go)
        b_pl = bf["planets"][seat]; b_mask = bf["planet_mask"][seat]
        b_glob = bf["glob"][seat]
        b_ids = view.planet_ids[0]

        raw = raw_obs_from_state(g["states"][T], g["meta"]); raw["player"] = seat
        sphi = single_phi0(raw, seat)
        sf = single_featurize(raw, seat)
        s_pl = torch.from_numpy(sf["planets"]); s_glob = torch.from_numpy(sf["glob"])
        s_ids = [int(p[0]) for p in g["states"][T]["planets"]]

        # align planets by id
        bmap = {int(b_ids[i]): b_pl[i] for i in range(b_pl.shape[0]) if bool(b_mask[i])}
        smap = {s_ids[i]: s_pl[i] for i in range(len(s_ids))}
        common = set(bmap) & set(smap)
        pl_diff = max((float((bmap[k] - smap[k]).abs().max()) for k in common), default=0.0)
        gl_diff = float((b_glob - s_glob).abs().max())
        phi_diff = abs(bphi - sphi)
        worst_phi = max(worst_phi, phi_diff); worst_pl = max(worst_pl, pl_diff)
        worst_gl = max(worst_gl, gl_diff)
        extra = len(set(bmap) ^ set(smap))
        print(f"game {gi} t{T} seat{seat} {players}p: phi {phi_diff:.2e}, "
              f"planets {pl_diff:.2e}, glob {gl_diff:.2e}, {extra} unmatched", flush=True)
    ok = worst_phi < 1e-5 and worst_pl < 1e-5 and worst_gl < 1e-5
    print(f"\nV4.2 CRITIC GATE: phi {worst_phi:.2e}, planets {worst_pl:.2e}, "
          f"glob {worst_gl:.2e} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
