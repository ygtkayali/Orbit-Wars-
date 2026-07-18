"""Diagnose a low/zero-launch ("freeze") game for the folded-head arena BC.

Plays ONE game (shadow BatchedEngine synced to the real kaggle env, opponent
new_agent — same as arena_bc_harness) and logs, per turn, the decode internals
that separate the two freeze causes:

  - reachable: total # of edge-reachable targets across owned planets. If this is
    0, every owned planet is FORCED to HOLD (combined = [hold, all -1e9] -> HOLD),
    regardless of the policy -> the freeze is the reachability gate.
  - P(launch): mean over owned planets of 1 - softmax([hold | reachable targets])[0].
    If reachable > 0 but P(launch) ~ 0, the model genuinely over-holds.

Usage: python -m prod_bc.arena_bc_diag --seed 900006 --seat 0 \
           --ckpt prod_bc/checkpoints/arena_bc_folded_kaggle.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl.state import GameState                              # noqa: E402
from prod_rl.loader import import_kaggle_make, seat_observation  # noqa: E402
from prod_rl.arena.engine import BatchedEngine              # noqa: E402
from prod_rl.arena.movement_view import BatchedView         # noqa: E402
from prod_bc.arena_features import bc_features              # noqa: E402
from prod_bc.arena_bc_model import ArenaPerPlanetBC         # noqa: E402

_REACH = 2   # edge channel index for `reachable`


def _decode_stats(model, f, gen):
    """Per owned planet: reachable-target count + P(launch). Also samples the
    launch decisions (to advance the game like the harness). Returns
    (n_owned, total_reach, mean_p_launch, n_sampled_launch)."""
    planets, pmask, edges = f["planets"], f["planet_mask"], f["edges"]
    emb, ctx = model.encode(planets, pmask, f["fleets"], f["fleet_mask"], f["glob"], edges)
    own = (planets[0, :, 0] > 0.5) & pmask[0]
    reach_all = edges[0, :, :, _REACH] > 0.5
    b0 = torch.zeros(1, dtype=torch.long)
    owned_rows = own.nonzero(as_tuple=True)[0].tolist()
    p_launch, reach_counts, n_launch = [], [], 0
    for src in owned_rows:
        sr = torch.tensor([src])
        hold = model.hold_logits_batched(emb, ctx, b0, sr)[0]
        tl = model.target_logits_batched(emb, ctx, edges, b0, sr)[0]
        reach = reach_all[src].clone(); reach[src] = False; reach &= pmask[0]
        reach_counts.append(int(reach.sum()))
        tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
        combined = torch.cat([hold.view(1), tl])
        probs = torch.softmax(combined, 0)
        p_launch.append(1.0 - float(probs[0]))
        if int(torch.multinomial(probs, 1, generator=gen)) != 0:
            n_launch += 1
    n = len(owned_rows)
    return (n, sum(reach_counts),
            (sum(p_launch) / n if n else 0.0), n_launch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "prod_bc", "checkpoints", "arena_bc_folded_kaggle.pt"))
    ap.add_argument("--seed", type=int, default=900006)
    ap.add_argument("--seat", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--rng", type=int, default=0)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    model = ArenaPerPlanetBC(ck.get("hidden", 128), arch=ck.get("arch", "deepset"),
                             n_layers=ck.get("n_layers", 2), n_heads=ck.get("n_heads", 4), hm=ck.get("hm", 64))
    model.load_state_dict(ck["model"]); model.eval()
    gen = torch.Generator().manual_seed(args.rng)
    spec = importlib.util.spec_from_file_location("na", os.path.join(ROOT, "new_agent.py"))
    opp = importlib.util.module_from_spec(spec); spec.loader.exec_module(opp)

    make = import_kaggle_make(); env = make("orbit_wars")
    env.configuration.seed = args.seed; env.info = None; env.reset(num_agents=2)
    epi = dict(env.info or {}).get("seed")
    shadow = BatchedEngine([epi if epi is not None else args.seed], players=2)

    turns = zero_reach = 0; psum = 0.0
    with torch.no_grad():
        t = 0
        while not env.done:
            view = BatchedView(shadow, args.horizon).build()
            f = bc_features(view, shadow, torch.tensor([args.seat]),
                            torch.zeros(1, dtype=torch.long), args.horizon)
            n_owned, reach, p_launch, n_launch = _decode_stats(model, f, gen)
            obs0 = env.state[0]["observation"]
            bp = sum(1 for p in obs0["planets"] if p[1] == args.seat)
            op = sum(1 for p in obs0["planets"] if p[1] == 1 - args.seat)
            turns += 1; psum += p_launch
            if reach == 0:
                zero_reach += 1
            if t % 5 == 0 or t < 8:
                print(f"t{t:3d} | mine P={bp:2d} opp P={op:2d} | owned={n_owned} "
                      f"reachable_targets={reach:2d} P(launch)~{p_launch:.3f} "
                      f"sampled_launch={n_launch}", flush=True)
            # re-decode deterministically is overkill; reuse the sampled action via harness decode
            from prod_bc.arena_bc_harness import decode
            m_bc = decode(model, f, GameState(seat_observation(env, args.seat)), view, gen)
            m_opp = opp.agent(seat_observation(env, 1 - args.seat)) or []
            mv = [None, None]; mv[args.seat] = m_bc; mv[1 - args.seat] = m_opp
            env.step(mv); shadow.step([mv]); t += 1
    rewards = [env.state[p].get("reward") for p in range(2)]
    print(f"\nSUMMARY seed={args.seed} seat={args.seat} turns={turns} | "
          f"0-reachable turns={zero_reach} ({100*zero_reach/max(1,turns):.0f}%) | "
          f"mean P(launch)={psum/max(1,turns):.3f} | rewards={rewards}", flush=True)


if __name__ == "__main__":
    main()
