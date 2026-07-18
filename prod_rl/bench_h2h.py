#!/usr/bin/env python
"""Head-to-head benchmark: play checkpoint A vs checkpoint B over N seeds.

The complement to `eval_vs_prodhigh` (which scores vs the fixed prod_high planner):
this pits two NN checkpoints directly against each other, so you can ask "is the new
champion actually stronger than the old one?" independent of the prod_high proxy.

Both sides decode with the DEPLOYMENT policy (sampled at --tau, == the deploy point),
via `pp_eval.eval_vs`. In 2p it plays BOTH seats (A on seat 0 then seat 1) for a
seat-balanced win rate over 2N games; in 4p it's A vs three copies of B (winner-take-
all). Handles both checkpoint layouts: BC (arch at top level) and PPO (arch nested
under "model_kwargs").

NB: the arena engine uses a spawn ProcessPool, so this MUST run under the __main__
guard (workers re-import the module).

Usage:
    python -m prod_rl.bench_h2h A.pt B.pt --n 25            # 2p, 50 games
    python -m prod_rl.bench_h2h A.pt B.pt --n 25 --players 4
    python -m prod_rl.bench_h2h A.pt B.pt --n 50 --max-turns 300 --tau 0.7
"""
import argparse
import time

import torch

from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_rl.pp_eval import eval_vs


def _load(path, device):
    """Return (ck, model_kwargs, horizon, separated), tolerant of BC or PPO layout."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("model_kwargs") or ck          # PPO nests arch under model_kwargs; BC is top-level
    mk = dict(hidden=cfg["hidden"], arch=cfg["arch"], n_layers=cfg["n_layers"],
              n_heads=cfg["n_heads"], hm=cfg["hm"])
    horizon = int(ck.get("horizon") or cfg.get("horizon") or 18)
    separated = bool(ck.get("separated", (ck.get("args") or {}).get("separated", False)))
    return ck, mk, horizon, separated


def main():
    ap = argparse.ArgumentParser(description="head-to-head: checkpoint A vs checkpoint B")
    ap.add_argument("ckpt_a", help="model under test (the learner / 'A')")
    ap.add_argument("ckpt_b", help="opponent ('B')")
    ap.add_argument("--n", type=int, default=25,
                    help="number of seeds; 2p plays both seats -> 2N games (default 25)")
    ap.add_argument("--players", type=int, default=2, choices=(2, 4))
    ap.add_argument("--tau", type=float, default=0.7, help="decode temperature (deploy point)")
    ap.add_argument("--max-turns", type=int, default=300, help="per-game turn cap (Φ0 adjudicates)")
    ap.add_argument("--seed0", type=int, default=900_000, help="first seed (held-out range)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(4)

    ck_a, mk_a, h_a, sep_a = _load(args.ckpt_a, device)
    ck_b, mk_b, h_b, sep_b = _load(args.ckpt_b, device)
    if sep_a != sep_b:
        print(f"[h2h] WARNING: separated mismatch A={sep_a} B={sep_b}; using A's decode mode",
              flush=True)
    if mk_a["arch"] != mk_b["arch"] or mk_a["hidden"] != mk_b["hidden"]:
        print(f"[h2h] note: arch differs A={mk_a['arch']}/{mk_a['hidden']} "
              f"B={mk_b['arch']}/{mk_b['hidden']} (fine — each loads its own).", flush=True)

    model_a = ArenaPerPlanetBC(**mk_a).to(device)
    model_a.load_state_dict(ck_a["model"]); model_a.eval()

    seeds = list(range(args.seed0, args.seed0 + args.n))
    n_games = (2 if args.players == 2 else 1) * args.n
    print(f"[h2h] A={args.ckpt_a} (iter={ck_a.get('iter')}, vs_ph={ck_a.get('eval_vs_prodhigh')})\n"
          f"      B={args.ckpt_b} (iter={ck_b.get('iter')}, vs_ph={ck_b.get('eval_vs_prodhigh')})\n"
          f"      players={args.players} n={args.n} games={n_games} tau={args.tau} "
          f"max_turns={args.max_turns} device={device}", flush=True)

    t0 = time.time()
    wr, info = eval_vs(model_a, ck_b["model"], mk_b, seeds, players=args.players,
                       horizon=h_a, device=device, temperature=args.tau,
                       separated=sep_a, max_turns=args.max_turns)
    print(f"[h2h] RESULT  A beats B  wr={wr:.4f}  {info}  ({(time.time()-t0)/60:.1f} min)",
          flush=True)


if __name__ == "__main__":
    main()
