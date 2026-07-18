"""Single-player clone experiment (self-contained; delete this file to remove).

Tests the curation hypothesis: clone ONE coherent strong player (default the #1
high-volume player, Jake Will) instead of the 130-player mixture. The mixture caps
target top1 at the aleatoric ceiling (~0.64) and produces incoherent "average"
play; a single-player clone removes the mixture but visits FEWER states, so the
real question is closed-loop (coverage vs coherence) — this script gives the
in-dist half + a checkpoint to benchmark vs prod_high.

CAVEAT: only ~27 of Jake's 76 games are in the local agent cache (~4.3k states) —
data-starved. Directional, not definitive.

Reuses the production encoder/heads/loss/eval; folded head only.
"""
import argparse
import glob
import os

import numpy as np
import torch

from prod_bc.arena_bc_data import collate
from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_bc.arena_bc_train import train_step, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "prod_bc", "data", "arena_feat_agent")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="Jake Will")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--hm", type=int, default=96)
    ap.add_argument("--arch", default="relational")
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hold-weight", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "checkpoints", "jake_clone.pt"))
    args = ap.parse_args()
    torch.set_num_threads(4); device = "cpu"

    recs = []
    for f in sorted(glob.glob(os.path.join(CACHE, "chunk_*.pt"))):
        recs.extend(r for r in torch.load(f, weights_only=False) if r["agent"] == args.player)
    if not recs:
        raise SystemExit(f"no records for player {args.player!r}")
    games = sorted({r["game"] for r in recs})
    rng = np.random.default_rng(args.seed); perm = rng.permutation(len(games))
    n_hold = max(1, int(len(games) * args.holdout_frac))
    hold = {games[perm[k]] for k in range(n_hold)}
    train = [r for r in recs if r["game"] not in hold]
    test = [r for r in recs if r["game"] in hold]
    print(f"player={args.player!r}  states={len(recs)}  games={len(games)}  "
          f"train={len(train)}  holdout={len(test)} ({len(hold)} games)", flush=True)

    torch.manual_seed(args.seed)
    model = ArenaPerPlanetBC(args.hidden, arch=args.arch, n_layers=args.n_layers,
                             n_heads=args.n_heads, hm=args.hm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    brng = np.random.default_rng(args.seed + 1)
    best = None
    for ep in range(args.epochs):
        model.train(); order = brng.permutation(len(train))
        for s in range(0, len(order), args.batch):
            bt = collate([train[i] for i in order[s:s + args.batch]], device)
            if not bt["o_b"].numel():
                continue
            loss = train_step(model, bt, 1.0, 1.0, args.hold_weight, 0.0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        m = evaluate(model, test, args.batch, device, separated=False)
        print(f"  ep{ep:02d}  holdout target top1 {m['target_top1']:.3f} "
              f"top3 {m['target_top3']:.3f} | decision {m['decision_acc']:.3f}", flush=True)
        if best is None or m["target_top1"] > best[0]:
            best = (m["target_top1"], m["target_top3"], ep)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model.state_dict(), "hidden": args.hidden, "arch": args.arch,
                "n_layers": args.n_layers, "n_heads": args.n_heads, "hm": args.hm,
                "separated": False, "horizon": 18,
                "args": vars(args)}, args.out)
    print(f"\n[jake-clone] best holdout top1 {best[0]:.3f} top3 {best[1]:.3f} @ep{best[2]}  "
          f"-> saved {args.out}", flush=True)
    print("  (in-dist on the player's OWN holdout — expected HIGH for a single-player "
          "clone; the real test is the closed-loop benchmark vs prod_high.)")


if __name__ == "__main__":
    main()
