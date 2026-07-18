"""Diagnostic eval for a trained arena BC checkpoint on the feat-dir holdout.

Reports target-head top-1 / top-3 accuracy and a relay (ally target) vs capture
(enemy/neutral target) breakdown — to separate "features too weak" from "target
is intrinsically multi-modal" (several near-equivalent relays => top-1 ceiling
below 1.0 even for a perfect policy). Reproduces the trainer's game-disjoint
holdout split (same --seed / --holdout-frac).
"""
from __future__ import annotations

import argparse
import glob
import os

import torch

from prod_bc.arena_bc_data import collate
from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_bc.arena_bc_train import _target_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "prod_bc", "checkpoints", "arena_bc_folded.pt"))
    ap.add_argument("--feat-dir", default=os.path.join(ROOT, "prod_bc", "data", "arena_feat"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    model = ArenaPerPlanetBC(ck.get("hidden", 128), arch=ck.get("arch", "deepset"),
                             n_layers=ck.get("n_layers", 2), n_heads=ck.get("n_heads", 4), hm=ck.get("hm", 64)).to(device)
    model.load_state_dict(ck["model"]); model.eval()

    recs = []
    for fp in sorted(glob.glob(os.path.join(args.feat_dir, "*.pt"))):
        recs.extend(torch.load(fp, weights_only=False))
    games = sorted({r.get("game") for r in recs})
    rng = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(games), generator=rng).tolist()
    n_hold = max(1, int(len(games) * args.holdout_frac))
    hold = {games[perm[k]] for k in range(n_hold)}
    holdout = [r for r in recs if r.get("game") in hold]
    print(f"[eval] {len(holdout)} holdout states from {len(hold)} games")

    t1 = t3 = n = 0
    relay_t1 = relay_n = cap_t1 = cap_n = 0
    with torch.no_grad():
        for i in range(0, len(holdout), args.batch_size):
            bt = collate(holdout[i:i + args.batch_size], device)
            launched = bt["o_label"] > 0
            if not bool(launched.any()):
                continue
            b_idx = bt["o_b"][launched]; src = bt["o_src"][launched]
            tgt = bt["o_label"][launched] - 1
            emb, ctx = model.encode(bt["planets"], bt["planet_mask"], bt["fleets"],
                                    bt["fleet_mask"], bt["glob"], bt["edges"])
            tl = model.target_logits_batched(emb, ctx, bt["edges"], b_idx, src)
            tm = _target_mask(bt["planet_mask"], b_idx, src)
            tl = tl.masked_fill(~tm, -1e9)
            top3 = tl.topk(min(3, tl.shape[1]), dim=1).indices
            c1 = tl.argmax(1) == tgt
            c3 = (top3 == tgt.unsqueeze(1)).any(1)
            t1 += int(c1.sum()); t3 += int(c3.sum()); n += tgt.numel()
            # relay vs capture: is the TRUE target an ally? planets[...,0]==own channel
            is_ally = bt["planets"][b_idx, tgt, 0] > 0.5
            relay_t1 += int(c1[is_ally].sum()); relay_n += int(is_ally.sum())
            cap_t1 += int(c1[~is_ally].sum()); cap_n += int((~is_ally).sum())
    print(f"[eval] target top1 {t1/max(1,n):.3f}  top3 {t3/max(1,n):.3f}  (N={n})")
    print(f"       relay(ally) top1 {relay_t1/max(1,relay_n):.3f}  (N={relay_n}, "
          f"{relay_n/max(1,n)*100:.0f}% of launches)")
    print(f"       capture(enemy/neutral) top1 {cap_t1/max(1,cap_n):.3f}  (N={cap_n})")


if __name__ == "__main__":
    main()
