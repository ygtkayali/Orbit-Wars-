"""Train the per-planet BC policy with decision rebalancing + outcome weighting.

Decision rebalancing (the top-10 guy's no-op fix): only ~12% of owned-planet
decisions are launches, so the launch Bernoulli uses ``--launch-pos-weight`` to
keep "hold" from drowning the loss (else the policy learns to never launch — the
freeze). Outcome/strength weighting comes from each example's ``weight``
(agent_strength * game_decisiveness), set at extraction.

STREAMS shards from disk (one game in RAM at a time) — the machine has ~7GB RAM,
so loading all shards OOM-kills. Reported metrics target the freeze: launch
RECALL alongside precision, plus target/amount top-1 accuracy on launches.

Run:
    python -m prod_bc.bc_train --shards prod_bc/data/bc_shards --limit 250 --epochs 8
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import torch
from torch.nn import functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from prod_bc.bc_model import PerPlanetBC               # noqa: E402

NEG = -1e9


def _shard_paths(shard_dir, limit=None):
    paths = sorted(glob.glob(os.path.join(shard_dir, "*.pt")))
    return paths[:limit] if limit else paths


def _to_tensors(ex, device):
    f = lambda a: torch.as_tensor(a, device=device)
    return (f(ex["planets"]).float(), f(ex["planet_mask"]), f(ex["fleets"]).float(),
            f(ex["fleet_mask"]), f(ex["glob"]).float(), f(ex["edges"]).float(),
            f(ex["owned"]), f(ex["launch"]).long(), f(ex["target"]).long(),
            f(ex["amount"]).long())


def _example_loss(model, ex, device, pos_weight):
    planets, pm, fleets, fm, glob, edges, owned, launch, target, amount = _to_tensors(ex, device)
    emb, ctx = model.encode(planets.unsqueeze(0), pm.unsqueeze(0), fleets.unsqueeze(0),
                            fm.unsqueeze(0), glob.unsqueeze(0))
    emb, ctx = emb[0], ctx[0]
    owned_idx = owned.nonzero(as_tuple=True)[0]
    if owned_idx.numel() == 0:
        return None
    ll = model.launch_logits(emb.unsqueeze(0))[0][owned_idx]
    lab = launch[owned_idx].float()
    launch_loss = F.binary_cross_entropy_with_logits(
        ll, lab, pos_weight=torch.tensor(pos_weight, device=device))
    tgt_loss = ll.new_zeros(())
    amt_loss = ll.new_zeros(())
    fired = owned_idx[launch[owned_idx] == 1]
    for r in fired.tolist():
        tl = model.target_logits(emb, ctx, edges, r)
        mask = pm.clone(); mask[r] = False
        tl = torch.where(mask, tl, torch.full_like(tl, NEG))
        tgt_loss = tgt_loss + F.cross_entropy(tl.unsqueeze(0), target[r:r+1])
        al = model.amount_logits(emb, ctx, edges, r, int(target[r]))
        amt_loss = amt_loss + F.cross_entropy(al.unsqueeze(0), amount[r:r+1])
    n = max(1, fired.numel())
    return launch_loss + tgt_loss / n + amt_loss / n


@torch.no_grad()
def _eval(model, paths, device):
    """Stream val shards; per-decision launch recall/precision + target/amount acc."""
    tp = fp = fn = tgt_hit = tgt_tot = amt_hit = 0
    for path in paths:
        for ex in torch.load(path, weights_only=False):
            planets, pm, fleets, fm, glob, edges, owned, launch, target, amount = _to_tensors(ex, device)
            emb, ctx = model.encode(planets.unsqueeze(0), pm.unsqueeze(0), fleets.unsqueeze(0),
                                    fm.unsqueeze(0), glob.unsqueeze(0))
            emb, ctx = emb[0], ctx[0]
            oi = owned.nonzero(as_tuple=True)[0]
            if oi.numel() == 0:
                continue
            pred = model.launch_logits(emb.unsqueeze(0))[0][oi] > 0
            lab = launch[oi] == 1
            tp += int((pred & lab).sum()); fp += int((pred & ~lab).sum()); fn += int((~pred & lab).sum())
            for r in oi[lab].tolist():
                tl = model.target_logits(emb, ctx, edges, r)
                mask = pm.clone(); mask[r] = False
                tl = torch.where(mask, tl, torch.full_like(tl, NEG))
                tgt_tot += 1
                tgt_hit += int(int(tl.argmax()) == int(target[r]))
                al = model.amount_logits(emb, ctx, edges, r, int(target[r]))
                amt_hit += int(int(al.argmax()) == int(amount[r]))
    rec = tp / max(1, tp + fn); prec = tp / max(1, tp + fp)
    return {"launch_recall": rec, "launch_prec": prec,
            "target_acc": tgt_hit / max(1, tgt_tot), "amount_acc": amt_hit / max(1, tgt_tot),
            "n_launch": tgt_tot}


def main():
    ap = argparse.ArgumentParser(description="Train per-planet BC (streaming)")
    ap.add_argument("--shards", default=os.path.join(ROOT, "prod_bc", "data", "bc_shards"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "checkpoints", "bc_perplanet.pt"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--launch-pos-weight", type=float, default=8.0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--batch", type=int, default=16, help="examples per optimizer step")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cpu"
    torch.manual_seed(args.seed)
    paths = _shard_paths(args.shards, args.limit)
    n_val = max(1, int(len(paths) * args.val_frac)) if len(paths) > 1 else 0
    val_paths, train_paths = paths[:n_val], paths[n_val:]
    print(f"[bc] {len(paths)} shards ({len(train_paths)} train / {len(val_paths)} val), "
          f"streaming, pos_weight={args.launch_pos_weight}", flush=True)

    model = PerPlanetBC()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_paths)).tolist()
        opt.zero_grad(); nb = 0; tot = 0.0; nex = 0
        for pi in order:
            exs = torch.load(train_paths[pi], weights_only=False)
            for k in torch.randperm(len(exs)).tolist():
                ex = exs[k]; w = float(ex["weight"])
                loss = _example_loss(model, ex, device, args.launch_pos_weight)
                if loss is None:
                    continue
                (w * loss).backward(); tot += float(loss.detach()); nex += 1; nb += 1
                if nb >= args.batch:
                    opt.step(); opt.zero_grad(); nb = 0
            del exs
        if nb:
            opt.step(); opt.zero_grad()
        model.eval()
        m = _eval(model, val_paths or train_paths[:1], device)
        print(f"  ep{ep:02d} loss {tot/max(1,nex):.3f} | launch R {m['launch_recall']:.3f} "
              f"P {m['launch_prec']:.3f} | target {m['target_acc']:.3f} amount {m['amount_acc']:.3f} "
              f"(n={m['n_launch']})", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model_state": model.state_dict(),
                "metrics": _eval(model, val_paths or train_paths[:1], device)}, args.out)
    print(f"[bc] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
