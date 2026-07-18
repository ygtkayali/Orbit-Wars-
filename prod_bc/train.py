"""Supervised trainer for the Jake-Will imitation reranker.

Reuses ``prod_rl.driver.turn_stats`` verbatim as the differentiable logits
builder: per greedy iteration it forms ``softmax([score+residual ; stop]/tau)``
exactly as deployment does, so the cross-entropy toward Jake's recorded action
(``CE = -logprob``) trains the same distribution that ``ResidualScorer`` decodes
at eval. Decisiveness-weighted; held-out split is by game.

At init the residual is zero and the stop bias is the scripted ``roi_threshold``,
so epoch-0 accuracy == production_high's own agreement with Jake — the baseline
the reranker must beat.

Run:
    python -m prod_bc.train --data prod_bc/data/jake_stage0.pt \
        --out prod_bc/checkpoints/jake_reranker.pt --epochs 30
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from prod_rl.constants import SCORE_TEMPERATURE          # noqa: E402
from prod_rl.driver import TurnRecord, turn_stats        # noqa: E402
from prod_rl.policy import ResidualScorer                # noqa: E402


def _to_record(t):
    rec = TurnRecord(turn=0, features=t["features"], base_score=t["base_score"])
    rec.masks = t["masks"]
    rec.actions = t["actions"]
    return rec


def _split_by_game(turns, val_frac=0.2, seed=0):
    games = sorted({t["episode"] for t in turns})
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(games), generator=rng).tolist()
    n_val = max(1, int(len(games) * val_frac))
    val_games = {games[i] for i in perm[:n_val]}
    train = [t for t in turns if t["episode"] not in val_games]
    val = [t for t in turns if t["episode"] in val_games]
    return train, val


@torch.no_grad()
def _accuracy(model, turns, tau):
    """Per-decision top-1 accuracy (argmax logits == Jake's action), split into
    launch vs stop decisions."""
    from prod_rl.constants import STOP_LOGIT_INIT
    launch_hit = launch_tot = stop_hit = stop_tot = 0
    for t in turns:
        rec = _to_record(t)
        residual = model(rec.features)
        finite = torch.isfinite(rec.base_score)
        adjusted = torch.where(finite, rec.base_score + residual, rec.base_score)
        neg_inf = torch.full_like(adjusted, float("-inf"))
        for mask, action in zip(rec.masks, rec.actions):
            stop = model.stop_logit(rec.features, mask)
            logits = torch.cat([torch.where(mask, adjusted, neg_inf), stop.reshape(1)]) / tau
            pred = int(logits.argmax())
            C = int(adjusted.shape[0])
            if action == C:
                stop_tot += 1
                stop_hit += int(pred == action)
            else:
                launch_tot += 1
                launch_hit += int(pred == action)
    return {
        "launch_acc": launch_hit / max(1, launch_tot), "launch_n": launch_tot,
        "stop_acc": stop_hit / max(1, stop_tot), "stop_n": stop_tot,
        "overall_acc": (launch_hit + stop_hit) / max(1, launch_tot + stop_tot),
    }


def _epoch(model, turns, opt, tau, batch_turns, seed):
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(turns), generator=rng).tolist()
    total_loss = wsum = 0.0
    opt.zero_grad()
    n_in_batch = 0
    for j, i in enumerate(order):
        t = turns[i]
        rec = _to_record(t)
        w = t["weight"]
        logp = turn_stats(model, rec, tau)["logprob"]
        loss = -(w * logp)
        loss.backward()
        total_loss += float(loss.detach())
        wsum += w * len(rec.actions)
        n_in_batch += 1
        if n_in_batch >= batch_turns or j == len(order) - 1:
            opt.step()
            opt.zero_grad()
            n_in_batch = 0
    return total_loss / max(1.0, wsum)


def main():
    ap = argparse.ArgumentParser(description="Train Jake imitation reranker")
    ap.add_argument("--data", default=os.path.join(ROOT, "prod_bc", "data", "jake_stage0.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "checkpoints", "jake_reranker.pt"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-turns", type=int, default=16)
    ap.add_argument("--tau", type=float, default=SCORE_TEMPERATURE)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    blob = torch.load(args.data, weights_only=False)
    turns, feat_dim = blob["turns"], blob["feature_dim"]
    train, val = _split_by_game(turns, args.val_frac, args.seed)
    print(f"[train] {len(turns)} turns ({len(train)} train / {len(val)} val by game), "
          f"feat_dim={feat_dim}, tau={args.tau}", flush=True)

    torch.manual_seed(args.seed)
    model = ResidualScorer(feature_dim=feat_dim)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    base = _accuracy(model, val, args.tau)   # epoch-0 == production_high vs Jake
    print(f"[base] prod_high vs Jake | launch {base['launch_acc']:.3f} "
          f"(n={base['launch_n']}) stop {base['stop_acc']:.3f} (n={base['stop_n']}) "
          f"overall {base['overall_acc']:.3f}", flush=True)

    best_acc, best_state = base["launch_acc"], None
    for ep in range(1, args.epochs + 1):
        tr_loss = _epoch(model, train, opt, args.tau, args.batch_turns, args.seed + ep)
        m = _accuracy(model, val, args.tau)
        flag = ""
        if m["launch_acc"] > best_acc:
            best_acc = m["launch_acc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            flag = " *"
        print(f"  ep{ep:02d} loss {tr_loss:.4f} | val launch {m['launch_acc']:.3f} "
              f"stop {m['stop_acc']:.3f} overall {m['overall_acc']:.3f}{flag}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    final = _accuracy(model, val, args.tau)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model_state": model.state_dict(), "feature_dim": feat_dim,
                "tau": args.tau, "teacher": blob.get("teacher"),
                "val_metrics": final, "base_metrics": base}, args.out)
    print(f"[train] best val launch_acc {best_acc:.3f} (base {base['launch_acc']:.3f}) "
          f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
