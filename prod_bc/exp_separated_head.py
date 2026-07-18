"""A/B experiment (read-only): does SEPARATING the hold/fire gate from target
selection lift target top1 vs the FOLDED {HOLD|target} head?

Hypothesis (user): the folded head trains the target logits through one softmax
that also contains HOLD, so on launch rows the target-vs-target gradient is
diluted by competing against HOLD. A separated head trains the target softmax
CONDITIONAL on firing (pure target-vs-target) and could recover that dilution.

This isolates exactly that by training TWO models from the SAME init / data /
batch order / steps, differing ONLY in the loss:
  A) FOLDED   — arena_bc_train.train_step (one {HOLD|target} CE, hold_weight).
  B) SEPARATED— gate BCE on sigmoid(-hold_logit) vs is_launch (hold_weight on the
                HOLD rows) + target CE over target_logits on LAUNCH rows only.
Both are scored with the IDENTICAL target top1/top3 metric (argmax over masked
target logits on launch rows, exactly like arena_bc_eval).

SCOPE: this answers the TARGET-TOP1 question on matched data/steps. Absolute top1
will be BELOW the production 0.64 (a short run on a data subset) — the DELTA
(separated - folded) is the signal. The FREEZE / closed-loop question needs
Kaggle-scale training and is deferred; it is NOT answered here.

Read-only: trains throwaway models in memory, writes no checkpoint, touches no
production model/agent/training file.
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from prod_bc.arena_bc_data import collate
from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_bc.arena_bc_train import train_step, _owned_combined, _target_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "prod_bc", "data", "arena_feat_agent")


def separated_step(model, bt, w_t, w_a, w_gate, hold_w):
    """Loss B: independent gate (sigmoid(-hold_logit)) + pure target-vs-target CE."""
    emb, ctx = model.encode(bt["planets"], bt["planet_mask"],
                            bt["fleets"], bt["fleet_mask"], bt["glob"], bt["edges"])
    combined, tl = _owned_combined(model, bt, emb, ctx)   # combined[:,0]=hold, tl masked
    hold = combined[:, 0]
    label = bt["o_label"]
    is_launch = (label > 0).float()
    ow = bt["o_w"]
    gate_w = ow * torch.where(label == 0, ow.new_tensor(hold_w), ow.new_tensor(1.0))
    # gate: P(fire) = sigmoid(-hold)  -> logit for the positive (fire) class is -hold
    gate_ce = F.binary_cross_entropy_with_logits(-hold, is_launch, reduction="none")
    gate_loss = (gate_ce * gate_w).sum() / gate_w.sum().clamp(min=1.0)
    # target: pure target-vs-target CE on launch rows only
    launched = label > 0
    loss = w_gate * gate_loss
    if bool(launched.any()):
        tt = label[launched] - 1
        ce_t = F.cross_entropy(tl[launched], tt, reduction="none")
        tw = ow[launched]
        loss = loss + w_t * (ce_t * tw).sum() / tw.sum().clamp(min=1.0)
        al = model.amount_logits_batched(emb, ctx, bt["edges"], bt["o_b"][launched],
                                         bt["o_src"][launched], tt)
        ce_a = F.cross_entropy(al, bt["o_amt"][launched], reduction="none")
        loss = loss + w_a * (ce_a * tw).sum() / tw.sum().clamp(min=1.0)
    return loss


@torch.no_grad()
def evaluate(model, hold_recs, batch, device):
    """IDENTICAL target top1/top3 metric for both heads (argmax over masked target
    logits on launch rows) + gate calibration (mean P_fire on launch vs hold rows)."""
    model.eval()
    t1 = t3 = n = 0
    pf_launch = []; pf_hold = []
    for i in range(0, len(hold_recs), batch):
        bt = collate(hold_recs[i:i + batch], device)
        launched = bt["o_label"] > 0
        if not bool(launched.any()):
            continue
        emb, ctx = model.encode(bt["planets"], bt["planet_mask"], bt["fleets"],
                                bt["fleet_mask"], bt["glob"], bt["edges"])
        combined, tl_all = _owned_combined(model, bt, emb, ctx)
        # gate calibration over ALL owned decisions: P_fire = 1 - softmax(combined)[0]
        pfire = 1.0 - torch.softmax(combined, dim=1)[:, 0]
        lab = bt["o_label"]
        pf_launch.append(pfire[lab > 0]); pf_hold.append(pfire[lab == 0])
        # target metric on launch rows
        b_idx = bt["o_b"][launched]; src = bt["o_src"][launched]
        tgt = bt["o_label"][launched] - 1
        tl = model.target_logits_batched(emb, ctx, bt["edges"], b_idx, src)
        tl = tl.masked_fill(~_target_mask(bt["planet_mask"], b_idx, src), -1e9)
        top3 = tl.topk(min(3, tl.shape[1]), dim=1).indices
        t1 += int((tl.argmax(1) == tgt).sum())
        t3 += int((top3 == tgt.unsqueeze(1)).any(1).sum())
        n += tgt.numel()
    pfl = torch.cat(pf_launch).mean().item() if pf_launch else float("nan")
    pfh = torch.cat(pf_hold).mean().item() if pf_hold else float("nan")
    return t1 / max(1, n), t3 / max(1, n), n, pfl, pfh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--arch", default="relational")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--hm", type=int, default=96)
    ap.add_argument("--hold-weight", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--w-gate", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = "cpu"

    files = sorted(glob.glob(os.path.join(CACHE, "chunk_*.pt")))[:args.shards]
    recs = []
    for f in files:
        recs.extend(torch.load(f, map_location="cpu", weights_only=False))
    games = sorted({r["game"] for r in recs})
    rng = np.random.default_rng(args.seed)
    perm_g = rng.permutation(len(games))
    n_hold = max(1, int(len(games) * args.holdout_frac))
    hold_games = {games[perm_g[k]] for k in range(n_hold)}
    train_recs = [r for r in recs if r["game"] not in hold_games]
    hold_recs = [r for r in recs if r["game"] in hold_games]
    print(f"shards={args.shards} states={len(recs)} train={len(train_recs)} "
          f"holdout={len(hold_recs)} ({len(hold_games)} games)", flush=True)

    mk = dict(hidden=args.hidden, arch=args.arch, n_layers=args.n_layers,
              n_heads=args.n_heads, hm=args.hm)
    torch.manual_seed(args.seed)
    folded = ArenaPerPlanetBC(**mk).to(device)
    init_state = {k: v.clone() for k, v in folded.state_dict().items()}
    sep = ArenaPerPlanetBC(**mk).to(device)
    sep.load_state_dict(init_state)          # IDENTICAL init
    opt_f = torch.optim.AdamW(folded.parameters(), lr=args.lr, weight_decay=1e-2)
    opt_s = torch.optim.AdamW(sep.parameters(), lr=args.lr, weight_decay=1e-2)

    brng = np.random.default_rng(args.seed + 1)
    for ep in range(args.epochs):
        folded.train(); sep.train()
        order = brng.permutation(len(train_recs))
        rf = rs = nb = 0
        t0 = time.time()
        for s in range(0, len(order), args.batch):
            chunk = [train_recs[i] for i in order[s:s + args.batch]]
            bt = collate(chunk, device)                 # SAME batch for both arms
            lf = train_step(folded, bt, 1.0, 1.0, args.hold_weight, 0.0)
            opt_f.zero_grad(set_to_none=True); lf.backward()
            torch.nn.utils.clip_grad_norm_(folded.parameters(), 1.0); opt_f.step()
            ls = separated_step(sep, bt, 1.0, 1.0, args.w_gate, args.hold_weight)
            opt_s.zero_grad(set_to_none=True); ls.backward()
            torch.nn.utils.clip_grad_norm_(sep.parameters(), 1.0); opt_s.step()
            rf += float(lf.detach()); rs += float(ls.detach()); nb += 1
        print(f"  ep{ep} folded_loss={rf/max(1,nb):.4f} sep_loss={rs/max(1,nb):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    f1, f3, fn, fpl, fph = evaluate(folded, hold_recs, args.batch, device)
    s1, s3, sn, spl, sph = evaluate(sep, hold_recs, args.batch, device)
    print("\n" + "=" * 68)
    print(f"holdout launch rows: {fn}")
    print(f"{'head':<12}{'top1':>8}{'top3':>8}   {'P_fire|launch':>14}{'P_fire|hold':>13}")
    print(f"{'FOLDED':<12}{f1:>8.3f}{f3:>8.3f}   {fpl:>14.3f}{fph:>13.3f}")
    print(f"{'SEPARATED':<12}{s1:>8.3f}{s3:>8.3f}   {spl:>14.3f}{sph:>13.3f}")
    print("-" * 68)
    print(f"{'DELTA(sep-fold)':<12}{s1-f1:>+8.3f}{s3-f3:>+8.3f}")
    print("=" * 68)
    print("NOTE: matched data/steps subset -> absolute top1 < production 0.64; the")
    print("DELTA is the signal. Positive top1 delta => separation recovers the")
    print("folding gradient-dilution (worth a Kaggle-scale run WITH a freeze check).")
    print("Freeze/closed-loop is NOT tested here (needs full-scale training).")
    print("P_fire|launch should be >> P_fire|hold (gate discriminates fire vs hold).")


if __name__ == "__main__":
    main()
