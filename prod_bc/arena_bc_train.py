"""Train the lean-arena per-planet BC and report in-dist metrics.

The launch decision is FOLDED into the target head: every owned planet is one
categorical over {HOLD} ++ {targets} (HOLD == class 0). No separate launch head,
no pos_weight, no launch threshold — the softmax learns the hold/launch rate
from the data directly (most owned planets HOLD most turns), and the policy is
decoded by SAMPLING this categorical (see arena_bc_harness).

Closed-loop win-rate vs prod_high is a Stage-2 driver job and is run by the user
(benchmark rule); this script only reports the deterministic offline metrics.

Caveat (scale): featurizes the whole subset into RAM. Fine for the 200-game
gate; 25k games must chunk/stream the featurization or move to Kaggle GPU.
"""
from __future__ import annotations

import argparse
import functools
import glob
import hashlib
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from prod_bc.arena_bc_data import featurize_shard, collate, _owned_arrays
from prod_bc.arena_bc_model import ArenaPerPlanetBC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _RecDS(Dataset):
    """Thin list-backed dataset of feature records (DataLoader does the collate)."""
    def __init__(self, recs):
        self.recs = recs

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        return self.recs[i]


def _featurize_paths(paths, horizon):
    recs = []
    for i, p in enumerate(paths):
        recs.extend(featurize_shard(torch.load(p, weights_only=False), horizon))
        if (i + 1) % 25 == 0:
            print(f"    {i+1}/{len(paths)} games, {len(recs)} states", flush=True)
    return recs


def _target_mask(planet_mask, b_idx, src_rows):
    """[L,P] valid-target mask: alive planets, excluding the source row."""
    m = planet_mask[b_idx].clone()                       # [L,P]
    m[torch.arange(len(src_rows), device=m.device), src_rows] = False
    return m


def _owned_combined(model, bt, emb, ctx):
    """Combined {HOLD|target} logits [M,1+P] for every owned planet + the masked
    target logits [M,P] (alive, not self)."""
    o_b, o_src = bt["o_b"], bt["o_src"]
    hold = model.hold_logits_batched(emb, ctx, o_b, o_src)             # [M]
    tl = model.target_logits_batched(emb, ctx, bt["edges"], o_b, o_src)  # [M,P]
    tm = _target_mask(bt["planet_mask"], o_b, o_src)
    tl = tl.masked_fill(~tm, -1e9)
    combined = torch.cat([hold.unsqueeze(1), tl], dim=1)              # [M,1+P]
    return combined, tl


def _metrics_over(model, bt_iter, separated=False):
    """Aggregate eval metrics over an iterator of collated batch dicts. In
    `separated` mode the decision/launch prediction comes from the independent
    gate (fire iff -hold>0, i.e. hold<0) rather than the folded {HOLD|target}
    argmax — so pred_launch_rate is the real separated-gate fire rate (the
    in-dist freeze proxy). target_top1/top3 (argmax over target logits) is
    head-mode-independent and unchanged."""
    model.eval()
    tot = dict(dec_correct=0.0, owned=0.0, pred_launch=0.0, true_launch=0.0,
               fire_tp=0.0, gate_correct=0.0,
               t1=0.0, t3=0.0, t_n=0.0, a_correct=0.0, a_n=0.0)
    with torch.no_grad():
        for bt in bt_iter:
            if not bt["o_b"].numel():
                continue
            emb, ctx = model.encode(bt["planets"], bt["planet_mask"],
                                    bt["fleets"], bt["fleet_mask"], bt["glob"], bt["edges"])
            combined, tl = _owned_combined(model, bt, emb, ctx)
            label = bt["o_label"]
            if separated:
                fire = combined[:, 0] < 0.0                 # sigmoid(-hold) > 0.5 (opportunity-aware if set)
                pred = torch.where(fire, tl.argmax(1) + 1, torch.zeros_like(label))
            else:
                pred = combined.argmax(1)
            tot["dec_correct"] += float((pred == label).sum())
            tot["owned"] += label.numel()
            fire_pred = pred != 0; is_launch = label != 0
            tot["pred_launch"] += float(fire_pred.sum())
            tot["true_launch"] += float(is_launch.sum())
            tot["fire_tp"] += float((fire_pred & is_launch).sum())
            tot["gate_correct"] += float((fire_pred == is_launch).sum())
            launched = label > 0
            if bool(launched.any()):
                tt = (label[launched] - 1)
                tll = tl[launched]
                top3 = tll.topk(min(3, tll.shape[1]), dim=1).indices
                tot["t1"] += float((tll.argmax(1) == tt).sum())
                tot["t3"] += float((top3 == tt.unsqueeze(1)).any(1).sum())
                tot["t_n"] += tt.numel()
                al = model.amount_logits_batched(emb, ctx, bt["edges"], bt["o_b"][launched],
                                                 bt["o_src"][launched], tt)
                tot["a_correct"] += float((al.argmax(1) == bt["o_amt"][launched]).sum())
                tot["a_n"] += tt.numel()
    return {
        "decision_acc": tot["dec_correct"] / max(1.0, tot["owned"]),
        "pred_launch_rate": tot["pred_launch"] / max(1.0, tot["owned"]),
        "true_launch_rate": tot["true_launch"] / max(1.0, tot["owned"]),
        "gate_acc": tot["gate_correct"] / max(1.0, tot["owned"]),
        "fire_recall": tot["fire_tp"] / max(1.0, tot["true_launch"]),
        "fire_prec": tot["fire_tp"] / max(1.0, tot["pred_launch"]),
        "target_top1": tot["t1"] / max(1.0, tot["t_n"]),
        "target_top3": tot["t3"] / max(1.0, tot["t_n"]),
        "amount_acc": tot["a_correct"] / max(1.0, tot["a_n"]),
    }


def evaluate(model, recs, batch_size, device, separated=False):
    return _metrics_over(model, (collate(recs[i:i + batch_size], device)
                                 for i in range(0, len(recs), batch_size)), separated)


def train_step(model, bt, w_t, w_a, hold_w=1.0, focal_gamma=0.0):
    emb, ctx = model.encode(bt["planets"], bt["planet_mask"],
                            bt["fleets"], bt["fleet_mask"], bt["glob"], bt["edges"])
    combined, _ = _owned_combined(model, bt, emb, ctx)
    # Rebalance the folded {HOLD|target} loss toward DECISIONS: scale HOLD rows
    # (label 0) by hold_w<1 so the ~80%-idle no-op class stops dominating the
    # gradient and the boundary tilts toward launching. hold_w=1.0 is the
    # calibration-faithful default (clone the data rate); <1.0 trades in-dist
    # calibration for a more decisive (less freeze-prone) closed-loop policy.
    ow = bt["o_w"]
    if hold_w != 1.0:
        ow = ow * torch.where(bt["o_label"] == 0,
                              ow.new_tensor(hold_w), ow.new_tensor(1.0))
    ce = F.cross_entropy(combined, bt["o_label"], reduction="none")
    # Focal modulation (Lin et al. 2017): down-weight confidently-correct rows by
    # (1-p_true)^gamma so the easy, dominant HOLD class stops drowning out under-fit
    # DECISIONS — the per-example, self-decaying counterpart to the static hold_w
    # multiplier (once HOLD is learned its gradient shrinks automatically). Applied
    # to the {HOLD|target} CE only, not the amount head (computed on launched rows
    # only -> no HOLD imbalance). Composes with hold_w; focal_gamma=0.0 is a no-op.
    if focal_gamma > 0.0:
        pt = torch.exp(-ce).clamp(max=1.0)               # exp(-CE) == p(true class)
        ce = (1.0 - pt) ** focal_gamma * ce
    loss = w_t * (ce * ow).sum() / ow.sum().clamp(min=1.0)
    launched = bt["o_label"] > 0
    if bool(launched.any()):
        tt = bt["o_label"][launched] - 1
        al = model.amount_logits_batched(emb, ctx, bt["edges"], bt["o_b"][launched],
                                         bt["o_src"][launched], tt)
        ce_a = F.cross_entropy(al, bt["o_amt"][launched], reduction="none")
        aw = ow[launched]
        loss = loss + w_a * (ce_a * aw).sum() / aw.sum().clamp(min=1.0)
    return loss


def separated_step(model, bt, w_t, w_a, w_gate, hold_w=1.0):
    """SEPARATED head loss (A/B vs the folded train_step): an INDEPENDENT fire/HOLD
    gate trained as P(fire)=sigmoid(-hold_logit) (BCE, hold_w rebalance on HOLD
    rows) + a PURE target-vs-target CE over the target logits on launch rows only
    (HOLD no longer competes in the target softmax, so the target head's gradient
    is not diluted). Matched-A/B lifts holdout target top1 vs folded; GATED on a
    closed-loop freeze check (the separated gate can be more conservative)."""
    emb, ctx = model.encode(bt["planets"], bt["planet_mask"],
                            bt["fleets"], bt["fleet_mask"], bt["glob"], bt["edges"])
    combined, tl = _owned_combined(model, bt, emb, ctx)   # combined[:,0]=hold (opportunity-aware if set)
    hold = combined[:, 0]
    label = bt["o_label"]
    ow = bt["o_w"]
    gate_w = ow * torch.where(label == 0, ow.new_tensor(hold_w), ow.new_tensor(1.0))
    gate_ce = F.binary_cross_entropy_with_logits(-hold, (label > 0).float(), reduction="none")
    loss = w_gate * (gate_ce * gate_w).sum() / gate_w.sum().clamp(min=1.0)
    launched = label > 0
    if bool(launched.any()):
        tt = label[launched] - 1
        tw = ow[launched]
        ce_t = F.cross_entropy(tl[launched], tt, reduction="none")
        loss = loss + w_t * (ce_t * tw).sum() / tw.sum().clamp(min=1.0)
        al = model.amount_logits_batched(emb, ctx, bt["edges"], bt["o_b"][launched],
                                         bt["o_src"][launched], tt)
        ce_a = F.cross_entropy(al, bt["o_amt"][launched], reduction="none")
        loss = loss + w_a * (ce_a * tw).sum() / tw.sum().clamp(min=1.0)
    return loss


def compute_loss(model, bt, args):
    """Dispatch to the folded (default, production) or separated head loss."""
    if getattr(args, "separated", False):
        return separated_step(model, bt, args.w_target, args.w_amount,
                              args.w_gate, args.hold_weight)
    return train_step(model, bt, args.w_target, args.w_amount,
                      args.hold_weight, args.focal_gamma)


def _prefetch_collate(ds, slices, hold_keep, depth=3):
    """Yield CPU-collated batches, gathering the NEXT batch on a background
    thread so the memmap read/collate overlaps the GPU step. Returns CPU tensors
    (collate device='cpu') — no cross-thread CUDA; the caller moves to device."""
    import queue
    import threading
    q = queue.Queue(maxsize=depth)
    STOP, err = object(), []

    def producer():
        try:
            for sl in slices:
                q.put(ds.collate(sl, hold_keep, "cpu"))
        except Exception as e:           # surface, don't hang the consumer
            err.append(e)
        finally:
            q.put(STOP)

    threading.Thread(target=producer, daemon=True).start()
    while True:
        bt = q.get()
        if bt is STOP:
            break
        yield bt
    if err:
        raise err[0]


def main():
    ap = argparse.ArgumentParser(description="Train lean-arena per-planet BC")
    ap.add_argument("--shards", default=os.path.join(ROOT, "prod_bc", "data", "arena_shards"))
    ap.add_argument("--feat-dir", default=None,
                    help="pre-featurized records from arena_batch_featurize (skips featurize)")
    ap.add_argument("--columnar-dir", nargs="+", default=None,
                    help="columnar memmap store(s) from arena_columnar (fast load, low RAM); "
                         "pass several per-day stores to train on them combined")
    ap.add_argument("--stream", action="store_true",
                    help="feat-dir: reload shards every epoch (low RAM, slow). Default loads all once.")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader collate workers. KEEP 0 for a big in-RAM record list: "
                         ">0 forks workers that copy-on-write the list (CPython refcounts) -> OOM.")
    ap.add_argument("--init-from", default=None,
                    help="warm-start: load model weights from this checkpoint before training "
                         "(continue/fine-tune, e.g. a few epochs at a lower --hold-weight). "
                         "hidden/arch/hm must match the checkpoint.")
    ap.add_argument("--holdout-frac", type=float, default=0.15, help="feat-dir: fraction of games held out")
    ap.add_argument("--max-eval", type=int, default=40000,
                    help="columnar: cap per-epoch holdout eval to this many states (strided "
                         "subset, kept ascending for sequential reads). 0 = full holdout. "
                         "The full 15%% holdout is ~400k states -> minutes/epoch for no metric gain.")
    ap.add_argument("--games", type=int, default=200, help="train games")
    ap.add_argument("--holdout-games", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=None,
                    help="optimizer LR. Default is arch-conditional: 1e-3 for the "
                         "deepset MLP, 3e-4 for attn (the transformer softmax/LayerNorm "
                         "stack overshoots at 1e-3 -> launch-rate oscillation).")
    ap.add_argument("--weight-decay", type=float, default=1e-4,
                    help="AdamW weight decay (reins in the unbounded edge_bias / "
                         "attention projections).")
    ap.add_argument("--grad-clip", type=float, default=1.0,
                    help="max grad norm (clip_grad_norm_); <=0 disables. Stabilizes "
                         "the attn arch where a plain MLP needs no clipping.")
    ap.add_argument("--w-target", type=float, default=1.0)
    ap.add_argument("--w-amount", type=float, default=1.0)
    ap.add_argument("--separated", action="store_true",
                    help="SEPARATED head: train an independent fire/HOLD gate "
                         "(sigmoid(-hold), BCE w/ hold_weight) + a PURE target-vs-"
                         "target CE on launch rows (un-dilutes the target gradient; "
                         "matched-A/B lifts target top1). Default off = folded "
                         "{HOLD|target} (production). GATED on a closed-loop freeze check.")
    ap.add_argument("--w-gate", type=float, default=1.0,
                    help="separated mode: loss weight on the fire/HOLD gate BCE.")
    ap.add_argument("--hold-weight", type=float, default=0.5,
                    help="loss multiplier on HOLD (no-op) rows; <1.0 rebalances "
                         "toward launching so the idle class doesn't drown out "
                         "real decisions (sweep best ~0.5). 1.0 = calibration-faithful")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="focal-loss exponent on the {HOLD|target} CE: down-weights "
                         "confidently-correct (mostly HOLD) rows by (1-p)^gamma, a "
                         "dynamic self-decaying alternative to --hold-weight. 0.0 = off "
                         "(default, prior behavior); try ~1.0-2.0. Composes with --hold-weight.")
    ap.add_argument("--hold-keep", type=float, default=0.3,
                    help="fraction of HOLD rows kept in training (importance-reweighted); "
                         "cuts target-head cost ~2.5x with calibration preserved")
    ap.add_argument("--horizon", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--arch", choices=["deepset", "attn", "relational"], default="deepset",
                    help="board encoder: deepset (mean+max pool), attn (edge-biased "
                         "self-attention), or relational (deepset + edge-conditioned "
                         "message pass, no softmax)")
    ap.add_argument("--n-layers", type=int, default=2, help="attn: transformer layers")
    ap.add_argument("--n-heads", type=int, default=4, help="attn: attention heads")
    ap.add_argument("--hm", type=int, default=64,
                    help="relational: edge-message width. Compute/memory knob "
                         "(the [B,P,P,*] message tensor scales with it).")
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "checkpoints", "arena_bc.pt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)   # physical cores (8 is hyperthreading; memory note)

    t0 = time.time()
    model = ArenaPerPlanetBC(args.hidden, arch=args.arch,
                             n_layers=args.n_layers, n_heads=args.n_heads,
                             hm=args.hm).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(sd)
        print(f"[train] warm-start from {args.init_from} "
              f"(hidden={ck.get('hidden') if isinstance(ck, dict) else '?'})", flush=True)
    lr = args.lr if args.lr is not None else (3e-4 if args.arch == "attn" else 1e-3)
    print(f"[train] arch={args.arch} hidden={args.hidden} "
          f"params={sum(p.numel() for p in model.parameters()):,} "
          f"lr={lr:g} wd={args.weight_decay:g} grad_clip={args.grad_clip:g}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    def _optimize(loss):
        opt.zero_grad()
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

    def _epoch_line(ep, run, nb, m, tl0):
        print(f"  ep{ep} loss {run/max(1,nb):.4f} | decision {m['decision_acc']:.3f} | "
              f"launch_rate pred {m['pred_launch_rate']:.3f}/true {m['true_launch_rate']:.3f} | "
              f"gate acc {m['gate_acc']:.3f} rec {m['fire_recall']:.3f} prec {m['fire_prec']:.3f} | "
              f"target top1 {m['target_top1']:.3f} top3 {m['target_top3']:.3f} | "
              f"amount {m['amount_acc']:.3f} ({time.time()-tl0:.0f}s)", flush=True)

    def _is_hold(game):
        h = int(hashlib.md5(f"{args.seed}:{game}".encode()).hexdigest(), 16) % 1000
        return h < int(args.holdout_frac * 1000)

    def _run_inram(train_recs, holdout):
        """Fast path: features already in RAM. With --num-workers 0 (default for a
        big in-RAM list) collate runs in-process — no fork, no copy-on-write OOM.
        Only precompute the owned-arrays when workers>0 (so forked workers inherit
        them read-only); at 0 workers collate caches them lazily across epochs."""
        if args.num_workers > 0:
            for r in train_recs:
                _owned_arrays(r)
        loader = DataLoader(
            _RecDS(train_recs), batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=(device == "cuda"),
            persistent_workers=(args.num_workers > 0), drop_last=False,
            collate_fn=functools.partial(collate, device="cpu", hold_keep=args.hold_keep))
        for ep in range(args.epochs):
            model.train(); tl0 = time.time(); run = nb = 0.0
            for bt in loader:
                bt = {k: v.to(device, non_blocking=True) for k, v in bt.items()}
                loss = compute_loss(model, bt, args)
                _optimize(loss)
                run += float(loss.detach()); nb += 1
            m = evaluate(model, holdout, args.batch_size, device, args.separated)
            _epoch_line(ep, run, nb, m, tl0)

    if args.columnar_dir:
        # COLUMNAR MEMMAP: lazy-mapped big arrays — loads in seconds, fits any RAM,
        # vectorized batch slicing. The durable scale path.
        from prod_bc.arena_columnar import ColumnarDataset, MultiColumnarDataset
        dirs = args.columnar_dir
        ds = ColumnarDataset(dirs[0]) if len(dirs) == 1 else MultiColumnarDataset(dirs)
        # List exactly which stores were loaded + their state counts, so a silently
        # dropped/missing/stray store is visible up front (don't trust the requested
        # list — _find_col_dirs uses whatever valid arena_col is actually mounted).
        sizes = ds.sizes if hasattr(ds, "sizes") else [ds.n]
        print(f"[train] loaded {len(dirs)} columnar store(s):", flush=True)
        for d, sz in zip(dirs, sizes):
            print(f"    {d}  (n={sz:,})", flush=True)
        train_idx, hold_idx = ds.split(args.holdout_frac, args.seed)
        # Cap the per-epoch eval to a strided subset (kept ASCENDING -> sequential
        # reads). The full ~400k-state holdout costs minutes/epoch for a metric
        # that's just as stable on ~40k. Strided (not head slice) so it spans all
        # stores/games. Fixed across epochs -> comparable.
        eval_idx = hold_idx
        if args.max_eval and len(hold_idx) > args.max_eval:
            eval_idx = hold_idx[:: (len(hold_idx) // args.max_eval + 1)]
        print(f"[train] columnar memmap: {len(dirs)} store(s), {len(train_idx)} train / "
              f"{len(hold_idx)} holdout (eval on {len(eval_idx)}, n={ds.n}, "
              f"max_p={ds.meta['max_p']}), open {time.time()-t0:.0f}s", flush=True)
        rng = np.random.default_rng(args.seed)
        bs = args.batch_size
        # Block-shuffle batches instead of a global row permutation. train_idx is
        # ascending (file order), so each contiguous slice is a SEQUENTIAL memmap
        # read (~bs*16KB for edges). A full rng.permutation scatters 1024 reads
        # across the (>>RAM) edges memmap and thrashes disk; shuffling only the
        # batch ORDER keeps each read sequential while still randomizing the
        # gradient order. (Rows within a batch are file-adjacent -> mildly
        # correlated; fine for BC at this scale. hold_idx is ascending too, so
        # the eval reads below are already sequential.)
        starts = np.arange(0, len(train_idx), bs)
        n_b = len(starts)
        for ep in range(args.epochs):
            model.train(); rng.shuffle(starts); tl0 = time.time(); run = nb = 0.0
            last_log = tl0; t_wait = t_step = 0.0
            # PREFETCH: collate the next batch (CPU memmap gather) on a background
            # thread while the GPU runs the current step. collate~=step (both
            # ~400ms), serial -> ~800ms/b; overlapped -> ~max(collate,step). The
            # producer returns CPU tensors (no cross-thread CUDA); main thread
            # moves to device + steps. While float(loss) waits on CUDA it releases
            # the GIL, so the gather runs concurrently.
            slices = (train_idx[s:s + bs] for s in starts)
            for bi, bt_cpu in enumerate(_prefetch_collate(ds, slices, args.hold_keep)):
                c0 = time.time()
                bt = {k: v.to(device, non_blocking=True) for k, v in bt_cpu.items()}
                s0 = time.time(); t_wait += s0 - c0       # queue-wait + H2D (collate is hidden)
                loss = compute_loss(model, bt, args)
                _optimize(loss)
                run += float(loss.detach()); nb += 1      # float() syncs GPU -> step time is real
                t_step += time.time() - s0
                # early + periodic ETA so the epoch/run cost (and bottleneck) is visible
                now = time.time()
                if bi == 19 or now - last_log > 30:
                    done = bi + 1; rate = (now - tl0) / done   # s/batch (wall)
                    print(f"    ep{ep} {done}/{n_b} | {rate*1000:.0f} ms/b "
                          f"(wait {t_wait/done*1000:.0f} / step {t_step/done*1000:.0f}) | "
                          f"epoch ETA {rate*(n_b-done)/60:.1f} min | "
                          f"run ~{rate*n_b*args.epochs/60:.0f} min ({args.epochs} ep)", flush=True)
                    last_log = now
            # holdout eval: announce (it's un-logged otherwise -> looks frozen) and
            # prefetch its collate too (it's ~holdout_frac of the corpus per epoch).
            print(f"    ep{ep} train done ({time.time()-tl0:.0f}s), evaluating "
                  f"{len(eval_idx)} holdout states...", flush=True)
            hold_slices = (eval_idx[i:i + bs] for i in range(0, len(eval_idx), bs))
            m = _metrics_over(model, ({k: v.to(device, non_blocking=True) for k, v in c.items()}
                                      for c in _prefetch_collate(ds, hold_slices, None)),
                              args.separated)
            _epoch_line(ep, run, nb, m, tl0)
    elif args.feat_dir and args.stream:
        # low-RAM fallback: reload shards each epoch (slow) — only for corpora > RAM.
        paths = sorted(glob.glob(os.path.join(args.feat_dir, "*.pt")))
        holdout = []
        for fp in paths:
            rs = torch.load(fp, weights_only=False)
            holdout.extend(r for r in rs if _is_hold(r.get("game"))); del rs
        print(f"[train] feat-dir STREAM: {len(paths)} shards, {len(holdout)} holdout, "
              f"scan {time.time()-t0:.0f}s", flush=True)
        rng = random.Random(args.seed)
        for ep in range(args.epochs):
            model.train(); shard_order = list(paths); rng.shuffle(shard_order)
            tl0 = time.time(); run = nb = 0.0
            for fp in shard_order:
                rs = torch.load(fp, weights_only=False)
                tr = [r for r in rs if not _is_hold(r.get("game"))]; del rs
                order = torch.randperm(len(tr))
                for i in range(0, len(tr), args.batch_size):
                    bt = collate([tr[j] for j in order[i:i + args.batch_size].tolist()],
                                 device, hold_keep=args.hold_keep)
                    loss = compute_loss(model, bt, args)
                    _optimize(loss)
                    run += float(loss.detach()); nb += 1
                del tr
            m = evaluate(model, holdout, args.batch_size, device, args.separated)
            _epoch_line(ep, run, nb, m, tl0)
    elif args.feat_dir:
        # load ALL features into RAM once -> fast DataLoader epochs (no per-epoch I/O).
        recs = []
        for fp in sorted(glob.glob(os.path.join(args.feat_dir, "*.pt"))):
            recs.extend(torch.load(fp, weights_only=False))
        holdout = [r for r in recs if _is_hold(r.get("game"))]
        train_recs = [r for r in recs if not _is_hold(r.get("game"))]
        print(f"[train] feat-dir in-RAM: {len(train_recs)} train / {len(holdout)} holdout "
              f"states, load {time.time()-t0:.0f}s", flush=True)
        _run_inram(train_recs, holdout)
    else:
        paths = sorted(glob.glob(os.path.join(args.shards, "*.pt")))
        train = _featurize_paths(paths[:args.games], args.horizon)
        holdout = _featurize_paths(paths[args.games:args.games + args.holdout_games], args.horizon)
        print(f"[train] {len(train)} train / {len(holdout)} holdout states, "
              f"featurize {time.time()-t0:.0f}s", flush=True)
        _run_inram(train, holdout)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model.state_dict(), "hidden": args.hidden,
                "arch": args.arch, "n_layers": args.n_layers, "n_heads": args.n_heads,
                "hm": args.hm, "separated": args.separated,
                "horizon": args.horizon, "args": vars(args)}, args.out)
    print(f"[train] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
