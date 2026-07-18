"""Coordination probe (read-only): do WITHIN-TURN launches coordinate?

The decisive test for the autoregressive-decoder bet. The current model decodes
each owned planet INDEPENDENTLY: the turn's action is the product of per-planet
marginals. If, in the data, the targets planets pick within a single turn are
statistically DEPENDENT (synchronized strikes, or anti-dogpile spreading), then
the independent decoder provably cannot represent it and an autoregressive decoder
(each launch conditioned on the partial plan) has real headroom. If the launches
are ~conditionally independent, autoregressive won't help and we rethink.

Measured over multi-launch turns in prod_bc/data/arena_feat_agent (each record =
one player's turn; src_rows/tgt_rows = that turn's launches; edges reach mask =
each source's legal targets):
  - OBSERVED co-targeting: fraction of within-turn launch pairs that share a target.
  - INDEPENDENCE NULL: same, but each planet picks a target uniformly among its own
    reachable candidates (Monte-Carlo). Observed vs null = the dependence signal.
  - CHOSEN vs RANDOM: is a launch's actual target also hit by another launch this
    turn, vs a random reachable candidate of that source. The gap = coordination.

Read-only: no model/agent/training touched.
"""
import argparse
import glob
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "arena_feat_agent")
E_REACH = 2   # edges[:, :, 2] = reachable flag (see prod_bc/arena_features._edges)


def _pair_cotarget(targets):
    """Fraction of unordered pairs in `targets` that share the same value."""
    L = len(targets)
    if L < 2:
        return None
    same = 0
    for i in range(L):
        for j in range(i + 1, L):
            same += int(targets[i] == targets[j])
    return same / (L * (L - 1) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--null-draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    files = sorted(glob.glob(os.path.join(CACHE, "chunk_*.pt")))[:args.shards]
    if not files:
        raise SystemExit(f"no chunks under {CACHE}")

    n_turns = n_multi = 0
    launches_hist = {}
    obs_ct, null_ct = [], []        # per-turn co-targeting (observed / null mean)
    distinct_ratio = []
    chosen_co, random_co = [], []   # per-launch: target co-hit by another launch?
    n_cands_sum = n_launch_total = 0

    for fi, f in enumerate(files):
        for r in torch.load(f, map_location="cpu", weights_only=False):
            tr = r["tgt_rows"]
            L = int(tr.numel())
            if L == 0:
                continue
            n_turns += 1
            launches_hist[L] = launches_hist.get(L, 0) + 1
            if L < 2:
                continue
            n_multi += 1
            srcs = [int(x) for x in r["src_rows"].tolist()]
            tgts = [int(x) for x in tr.tolist()]
            edges = r["edges"]
            reach = (edges[:, :, E_REACH] > 0.5)        # [P,P]

            # candidate target lists per launching source (reachable, not self)
            cand = []
            for s in srcs:
                c = reach[s].clone(); c[s] = False
                cand.append(c.nonzero(as_tuple=True)[0].tolist())
            n_cands_sum += sum(len(c) for c in cand); n_launch_total += L

            # (2) observed
            o = _pair_cotarget(tgts)
            if o is not None:
                obs_ct.append(o)
                distinct_ratio.append(len(set(tgts)) / L)

            # (3) independence null (each planet uniform over its candidates)
            draws = []
            for _ in range(args.null_draws):
                samp = [int(rng.choice(c)) if c else tgts[k] for k, c in enumerate(cand)]
                v = _pair_cotarget(samp)
                if v is not None:
                    draws.append(v)
            if draws:
                null_ct.append(float(np.mean(draws)))

            # (4) chosen vs random: is target also hit by ANOTHER launch this turn?
            for k in range(L):
                others = set(tgts[:k] + tgts[k + 1:])
                chosen_co.append(int(tgts[k] in others))
                c = cand[k]
                if c:
                    rc = int(rng.choice(c))
                    random_co.append(int(rc in others))
        print(f"  shard {fi+1}/{len(files)}: turns={n_turns} multi={n_multi}", flush=True)

    print("\n" + "=" * 66)
    print(f"turns={n_turns}  multi-launch(>=2)={n_multi} "
          f"({n_multi/max(1,n_turns)*100:.1f}%)  "
          f"mean cands/launch={n_cands_sum/max(1,n_launch_total):.1f}")
    top = sorted(launches_hist.items())[:6]
    print("launches/turn:", {k: v for k, v in top})

    obs = float(np.mean(obs_ct)) if obs_ct else float("nan")
    null = float(np.mean(null_ct)) if null_ct else float("nan")
    dr = float(np.mean(distinct_ratio)) if distinct_ratio else float("nan")
    chc = float(np.mean(chosen_co)) if chosen_co else float("nan")
    rnc = float(np.mean(random_co)) if random_co else float("nan")
    print("-" * 66)
    print(f"[co-targeting]  observed={obs:.4f}   independence-null={null:.4f}   "
          f"ratio obs/null={obs/null if null else float('nan'):.2f}")
    print(f"[distinct-target ratio]  {dr:.3f}  (1.0 = always spread to distinct targets)")
    print(f"[chosen vs random]  chosen target co-hit={chc:.4f}  "
          f"random candidate co-hit={rnc:.4f}  gap={chc-rnc:+.4f}")
    print("=" * 66)

    # verdict
    strong_null_dev = (not np.isnan(obs) and not np.isnan(null) and null > 1e-6
                       and (obs < 0.6 * null or obs > 1.6 * null))
    strong_choice_dev = (not np.isnan(chc) and not np.isnan(rnc)
                         and abs(chc - rnc) > 0.05)
    if strong_null_dev or strong_choice_dev:
        direction = ("AVOID re-targeting (anti-dogpile / spread)"
                     if (obs < null or chc < rnc) else
                     "CONCENTRATE (synchronized strikes)")
        print(f"VERDICT: within-turn COORDINATION EXISTS -> {direction}. The "
              f"independent decoder cannot represent it -> autoregressive decoder "
              f"has headroom -> BUILD.")
    else:
        print("VERDICT: within-turn launches look ~conditionally INDEPENDENT "
              "(observed ~= null, chosen ~= random) -> autoregressive decoder "
              "unlikely to help -> rethink before building.")
    print("  (obs<null or chosen<random => spreading; obs>null or chosen>random => synchronizing)")


if __name__ == "__main__":
    main()
