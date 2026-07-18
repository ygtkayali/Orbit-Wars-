"""Step-0 consensus diagnostic (read-only).

Question this answers: is there a learnable strong-player CONSENSUS signal hiding
in the agent-tagged BC cache, and in WHICH move-abstraction space is it sharpest?

The BC target head is stuck at ~0.64 top1 because the corpus mixes ~130 players
who pick different targets from the same board (aleatoric mixture entropy). The
proposed fix is to relabel toward what STRONG players AGREE on. That only works if
such agreement exists and is state-conditioned. This script measures exactly that,
WITHOUT training anything, and ranks three candidate abstraction spaces:

  1. edge-knn   : move = k-means cluster of the chosen 5-d edge vector
  2. style      : move = (owner own|enemy|neutral) x eta-bin(3) x capturable(2)
  3. rank       : move = rank of the chosen target by eta among reachable candidates

For each abstraction we report (in nats, over the STRONG cohort):
  H_marg        : entropy of the move alphabet, unconditioned (the mixture ceiling)
  H_cond        : avg entropy of the move distribution among OTHER strong players in
                  similar states (state-kNN over [glob | source-planet], same-agent
                  neighbors excluded -> genuine inter-player consensus)
  gain          : H_marg - H_cond   (the premise: does similar-state sharpen?)
  top1          : avg top-1 mass of the local consensus distribution (decisiveness)
  H_cond_all    : same kNN but neighbors drawn from ALL players (isolates whether the
                  gain is from 'strong' or merely from 'local')

PREMISE PASS if the best abstraction's gain is a meaningful fraction of H_marg.

Read-only: loads prod_bc/data/arena_feat_agent/chunk_*.pt and
prod_bc/data/agent_strength_counts.pt. Touches no model / agent / training file.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "arena_feat_agent")
STRENGTH = os.path.join(HERE, "data", "agent_strength_counts.pt")

# planet feature dims (critic-8 ++): see prod_rl/arena/rewards_batched.critic_features
P_OWN, P_ENEMY, P_NEUTRAL = 0, 1, 2
# edge feature dims: see prod_bc/arena_features._edges
E_ETA, E_DIST, E_REACH, E_NEED, E_CAP = 0, 1, 2, 3, 4


def load_strong(strength_path, min_count, quantile):
    s = torch.load(strength_path, map_location="cpu", weights_only=False)
    scores = np.array([v[0] for v in s.values()])
    counts = np.array([v[1] for v in s.values()])
    elig = scores[counts >= min_count]
    if elig.size == 0:
        elig = scores
    thresh = float(np.quantile(elig, quantile))
    strong = {a for a, (sc, c) in s.items() if c >= min_count and sc >= thresh}
    return strong, thresh, s


def extract(cache_dir, strong, max_decisions, verbose):
    """Stream chunks; emit one row per launched (src,tgt) decision.

    Returns dict of numpy arrays. Memory-light: keeps only compact per-decision
    vectors, frees each chunk after extraction.
    """
    state, edge = [], []
    owner_cat, eta_bin3, cap, rank = [], [], [], []
    is_strong, agent_id, game = [], [], []
    agent_idx = {}
    files = sorted(glob.glob(os.path.join(cache_dir, "chunk_*.pt")))
    if not files:
        sys.exit(f"no chunks under {cache_dir}")
    n = 0
    for fi, f in enumerate(files):
        recs = torch.load(f, map_location="cpu", weights_only=False)
        for r in recs:
            tr = r["tgt_rows"]
            if tr.numel() == 0:
                continue
            ag = r["agent"]
            aid = agent_idx.setdefault(ag, len(agent_idx))
            strong_flag = ag in strong
            g = int(r["game"])
            planets = r["planets"]            # [P,17]
            glb = r["glob"]                   # [14]
            edges = r["edges"]                # [P,P,5]
            src_rows = r["src_rows"].tolist()
            tgt_rows = tr.tolist()
            for s_i, t_i in zip(src_rows, tgt_rows):
                s_i = int(s_i); t_i = int(t_i)
                ev = edges[s_i, t_i]                       # [5]
                # candidate rank: reachable targets from s_i, by eta ascending
                out = edges[s_i]                           # [P,5]
                reach = out[:, E_REACH] > 0.5
                reach[s_i] = False
                if reach.any():
                    etas = out[:, E_ETA].clone()
                    etas[~reach] = 1e9
                    order = torch.argsort(etas)
                    pos = (order == t_i).nonzero()
                    rk = int(pos[0]) if pos.numel() else 7
                else:
                    rk = 0
                tp = planets[t_i]
                if tp[P_OWN] > 0.5:
                    oc = 0
                elif tp[P_ENEMY] > 0.5:
                    oc = 1
                else:
                    oc = 2
                eta = float(ev[E_ETA])
                eb = 0 if eta < 0.34 else (1 if eta < 0.67 else 2)
                state.append(torch.cat([glb, planets[s_i]]).numpy())
                edge.append(ev.numpy())
                owner_cat.append(oc)
                eta_bin3.append(eb)
                cap.append(int(ev[E_CAP] > 0.5))
                rank.append(min(rk, 7))
                is_strong.append(strong_flag)
                agent_id.append(aid)
                game.append(g)
                n += 1
        del recs
        if verbose:
            print(f"  chunk {fi+1}/{len(files)}: {n} decisions so far", flush=True)
        if max_decisions and n >= max_decisions:
            break
    return dict(
        state=np.asarray(state, dtype=np.float32),
        edge=np.asarray(edge, dtype=np.float32),
        owner_cat=np.asarray(owner_cat, dtype=np.int8),
        eta_bin3=np.asarray(eta_bin3, dtype=np.int8),
        cap=np.asarray(cap, dtype=np.int8),
        rank=np.asarray(rank, dtype=np.int8),
        is_strong=np.asarray(is_strong, dtype=bool),
        agent_id=np.asarray(agent_id, dtype=np.int32),
        game=np.asarray(game, dtype=np.int64),
        n_agents=len(agent_idx),
    )


def kmeans(x, k, iters, seed):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        d = ((x[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        a = d.argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = x[m].mean(0)
    return c


def assign_clusters(x, c):
    # batched to bound memory
    out = np.empty(len(x), dtype=np.int32)
    for i in range(0, len(x), 20000):
        xb = x[i:i + 20000]
        d = ((xb[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        out[i:i + 20000] = d.argmin(1)
    return out


def entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def marginal_entropy(codes, alphabet):
    c = np.bincount(codes, minlength=alphabet).astype(np.float64)
    return entropy(c)


def knn_conditional(state_z, codes, alphabet, is_strong, agent_id,
                    pool_mask, query_idx, k, batch, seed):
    """Avg entropy + top1 mass of the move distribution among the k nearest
    POOL neighbors of each query, excluding same-agent neighbors."""
    pool_idx = np.where(pool_mask)[0]
    Xp = state_z[pool_idx]
    Xp_t = torch.from_numpy(Xp)
    pool_codes = codes[pool_idx]
    pool_agent = agent_id[pool_idx]
    Hs, T1s, ncov = [], [], []
    qa = agent_id[query_idx]
    for i in range(0, len(query_idx), batch):
        qb = query_idx[i:i + batch]
        Xq = torch.from_numpy(state_z[qb])
        d = torch.cdist(Xq, Xp_t)                       # [b, P]
        same = torch.from_numpy(
            (pool_agent[None, :] == qa[i:i + batch][:, None]))
        d[same] = float("inf")
        kk = min(k, d.shape[1])
        nn = torch.topk(d, kk, largest=False).indices.numpy()   # [b,k]
        for row in nn:
            nc = pool_codes[row]
            cc = np.bincount(nc, minlength=alphabet).astype(np.float64)
            tot = cc.sum()
            if tot == 0:
                continue
            Hs.append(entropy(cc))
            T1s.append(cc.max() / tot)
            ncov.append(tot)
    return float(np.mean(Hs)), float(np.mean(T1s)), float(np.mean(ncov))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--quantile", type=float, default=0.75)
    ap.add_argument("--max-decisions", type=int, default=0)
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--pool", type=int, default=50000)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--edge-clusters", type=int, default=16)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    strong, thresh, sdict = load_strong(STRENGTH, args.min_count, args.quantile)
    print(f"strong cohort: {len(strong)} agents (score>=%.3f, count>=%d), "
          f"of {len(sdict)} total" % (thresh, args.min_count))

    print("extracting launched decisions (streaming chunks)...")
    D = extract(CACHE, strong, args.max_decisions, verbose=True)
    N = len(D["state"])
    ns = int(D["is_strong"].sum())
    print(f"decisions: {N} total, {ns} strong ({D['n_agents']} agents)")
    if ns < 1000:
        sys.exit("too few strong decisions to estimate consensus")

    # standardize state space for kNN
    st = D["state"]
    mu, sd = st.mean(0), st.std(0) + 1e-6
    state_z = ((st - mu) / sd).astype(np.float32)

    # move alphabets
    strong_mask = D["is_strong"]
    edge = D["edge"]
    sub = rng.choice(np.where(strong_mask)[0],
                     min(20000, strong_mask.sum()), replace=False)
    cents = kmeans(edge[sub], args.edge_clusters, iters=12, seed=args.seed)
    edge_code = assign_clusters(edge, cents)
    style_code = (D["owner_cat"].astype(np.int32) * 6
                  + D["eta_bin3"].astype(np.int32) * 2 + D["cap"].astype(np.int32))
    rank_code = D["rank"].astype(np.int32)

    abstractions = {
        "edge-knn": (edge_code, args.edge_clusters),
        "style":    (style_code, 18),
        "rank":     (rank_code, 8),
    }

    # query set: strong decisions; pools: strong vs all, subsampled to the SAME
    # size so the strong-vs-all comparison is not confounded by pool density.
    strong_idx = np.where(strong_mask)[0]
    all_idx = np.arange(N)
    q = rng.choice(strong_idx, min(args.queries, len(strong_idx)), replace=False)
    pool_size = min(args.pool, len(strong_idx))
    pool_s = np.zeros(N, bool)
    pool_s[rng.choice(strong_idx, pool_size, replace=False)] = True
    pool_a = np.zeros(N, bool)
    pool_a[rng.choice(all_idx, pool_size, replace=False)] = True

    print(f"\nestimating: {len(q)} queries, pool_strong={pool_s.sum()}, "
          f"pool_all={pool_a.sum()}, k={args.k}\n")

    rows = []
    for name, (codes, alpha) in abstractions.items():
        Hm = marginal_entropy(codes[strong_mask], alpha)
        Hc, t1, cov = knn_conditional(state_z, codes, alpha, strong_mask,
                                       D["agent_id"], pool_s, q, args.k,
                                       args.batch, args.seed)
        Ha, _, _ = knn_conditional(state_z, codes, alpha, strong_mask,
                                   D["agent_id"], pool_a, q, args.k,
                                   args.batch, args.seed)
        rows.append((name, alpha, Hm, Hc, Hm - Hc, t1, Ha, Ha - Hc))

    rows.sort(key=lambda r: r[4], reverse=True)
    print("=" * 92)
    print(f"{'abstraction':<11} {'|A|':>4} {'H_marg':>7} {'H_cond':>7} "
          f"{'gain':>7} {'gain%':>6} {'top1':>6} {'H_all':>7} {'strong>':>8}")
    print("-" * 92)
    for name, alpha, Hm, Hc, g, t1, Ha, dstrong in rows:
        print(f"{name:<11} {alpha:>4d} {Hm:>7.3f} {Hc:>7.3f} {g:>7.3f} "
              f"{100*g/Hm:>5.1f}% {t1:>6.3f} {Ha:>7.3f} {dstrong:>+8.3f}")
    print("=" * 92)
    best = rows[0]
    frac = best[4] / best[2]
    verdict = "PASS" if frac >= 0.15 else ("WEAK" if frac >= 0.07 else "FAIL")
    print(f"\nPREMISE: {verdict}  (best='{best[0]}', gain={best[4]:.3f} nats = "
          f"{100*frac:.1f}% of its marginal entropy)")
    print("  gain%   = how much a similar-state lookup sharpens vs the mixture marginal")
    print("  top1    = decisiveness of the local strong-consensus distribution")
    print("  strong> = extra sharpening from restricting to STRONG vs all players "
          "(H_all - H_cond, >0 means 'strong' helps beyond locality)")


if __name__ == "__main__":
    main()
