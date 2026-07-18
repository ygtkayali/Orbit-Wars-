"""Step-1a headroom gate (read-only).

Before investing in soft-target BC, check whether a STATE-LOCAL CONSENSUS
predictor — which never sees the label — places the held-out recorded target in
its top-1/top-3 more than the current BC model already does (~0.88 top3). If the
consensus signal can't beat the model, there's no headroom and we stop.

The consensus predictor ranks the SAME candidate universe as the model (alive
planets excluding the source, per _target_mask), scoring each candidate purely by
state-local action density (lambda=0 — no peeking at the recorded move). With
--with-model it also runs prod_bc/checkpoints/arena_bc_final_boss.pt over the same
held-out launched decisions for an apples-to-apples bar.

CAVEAT: the agent-tagged cache is a smaller/different game set than final_boss
trained on, so --with-model may include train-leakage that INFLATES the model bar.
That only makes a consensus win more conservative (harder to achieve).

Read-only: no change to any model / agent / training file.
"""
import argparse
import glob
import os

import numpy as np
import torch

from prod_bc.consensus_labels import ConsensusIndex, E_REACH  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "data", "arena_feat_agent")
CKPT = os.path.join(HERE, "checkpoints", "arena_bc_final_boss.pt")


def is_held(game, frac):
    # deterministic, game-disjoint split (no need to enumerate all games first)
    return ((int(game) * 2654435761) % 1000) < int(frac * 1000)


def load_split(cache_dir, frac, held_cap, verbose):
    """Stream chunks once. Pool games -> compact arrays for the kNN index.
    Held games -> full records (capped) for candidate ranking + model eval."""
    p_state, p_edge, p_game, p_agent = [], [], [], []
    held = []
    agent_idx = {}
    files = sorted(glob.glob(os.path.join(cache_dir, "chunk_*.pt")))
    for fi, f in enumerate(files):
        for r in torch.load(f, map_location="cpu", weights_only=False):
            if r["tgt_rows"].numel() == 0:
                continue
            g = int(r["game"])
            if is_held(g, frac):
                if len(held) < held_cap:
                    held.append(r)
                continue
            aid = agent_idx.setdefault(r["agent"], len(agent_idx))
            glb, planets, edges = r["glob"], r["planets"], r["edges"]
            for s_i, t_i in zip(r["src_rows"].tolist(), r["tgt_rows"].tolist()):
                p_state.append(torch.cat([glb, planets[int(s_i)]]).numpy())
                p_edge.append(edges[int(s_i), int(t_i)].numpy())
                p_game.append(g)
                p_agent.append(aid)
        if verbose:
            print(f"  chunk {fi+1}/{len(files)}: pool={len(p_state)} held={len(held)}", flush=True)
    pool = dict(state=np.asarray(p_state, np.float32), edge=np.asarray(p_edge, np.float32),
                game=np.asarray(p_game, np.int64), agent=np.asarray(p_agent, np.int64))
    return pool, held


def knn_gate(pool, held, k, sigma, max_pool, seed, verbose):
    rng = np.random.default_rng(seed)
    if len(pool["state"]) > max_pool:
        sel = rng.choice(len(pool["state"]), max_pool, replace=False)
        pool = {kk: vv[sel] for kk, vv in pool.items()}
    # large negative game/agent for held queries -> never excludes a real pool row
    idx = ConsensusIndex(pool["state"], pool["edge"], pool["game"], pool["agent"])

    # flatten held launched decisions into queries
    q_state, q_game, q_agent = [], [], []
    q_cand_edges, q_cand_rows, q_tgt = [], [], []
    for r in held:
        g = int(r["game"])
        pmask = r["planet_mask"].bool()
        planets, edges, glb = r["planets"], r["edges"], r["glob"]
        for s_i, t_i in zip(r["src_rows"].tolist(), r["tgt_rows"].tolist()):
            s_i, t_i = int(s_i), int(t_i)
            cand = pmask.clone()
            cand[s_i] = False                                   # exclude source
            rows = cand.nonzero(as_tuple=True)[0]
            if t_i not in rows.tolist():
                continue
            q_state.append(torch.cat([glb, planets[s_i]]).numpy())
            q_game.append(g)
            q_agent.append(-1)                                  # held agents not in pool index
            q_cand_edges.append(edges[s_i, rows])               # [C,5]
            q_cand_rows.append(rows)
            q_tgt.append(t_i)
    q_state = np.asarray(q_state, np.float32)
    q_game = np.asarray(q_game, np.int64)
    q_agent = np.asarray(q_agent, np.int64)
    if verbose:
        print(f"  held queries: {len(q_state)}; finding {k}-NN over pool={len(idx.state_z)}", flush=True)

    nbr = idx.neighbors(q_state, q_game, q_agent, k)
    t1 = t3 = 0
    for i in range(len(q_state)):
        cons = idx.consensus(nbr[i], q_cand_edges[i], sigma)    # [C]
        order = torch.argsort(cons, descending=True)
        ranked = q_cand_rows[i][order].tolist()
        tgt = q_tgt[i]
        t1 += int(ranked[0] == tgt)
        t3 += int(tgt in ranked[:3])
    n = len(q_state)
    return t1 / max(1, n), t3 / max(1, n), n


def model_bar(held, batch, verbose):
    from prod_bc.arena_bc_data import collate
    from prod_bc.arena_bc_model import ArenaPerPlanetBC
    from prod_bc.arena_bc_train import _target_mask
    ck = torch.load(CKPT, weights_only=False, map_location="cpu")
    model = ArenaPerPlanetBC(ck.get("hidden", 128), arch=ck.get("arch", "deepset"),
                             n_layers=ck.get("n_layers", 2), n_heads=ck.get("n_heads", 4),
                             hm=ck.get("hm", 64))
    model.load_state_dict(ck["model"]); model.eval()
    if verbose:
        print(f"  model: arch={ck.get('arch')} hidden={ck.get('hidden')}", flush=True)
    t1 = t3 = n = 0
    with torch.no_grad():
        for i in range(0, len(held), batch):
            bt = collate(held[i:i + batch], "cpu")
            launched = bt["o_label"] > 0
            if not bool(launched.any()):
                continue
            b_idx = bt["o_b"][launched]; src = bt["o_src"][launched]
            tgt = bt["o_label"][launched] - 1
            emb, ctx = model.encode(bt["planets"], bt["planet_mask"], bt["fleets"],
                                    bt["fleet_mask"], bt["glob"], bt["edges"])
            tl = model.target_logits_batched(emb, ctx, bt["edges"], b_idx, src)
            tl = tl.masked_fill(~_target_mask(bt["planet_mask"], b_idx, src), -1e9)
            top3 = tl.topk(min(3, tl.shape[1]), dim=1).indices
            t1 += int((tl.argmax(1) == tgt).sum())
            t3 += int((top3 == tgt.unsqueeze(1)).any(1).sum())
            n += tgt.numel()
    return t1 / max(1, n), t3 / max(1, n), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--held-cap", type=int, default=6000)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--max-pool", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-model", action="store_true")
    ap.add_argument("--model-ref", type=float, default=0.88,
                    help="published model top3 to compare against if --with-model is off")
    args = ap.parse_args()

    print("loading game-disjoint split (streaming chunks)...")
    pool, held = load_split(CACHE, args.holdout_frac, args.held_cap, verbose=True)
    print(f"pool decisions={len(pool['state'])}, held records={len(held)}")

    print("\nstate-local consensus gate (lambda=0, no label peeking)...")
    c1, c3, n = knn_gate(pool, held, args.k, args.sigma, args.max_pool, args.seed, verbose=True)

    if args.with_model:
        print("\nmodel bar on the SAME held set...")
        m1, m3, mn = model_bar(held, batch=256, verbose=True)
        bar3, bar_src = m3, f"model top3 {m3:.3f} (N={mn})"
    else:
        m1 = m3 = None
        bar3, bar_src = args.model_ref, f"published ref {args.model_ref:.3f}"

    print("\n" + "=" * 64)
    print(f"consensus   top1 {c1:.3f}  top3 {c3:.3f}  (N={n})")
    if m3 is not None:
        print(f"model       top1 {m1:.3f}  top3 {m3:.3f}  (N={mn})")
    print("=" * 64)
    delta = c3 - bar3
    verdict = "PASS" if delta >= 0.03 else ("MARGINAL" if delta >= 0.0 else "FAIL")
    print(f"HEADROOM: {verdict}  (consensus top3 {c3:.3f} vs {bar_src}, "
          f"delta={delta:+.3f})")
    print("  PASS => state-local consensus carries target info the model misses; "
          "build the soft-target relabel.")
    print("  FAIL => model already matches/beats a pure state-local predictor; "
          "little headroom from this signal.")
    if args.with_model:
        print("  NOTE: model bar may include train-leakage (agent cache != "
              "final_boss train set) -> a consensus win here is conservative.")


if __name__ == "__main__":
    main()
