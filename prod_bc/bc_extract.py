"""Per-planet BC extraction: (full-state features, per-planet action labels).

Full-policy BC over the ENGINE's legal moves (not prod_high's screened
candidates), so the relay/consolidation moves Jake makes (63% ally->ally) are
expressible. For each (game, seat, turn) we featurize the board (archive
`featurize`: planets/fleets/glob/edges) and, for every OWNED planet, label what
the player did from it: hold, or launch to a target (any reachable planet —
ally/neutral/enemy) with an amount fraction. The per-planet head decodes each
owned planet independently from the shared board encoding.

Weighting (top-10 guy's "be picky" + "lean on outcomes"): per example,
`agent_strength * game_decisiveness`; weak players floor toward 0. Decision
rebalancing (the no-op fix) is applied in the TRAINER, not here.

One shard per game (`data/bc_shards/<episode>.pt`) so caching is incremental
and training can stream; full-feature storage at 8M-state scale is a later
sharding/subsample problem — validate the pipeline on a subset first.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "archive"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from rl import config, contract                       # noqa: E402
from rl.featurize import featurize                    # noqa: E402
from rl.offline import episodes, invert               # noqa: E402
from rl.state import GameState                        # noqa: E402
from rl.tactical import TacticalView                  # noqa: E402

# Amount = fraction of the source's available ships. Jake full-sends (98% >=1.0)
# so 1.0 dominates relays; captures land on the smaller buckets.
AMOUNT_FRACS = (0.25, 0.5, 0.75, 1.0)
_IS_ME = contract.PLANET_IDX["is_me"]


def _amount_bucket(sent, avail):
    if avail <= 0:
        return len(AMOUNT_FRACS) - 1
    frac = sent / avail
    return int(np.argmin([abs(frac - f) for f in AMOUNT_FRACS]))


def _teacher_launches(gs, action):
    """from_id -> (target_id, sent) for the largest launch per source."""
    best = {}
    for mv in action or []:
        if not mv or len(mv) < 3:
            continue
        from_id, ships = int(mv[0]), int(mv[2])
        src = gs.planet_by_id.get(from_id)
        if src is None or src.owner != gs.player:
            continue
        tgt_id = invert.first_hit_planet(gs, from_id, float(mv[1]), ships)
        if tgt_id is None or tgt_id == from_id or tgt_id in gs.comet_planet_ids:
            continue
        if from_id not in best or ships > best[from_id][1]:
            best[from_id] = (tgt_id, ships)
    return best


def extract_game(path, strength):
    """List of per-turn examples for one replay (all seats)."""
    out = []
    for rec in episodes.iter_file_records(path, agent_filter=None,
                                          drop_draws=True, actions_only=False):
        gs = GameState(rec["obs"])
        view = TacticalView.from_gamestate(gs)
        t = featurize(gs, view)
        P = config.P_MAX
        row_of = {int(pid): r for r, pid in enumerate(t.planet_ids) if pid >= 0}

        owned = (t.planets[:, _IS_ME] > 0.5) & t.planet_mask          # [P] decision points
        launch = np.zeros(P, dtype=np.int8)
        target = np.full(P, -1, dtype=np.int16)
        amount = np.full(P, -1, dtype=np.int8)

        launches = _teacher_launches(gs, rec["action"])
        for from_id, (tgt_id, sent) in launches.items():
            r = row_of.get(from_id)
            tr = row_of.get(tgt_id)
            if r is None or tr is None or not owned[r]:
                continue
            src = gs.planet_by_id[from_id]
            launch[r] = 1
            target[r] = tr
            amount[r] = _amount_bucket(sent, max(1, int(src.ships)))

        w = float(strength.get(rec["agent"], 1.0)) * float(rec["weight"])
        out.append({
            "planets": t.planets.astype(np.float16),
            "planet_mask": t.planet_mask,
            "fleets": t.fleets.astype(np.float16),
            "fleet_mask": t.fleet_mask,
            "glob": t.glob.astype(np.float16),
            "edges": t.edges.astype(np.float16),
            "owned": owned,
            "launch": launch, "target": target, "amount": amount,
            "weight": w, "agent": rec["agent"], "episode": rec["episode_id"],
        })
    return out


def _strength_table(folder, cache_only=False):
    """agent -> winrate*avg_win_decisiveness (the 'be picky' weight)."""
    cache = os.path.join(ROOT, "prod_bc", "data", "agent_strength.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    if cache_only:
        return {}
    from rl.offline.teachers import agent_stats
    st = agent_stats(folder)
    strength = {a: s["winrate"] * s["avg_decisiveness_of_wins"] for a, s in st.items()}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save(strength, cache)
    return strength


_W_STRENGTH = {}


def _winit(strength):
    global _W_STRENGTH
    _W_STRENGTH = strength
    torch.set_num_threads(1)   # workers stay single-threaded (memory note)


def _wjob(path):
    return path, extract_game(path, _W_STRENGTH)


def main():
    ap = argparse.ArgumentParser(description="Per-planet BC extraction")
    ap.add_argument("--folder", default=os.path.join(ROOT, "orbit-wars-episodes-06-12"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "data", "bc_shards"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-strength", action="store_true", help="skip strength scan (weight=decisiveness)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    strength = {} if args.no_strength else _strength_table(args.folder)
    paths = sorted(glob.glob(os.path.join(args.folder, "*.json")))
    if args.limit:
        paths = paths[:args.limit]
    print(f"[extract] {len(paths)} games, strength_table={len(strength)} agents", flush=True)

    todo = [p for p in paths
            if not os.path.exists(os.path.join(
                args.out, f"{os.path.splitext(os.path.basename(p))[0]}.pt"))]
    print(f"[extract] {len(todo)} remaining (rest cached)", flush=True)

    t0 = time.time()
    n_ex = n_launch = done = 0

    def _emit(path, exs):
        nonlocal n_ex, n_launch, done
        done += 1
        if exs:
            ep = os.path.splitext(os.path.basename(path))[0]
            torch.save(exs, os.path.join(args.out, f"{ep}.pt"))
            n_ex += len(exs)
            n_launch += sum(int(e["launch"].sum()) for e in exs)
        if done % 25 == 0:
            print(f"  {done}/{len(todo)} games, {n_ex} states, {n_launch} launch "
                  f"({time.time()-t0:.0f}s)", flush=True)

    if args.workers <= 1:
        for path in todo:
            _emit(path, extract_game(path, strength))
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")   # fork deadlocks with torch (memory note)
        with ctx.Pool(args.workers, initializer=_winit, initargs=(strength,)) as pool:
            for path, exs in pool.imap_unordered(_wjob, todo):
                _emit(path, exs)
    print(f"[extract] {n_ex} states, {n_launch} launch-labels, {time.time()-t0:.0f}s "
          f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
