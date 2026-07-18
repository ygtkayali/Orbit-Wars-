"""Is Jake's ally->ally traffic a nearest-ally relay (short hops) or arbitrary
long sends? Decides how to widen the candidate generator: if hops, ally targets
need only be the nearest-k allies + relay/staging features (not capture feats);
if arbitrary, we need all-ally targets.

Geometry only (GameState + inversion) — no planner, so it's fast.
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "archive"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from rl.state import GameState                 # noqa: E402
from rl.offline import episodes, invert        # noqa: E402
from prod_bc.build_dataset import _game_paths, TEACHER   # noqa: E402


def run(n_games):
    rank_hist = Counter()        # rank of target ally among source's nearest owned planets
    frac_hist = Counter()        # bucketed ships-sent / source-ships
    dist_rel = []                # target distance / max owned-pair distance
    n_ally = n_total = 0

    for path in _game_paths(os.path.join(ROOT, "orbit-wars-episodes-06-12"), limit=n_games):
        for rec in episodes.iter_file_records(path, agent_filter={TEACHER},
                                              drop_draws=False, actions_only=True):
            gs = GameState(rec["obs"])
            mine = [p for p in gs.planets
                    if p.owner == gs.player and p.id not in gs.comet_planet_ids]
            id_to_p = {p.id: p for p in gs.planets}
            max_d = max((math.hypot(a.x - b.x, a.y - b.y)
                         for a in mine for b in mine), default=1.0) or 1.0
            for mv in rec["action"] or []:
                if not mv or len(mv) < 3:
                    continue
                from_id, ships = int(mv[0]), int(mv[2])
                src = id_to_p.get(from_id)
                if src is None or src.owner != gs.player:
                    continue
                tgt_id = invert.first_hit_planet(gs, from_id, float(mv[1]), ships)
                if tgt_id is None or tgt_id == from_id or tgt_id in gs.comet_planet_ids:
                    continue
                n_total += 1
                tgt = id_to_p.get(tgt_id)
                if tgt is None or tgt.owner != gs.player:
                    continue
                n_ally += 1
                # rank target among source's other owned planets by distance
                others = sorted((o for o in mine if o.id != from_id),
                                key=lambda o: math.hypot(src.x - o.x, src.y - o.y))
                rank = next((i for i, o in enumerate(others) if o.id == tgt_id), -1)
                rank_hist[rank if rank < 5 else 5] += 1
                d = math.hypot(src.x - tgt.x, src.y - tgt.y)
                dist_rel.append(d / max_d)
                frac = ships / max(1, src.ships)
                frac_hist[min(int(frac * 4), 4)] += 1   # quarters: 0-25..75-100,>=100%

    print(f"\n=== Jake ally->ally relay analysis ({n_total} launches, "
          f"{n_ally} ally->ally) ===")
    print("target ally rank by distance from source (0 = nearest ally):")
    for r in range(6):
        lbl = f"rank {r}" if r < 5 else "rank >=5"
        n = rank_hist.get(r, 0)
        print(f"  {lbl:9} {n:5} ({n/max(1,n_ally):5.1%})")
    if dist_rel:
        dist_rel.sort()
        print(f"target distance / max-owned-distance: median={dist_rel[len(dist_rel)//2]:.2f} "
              f"mean={sum(dist_rel)/len(dist_rel):.2f}")
    print("ships sent / source ships:")
    labels = ["0-25%", "25-50%", "50-75%", "75-100%", ">=100%"]
    for i, lbl in enumerate(labels):
        n = frac_hist.get(i, 0)
        print(f"  {lbl:8} {n:5} ({n/max(1,n_ally):5.1%})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    run(ap.parse_args().games)
