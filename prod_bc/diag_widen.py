"""How much would widening the candidate target set lift B's coverage?

Measured WITHOUT modifying prod_high: we capture prod_high's actual source/
target sets per turn (it builds candidates as sources x targets), then check
Jake's launches against several *hypothetical* widened target sets. Decomposes
the gain into: nearest-k ally targets (relay hops), all enemy/neutral (drop the
12-nearest proximity shortlist), and widening sources too.

Generation coverage only (does the widened set *contain* the edge); validity is
a separate downstream filter we'd control.
"""
from __future__ import annotations

import math
import os
import sys
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "archive"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from rl.state import GameState                 # noqa: E402
from rl.offline import episodes, invert        # noqa: E402
from prod_bc.build_dataset import _game_paths, TEACHER   # noqa: E402
from prod_rl.loader import load_production_high          # noqa: E402

ALLY_K = 4   # nearest-k allies added as relay targets


def run(n_games):
    mod = load_production_high()
    cap = {}

    def score_adjust(feats, obs):
        cap["src"] = feats["source"].long()
        cap["tgt"] = feats["target"].long()
        return torch.zeros(int(feats["score"].shape[0]), dtype=feats["score"].dtype)

    def select_fn(masked):
        return -1

    # scenario -> class -> [hits, n]
    scen = ("baseline", "+near4_ally", "+near4_ally+all_atk", "+widen_src_too")
    tally = {s: defaultdict(lambda: [0, 0]) for s in scen}
    src_cov = [0, 0]

    for path in _game_paths(os.path.join(ROOT, "orbit-wars-episodes-06-12"), limit=n_games):
        runtime = mod.ProducerLiteRuntime(score_adjust=score_adjust, select_fn=select_fn)
        for rec in episodes.iter_file_records(path, agent_filter={TEACHER},
                                              drop_draws=False, actions_only=False):
            raw, seat = rec["obs"], rec["seat"]
            obs_t = mod.single_obs_to_tensor(raw, player_id=seat)
            if int(obs_t["planets"].shape[0]) == 0:
                continue
            pid_row = obs_t["planets"][..., 0].long()
            cap.clear()
            with torch.no_grad():
                runtime.tensor_action(obs_t)
            if not cap:
                continue
            ph_src = {int(pid_row[s]) for s in cap["src"]}
            ph_tgt = {int(pid_row[t]) for t in cap["tgt"]}

            gs = GameState(raw)
            mine = [p for p in gs.planets
                    if p.owner == gs.player and p.id not in gs.comet_planet_ids]
            all_my = {p.id for p in mine}
            all_atk = {p.id for p in gs.planets
                       if p.owner != gs.player and p.id not in gs.comet_planet_ids}
            id_to_p = {p.id: p for p in gs.planets}

            def near_allies(from_id):
                src = id_to_p.get(from_id)
                if src is None:
                    return set()
                others = sorted((o for o in mine if o.id != from_id),
                                key=lambda o: math.hypot(src.x - o.x, src.y - o.y))
                return {o.id for o in others[:ALLY_K]}

            for mv in rec["action"] or []:
                if not mv or len(mv) < 3:
                    continue
                from_id = int(mv[0])
                src = id_to_p.get(from_id)
                if src is None or src.owner != gs.player:
                    continue
                tgt_id = invert.first_hit_planet(gs, from_id, float(mv[1]), int(mv[2]))
                if tgt_id is None or tgt_id == from_id or tgt_id in gs.comet_planet_ids:
                    continue
                tp = id_to_p.get(tgt_id)
                cls = ("ally" if (tp and tp.owner == gs.player)
                       else "neutral" if (tp and tp.owner == -1) else "enemy")
                src_cov[1] += 1
                src_cov[0] += int(from_id in ph_src)

                na = near_allies(from_id)
                tgt_sets = {
                    "baseline": ph_tgt,
                    "+near4_ally": ph_tgt | na,
                    "+near4_ally+all_atk": ph_tgt | na | all_atk,
                    "+widen_src_too": ph_tgt | na | all_atk,
                }
                for s in scen:
                    src_ok = (from_id in all_my) if s == "+widen_src_too" else (from_id in ph_src)
                    hit = int(src_ok and (tgt_id in tgt_sets[s]))
                    tally[s][cls][0] += hit
                    tally[s][cls][1] += 1
                    tally[s]["all"][0] += hit
                    tally[s]["all"][1] += 1

    print(f"\n=== Widened-candidate generation coverage ({n_games} games, "
          f"ALLY_K={ALLY_K}) ===")
    print(f"source coverage (Jake's from-planet in prod_high's source set): "
          f"{src_cov[0]}/{src_cov[1]} = {src_cov[0]/max(1,src_cov[1]):.1%}")
    print(f"\n{'scenario':24} {'all':>12} {'enemy':>10} {'neutral':>10} {'ally':>10}")
    for s in scen:
        def pct(cls):
            h, n = tally[s][cls]
            return f"{h/n:.1%}" if n else "-"
        print(f"{s:24} {pct('all'):>12} {pct('enemy'):>10} "
              f"{pct('neutral'):>10} {pct('ally'):>10}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=12)
    run(ap.parse_args().games)
