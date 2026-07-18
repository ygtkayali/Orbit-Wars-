"""WHY are Jake's launches invalid candidates? Decompose cand_valid =
viable & clears_floor & (sizes>=1) for the generated-but-invalid matches.

Tells us what 'updating prod_high to cover these' actually requires:
 - floor fail (floor_margin<0)  -> sizing/capture-floor (relax for relays / size like Jake)
 - reach fail (eta > horizon)   -> extend reachability horizon for relay candidates
 - viable fail w/ eta<=horizon  -> intercept geometry (harder)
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


def run(n_games, stage=64):
    mod = load_production_high()
    _orig = mod._config_for
    mod._config_for = lambda pc: _orig(pc).replace(max_sources_per_lane=999)
    cap = {}

    def score_adjust(feats, obs):
        pid_row = None
        cap["src"] = feats["source"].long()
        cap["tgt"] = feats["target"].long()
        cap["valid"] = feats["valid"].clone()
        cap["eta"] = feats["eta"].clone()
        cap["floor_margin"] = feats["floor_margin"].clone()
        cap["horizon"] = float(feats["horizon"])
        return torch.zeros(int(feats["score"].shape[0]), dtype=feats["score"].dtype)

    def select_fn(masked):
        return -1

    cls_reason = {c: defaultdict(int) for c in ("enemy", "neutral", "ally")}
    n_cls = defaultdict(int)

    for path in _game_paths(os.path.join(ROOT, "orbit-wars-episodes-06-12"), limit=n_games):
        runtime = mod.ProducerLiteRuntime(score_adjust=score_adjust, select_fn=select_fn,
                                          stage_targets=stage)
        for rec in episodes.iter_file_records(path, agent_filter={TEACHER},
                                              drop_draws=False, actions_only=True):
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
            # (src_id,tgt_id) -> candidate index
            idx = {}
            for c in range(cap["src"].shape[0]):
                idx.setdefault((int(pid_row[cap["src"][c]]), int(pid_row[cap["tgt"][c]])), c)

            gs = GameState(raw)
            id_to_p = {p.id: p for p in gs.planets}
            H = cap["horizon"]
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
                n_cls[cls] += 1
                c = idx.get((from_id, tgt_id))
                if c is None:
                    cls_reason[cls]["not_generated"] += 1
                    continue
                if bool(cap["valid"][c]):
                    cls_reason[cls]["VALID"] += 1
                    continue
                # invalid: classify
                fm = float(cap["floor_margin"][c])
                eta = float(cap["eta"][c])
                if fm < 0:
                    cls_reason[cls]["floor_fail"] += 1
                elif eta > H:
                    cls_reason[cls]["reach_horizon_fail"] += 1
                else:
                    cls_reason[cls]["viable/other_fail"] += 1

    print(f"\n=== Why Jake's launches are invalid ({n_games} games, "
          f"widen-src + stage={stage}) ===")
    for cls in ("enemy", "neutral", "ally"):
        n = max(1, n_cls[cls])
        print(f"\n{cls} (n={n_cls[cls]}):")
        for reason, k in sorted(cls_reason[cls].items(), key=lambda kv: -kv[1]):
            print(f"  {reason:22} {k:5} ({k/n:5.1%})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--stage", type=int, default=64)
    a = ap.parse_args()
    run(a.games, a.stage)
