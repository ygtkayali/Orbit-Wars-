"""Diagnostic: what fraction of Jake's launches does production_high actually
propose as a candidate (valid vs anywhere in the [C] list)?

This is B's true ceiling — the reranker can only imitate launches prod_high
surfaces. The 98% inversion gate was geometric edge-expressibility; this adds
prod_high's candidate pre-screen (budget/floor/roi/reachability).
"""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "archive"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from prod_bc.build_dataset import _game_paths, TEACHER                      # noqa: E402
from prod_rl.loader import load_production_high                             # noqa: E402
from rl.state import GameState                                             # noqa: E402
from rl.offline import invert                                             # noqa: E402


def _classified_pairs(raw_obs, action):
    """Jake's (src_id, tgt_id, owner_class) launches; class in {ally,neutral,enemy}."""
    gs = GameState(raw_obs)
    out = []
    for mv in action or []:
        if not mv or len(mv) < 3:
            continue
        from_id = int(mv[0])
        src = gs.planet_by_id.get(from_id)
        if src is None or src.owner != gs.player:
            continue
        tgt_id = invert.first_hit_planet(gs, from_id, float(mv[1]), int(mv[2]))
        if tgt_id is None or tgt_id == from_id or tgt_id in gs.comet_planet_ids:
            continue
        tp = gs.planet_by_id.get(tgt_id)
        owner = tp.owner if tp is not None else -2
        cls = "ally" if owner == gs.player else ("neutral" if owner == -1 else "enemy")
        out.append((from_id, tgt_id, cls))
    return out


def run(n_games, widen_sources=False, stage=0, full_drain=False, horizon=0):
    mod = load_production_high()
    if full_drain:
        # Test: size candidates as a full evacuation (Jake's 98%-full-send relay)
        # instead of prod_high's conservative safe_drain, which feeds the
        # clears_floor / sizes>=1 validity gate.
        mod.safe_drain = lambda *a, **k: k["source_ships"]
    if widen_sources or horizon:
        # Gate-equivalent: widen the candidate SOURCE set to all owned planets
        # (and optionally the reachability/planning horizon) for the reranker
        # path only (this process). Standalone prod_high is byte-identical.
        _orig_cfg = mod._config_for

        def _wide(pc):
            cfg = _orig_cfg(pc)
            ov = {}
            if widen_sources:
                ov["max_sources_per_lane"] = 999
            if horizon:
                ov["horizon"] = int(horizon)
            return cfg.replace(**ov) if ov else cfg
        mod._config_for = _wide
    from rl.offline import episodes
    from collections import defaultdict
    stats = {"jake_launches": 0, "in_all": 0, "in_valid": 0,
             "launch_turns": 0, "turns": 0, "valid_per_turn": []}
    by_cls = defaultdict(lambda: {"n": 0, "in_all": 0, "in_valid": 0})

    captured = {}

    def score_adjust(feats, obs):
        captured["src"] = feats["source"].long()
        captured["tgt"] = feats["target"].long()
        captured["valid"] = feats["valid"].clone()
        return torch.zeros(int(feats["score"].shape[0]), dtype=feats["score"].dtype)

    def select_fn(masked):
        return -1   # never fire; we only want the captured candidate list

    paths = _game_paths(os.path.join(ROOT, "orbit-wars-episodes-06-12"), limit=n_games)
    for path in paths:
        runtime = mod.ProducerLiteRuntime(score_adjust=score_adjust, select_fn=select_fn,
                                          stage_targets=stage)
        for rec in episodes.iter_file_records(path, agent_filter={TEACHER},
                                              drop_draws=False, actions_only=False):
            raw, seat = rec["obs"], rec["seat"]
            obs_t = mod.single_obs_to_tensor(raw, player_id=seat)
            if int(obs_t["planets"].shape[0]) == 0:
                continue
            pid_row = obs_t["planets"][..., 0].long()
            pairs = _classified_pairs(raw, rec["action"])
            captured.clear()
            with torch.no_grad():
                runtime.tensor_action(obs_t)
            stats["turns"] += 1
            if not captured:
                continue
            src, tgt, valid = captured["src"], captured["tgt"], captured["valid"]
            stats["valid_per_turn"].append(int(valid.sum()))
            all_pairs = {(int(pid_row[src[c]]), int(pid_row[tgt[c]]))
                         for c in range(src.shape[0])}
            valid_pairs = {(int(pid_row[src[c]]), int(pid_row[tgt[c]]))
                           for c in range(src.shape[0]) if bool(valid[c])}
            if pairs:
                stats["launch_turns"] += 1
            for src_id, tgt_id, cls in pairs:
                pr = (src_id, tgt_id)
                stats["jake_launches"] += 1
                stats["in_all"] += int(pr in all_pairs)
                stats["in_valid"] += int(pr in valid_pairs)
                c = by_cls[cls]
                c["n"] += 1
                c["in_all"] += int(pr in all_pairs)
                c["in_valid"] += int(pr in valid_pairs)
    stats["by_cls"] = {k: dict(v) for k, v in by_cls.items()}

    jl = max(1, stats["jake_launches"])
    vpt = stats["valid_per_turn"]
    print(f"\n=== B coverage over {len(paths)} games ===")
    print(f"turns={stats['turns']}  launch_turns={stats['launch_turns']}  "
          f"jake_launches={stats['jake_launches']}")
    print(f"valid candidates/turn: mean={sum(vpt)/max(1,len(vpt)):.1f}  "
          f"max={max(vpt) if vpt else 0}")
    print(f"Jake launch in ANY candidate slot : {stats['in_all']}/{jl} = {stats['in_all']/jl:.1%}")
    print(f"Jake launch in a VALID candidate  : {stats['in_valid']}/{jl} = {stats['in_valid']/jl:.1%}"
          f"   <-- B's imitation ceiling")
    print("\nby target ownership (n, %in-any, %in-valid):")
    for cls in ("enemy", "neutral", "ally"):
        c = stats["by_cls"].get(cls)
        if not c:
            continue
        n = max(1, c["n"])
        print(f"  {cls:8} n={c['n']:5} ({c['n']/jl:5.1%} of launches)  "
              f"any={c['in_all']/n:5.1%}  valid={c['in_valid']/n:5.1%}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--widen-sources", action="store_true")
    ap.add_argument("--stage", type=int, default=0, help="stage_targets (ally relay widening)")
    ap.add_argument("--full-drain", action="store_true", help="size candidates as full evacuation")
    ap.add_argument("--horizon", type=int, default=0, help="override planning/reachability horizon")
    a = ap.parse_args()
    run(a.games, widen_sources=a.widen_sources, stage=a.stage, full_drain=a.full_drain,
        horizon=a.horizon)
