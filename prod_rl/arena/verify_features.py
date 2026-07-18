"""V4.1 gate: batched featurizer == single-game features.py on recorded states.

The arena-trained policy deploys through production_high's score_adjust hook,
which featurizes with prod_rl.features.candidate_features. So the batched
featurizer must reproduce it. For sampled (game, turn, seat=0) states (fresh
movement on both sides, stage_targets matched), compare the [C, F] matrices
aligned by (source, target) candidate key.

Run:  python -m prod_rl.arena.verify_features
"""
from __future__ import annotations

import argparse
import contextlib

import torch

from ..constants import STAGE_TARGETS
from prod_rl.archive.residual.features import candidate_features
from ..loader import load_production_high
from .engine import BatchedEngine
from .features_batched import candidate_features_batched
from .movement_view import BatchedView
from .planner_batch import BatchedPlanner, CONFIG_2P, CONFIG_4P
from .verify_movement import raw_obs_from_state


@contextlib.contextmanager
def _fresh(mod):
    from orbit_lite.movement import PlanetMovement
    orig = mod.ensure_planet_movement
    mod.ensure_planet_movement = (
        lambda *, obs_tensors, expected_cfg, cached_movement:
        PlanetMovement.from_obs_tensors(obs_tensors, config=expected_cfg))
    try:
        yield
    finally:
        mod.ensure_planet_movement = orig


def single_feats(g, T, players, stage):
    mod = load_production_high()
    rt = mod.ProducerLiteRuntime(stage_targets=stage)
    cap = {}

    def hook(feats, obs):
        F = candidate_features(feats, obs)
        cap["F"] = F.clone()
        cap["src"] = feats["source"].clone()
        cap["tgt"] = feats["target"].clone()
        cap["valid"] = feats["valid"].clone()
        return torch.zeros_like(feats["score"])

    with _fresh(mod):
        for t in range(T + 1):
            raw = raw_obs_from_state(g["states"][t], g["meta"])
            ot = mod.single_obs_to_tensor(raw, player_id=0)
            rt.score_adjust = hook if t == T else None
            with torch.no_grad():
                rt.tensor_action(ot)
    return cap


def batch_feats(g, T, players, cfg, stage):
    seed = g["meta"]["episode_seed"] or g["meta"]["seed"]
    eng = BatchedEngine([seed], players=players)
    pl = BatchedPlanner(players, players=players, stage_targets=stage)
    pid = torch.arange(players); go = torch.zeros(players, dtype=torch.long)
    cap = {}

    def hook(self, loc):
        cap["F"] = candidate_features_batched(self, loc)[0].clone()
        cap["src"] = loc["cand_src"][0].clone()
        cap["tgt"] = loc["cand_tgt"][0].clone()
        cap["valid"] = loc["cand_valid"][0].clone()
        return loc["score"]

    for t in range(T + 1):
        v = BatchedView(eng, horizon=cfg["horizon"]).build()
        pl.plan(v, pid, go, score_adjust=(hook if t == T else None))
        eng.step([g["moves"][t]])
    return cap


def compare(a, b):
    def to_map(cap):
        m = {}
        for c in range(cap["src"].shape[0]):
            if bool(cap["valid"][c]):
                m[(int(cap["src"][c]), int(cap["tgt"][c]))] = cap["F"][c]
        return m
    ma, mb = to_map(a), to_map(b)
    common = set(ma) & set(mb)
    only = (set(ma) ^ set(mb))
    if not common:
        return None, len(only), 0
    diffs = torch.stack([(ma[k] - mb[k]).abs() for k in common])  # [n, F]
    return diffs.max(dim=0).values, len(only), len(common)   # [F]


# Columns 0 (scripted flow score) and 5 (exposure) are PLANNER VALUES the
# featurizer passes through unchanged; they inherit the f32 flow-recurrence /
# exposure argmin-ceil knife-edges characterized in V3_NOTES (same root as the
# 8 residual decision diffs). The featurizer's own transform (gathers, logn,
# arrival indexing) must be exact on every other column.
INHERITED_COLS = {0, 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="prod_rl/arena/reference.pt")
    ap.add_argument("--stage", type=int, default=STAGE_TARGETS)
    ap.add_argument("--cases", default="0:40,0:120,1:60,2:200,3:90,30:50,31:100,38:80")
    args = ap.parse_args()
    games = torch.load(args.ref, weights_only=False)["games"]
    from .features_batched import FEATURE_DIM
    per_col = torch.zeros(FEATURE_DIM)
    tot_only = 0; tot_common = 0
    for case in args.cases.split(","):
        gi, T = map(int, case.split(":"))
        g = games[gi]; players = g["meta"]["players"]
        if T >= len(g["moves"]):
            continue
        cfg = CONFIG_4P if players >= 4 else CONFIG_2P
        a = single_feats(g, T, players, args.stage)
        b = batch_feats(g, T, players, cfg, args.stage)
        col, only, common = compare(a, b)
        if col is not None:
            per_col = torch.maximum(per_col, col)
        tot_only += only; tot_common += common
        md = float(col.max()) if col is not None else 0.0
        print(f"game {gi} t{T} {players}p: feat maxdiff {md:.2e}, "
              f"{common} aligned, {only} unmatched", flush=True)
    transform = max(float(v) for i, v in enumerate(per_col.tolist())
                    if i not in INHERITED_COLS)
    inherited = max(float(per_col[i]) for i in INHERITED_COLS)
    ok = tot_only == 0 and transform < 1e-4 and inherited < 1.0
    print(f"\nV4.1 FEATURE GATE over {tot_common} candidates, {tot_only} unmatched:")
    print(f"  transform columns (must be exact): max |diff| {transform:.2e}")
    print(f"  inherited cols {sorted(INHERITED_COLS)} (score/exposure f32 "
          f"knife-edges): max |diff| {inherited:.2e}")
    print(f"  -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
