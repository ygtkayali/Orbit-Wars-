"""Candidate-level diff between the reference plan_lite_waves and the batched
planner for a single (game, turn, seat=0) state.

Replays BOTH planners from t=0..T (so objective hysteresis / movement cache /
batched lane state match real play), captures each candidate's
(valid, send, eta, score) keyed by (src_slot, tgt_slot) in obs-order, and prints
the rows that differ. Used to close the last V3 decision diffs.

Run:  python -m prod_rl.arena.debug_planner --game 0 --turn 50
"""
from __future__ import annotations

import argparse

import torch

from ..loader import load_production_high
from .engine import BatchedEngine
from .movement_view import BatchedView
from .planner_batch import BatchedPlanner, CONFIG_2P, CONFIG_4P
from .verify_movement import raw_obs_from_state


def ref_candidates(g, T, players):
    """Run the reference runtime for seat 0 to turn T; return dict + planet_ids."""
    mod = load_production_high()
    rt = mod.ProducerLiteRuntime()
    cap = {}

    def hook(d, obs):
        cap["d"] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
        return torch.zeros_like(d["score"])

    for t in range(T + 1):
        raw = raw_obs_from_state(g["states"][t], g["meta"])
        ot = mod.single_obs_to_tensor(raw, player_id=0)
        rt.score_adjust = hook if t == T else None
        with torch.no_grad():
            rt.tensor_action(ot)
    d = cap["d"]
    pids = ot["planets"][..., 0].long()
    rows = {}
    src = d["source"]; tgt = d["target"]; send = d["send"]; eta = d["eta"]
    sc = d["score"]; val = d["valid"]
    for c in range(src.shape[0]):
        key = (int(src[c]), int(tgt[c]))
        rows[key] = (bool(val[c]), float(send[c]), float(eta[c]), float(sc[c]))
    return rows, pids, d


def bat_candidates(g, T, players, cfg):
    seed = g["meta"]["episode_seed"] or g["meta"]["seed"]
    eng = BatchedEngine([seed], players=players)
    planner = BatchedPlanner(players, players=players)
    pid = torch.arange(players)
    game_of = torch.zeros(players, dtype=torch.long)
    cap = {}

    def hook(self, loc):
        sc = loc["score"]
        cap["src"] = loc["cand_src"][0].clone()
        cap["tgt"] = loc["cand_tgt"][0].clone()
        cap["send"] = loc["cand_send"][0].clone()
        cap["eta"] = loc["cand_eta"][0].clone()
        cap["valid"] = loc["cand_valid"][0].clone()
        cap["score"] = sc[0].clone()
        return sc

    for t in range(T + 1):
        view = BatchedView(eng, horizon=cfg["horizon"]).build()
        planner.plan(view, pid, game_of, score_adjust=(hook if t == T else None))
        eng.step([g["moves"][t]])
    rows = {}
    for c in range(cap["src"].shape[0]):
        key = (int(cap["src"][c]), int(cap["tgt"][c]))
        rows[key] = (bool(cap["valid"][c]), float(cap["send"][c]),
                     float(cap["eta"][c]), float(cap["score"][c]))
    return rows, cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="prod_rl/arena/reference.pt")
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--turn", type=int, required=True)
    ap.add_argument("--all", action="store_true", help="print all candidates, not just diffs")
    args = ap.parse_args()
    games = torch.load(args.ref, weights_only=False)["games"]
    g = games[args.game]
    players = g["meta"]["players"]
    cfg = CONFIG_4P if players >= 4 else CONFIG_2P
    T = args.turn

    rref, pids, dref = ref_candidates(g, T, players)
    rbat, capb = bat_candidates(g, T, players, cfg)

    print(f"game {args.game} seed={g['meta']['seed']} {players}p turn {T} seat 0")
    print(f"ref moves: {g['moves'][T][0]}")
    print(f"planet_ids by slot: {pids.tolist()}")
    print(f"ref candidates: {len(rref)}  bat candidates: {len(rbat)}")

    keys = sorted(set(rref) | set(rbat))
    hdr = f"{'(src,tgt)':>10} | {'ref v/send/eta/score':>34} | {'bat v/send/eta/score':>34}"
    print(hdr); print("-" * len(hdr))
    ndiff = 0
    for k in keys:
        a = rref.get(k); b = rbat.get(k)
        diff = (a is None) != (b is None)
        if a and b:
            diff = (a[0] != b[0] or abs(a[1] - b[1]) > 1e-6
                    or (a[0] and b[0] and abs(a[2] - b[2]) > 1e-4)
                    or abs((a[3] if a[3] > -1e29 else -1e30)
                           - (b[3] if b[3] > -1e29 else -1e30)) > 1e-3)
        if not (diff or args.all):
            continue
        ndiff += diff

        def fmt(x):
            if x is None:
                return f"{'--':>34}"
            return f"{int(x[0])}/{x[1]:8.3f}/{x[2]:7.3f}/{x[3]:12.4f}"
        print(f"{str(k):>10} | {fmt(a):>34} | {fmt(b):>34}")
    print(f"\n{ndiff} differing candidate rows")


if __name__ == "__main__":
    main()
