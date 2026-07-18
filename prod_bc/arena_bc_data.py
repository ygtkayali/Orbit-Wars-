"""Featurize compact arena shards into per-state training records.

Steps `BatchedEngine(seed)` through each game's recorded moves and featurizes the
decision states on the fly (HANDOFF.md §5.1: store compact, featurize later). For
the Stage-1 gate we featurize-and-cache the whole subset in RAM as float16 (~1GB
for 200 games); SCALE must chunk/stream or move to GPU (noted in the trainer).

Each record is one (state, seat) lane with per-owned-planet labels mapped from
recorded planet_ids to live `BatchedView` rows. `collate` pads a minibatch and
flattens its launch points so the model's batched heads score them in one pass.
"""
from __future__ import annotations

import glob
import os
from collections import defaultdict

import torch

from prod_rl.arena.engine import BatchedEngine
from prod_rl.arena.movement_view import BatchedView
from prod_bc.arena_features import bc_features, DP, DF, DG, DE


def featurize_shard(shard, horizon=12, device="cpu"):
    """-> list of per-(state,seat) record dicts (cpu float16 tensors)."""
    seed, players, moves, examples = (shard["seed"], shard["players"],
                                      shard["moves"], shard["examples"])
    by_step = defaultdict(list)
    for ex in examples:
        by_step[ex["step"]].append(ex)
    M = len(moves)
    eng = BatchedEngine([seed], players=players, device=device)
    recs = []
    for s in range(M + 1):
        if s in by_step:
            view = BatchedView(eng, horizon).build()
            seats = [int(ex["seat"]) for ex in by_step[s]]
            pid = torch.tensor(seats, dtype=torch.long, device=eng.device)
            game_of = torch.zeros(len(seats), dtype=torch.long, device=eng.device)
            f = bc_features(view, eng, pid, game_of, horizon)
            for li, ex in enumerate(by_step[s]):
                pids_row = f["planet_ids"][li]                       # [P]
                id2row = {int(p): r for r, p in enumerate(pids_row.tolist()) if p >= 0}
                P = pids_row.shape[0]
                owned_mask = torch.zeros(P, dtype=torch.bool)
                launch = torch.zeros(P, dtype=torch.float32)
                src_rows, tgt_rows, amount = [], [], []
                for k in range(len(ex["planet_ids"])):
                    row = id2row.get(int(ex["planet_ids"][k]))
                    if row is None:
                        continue
                    owned_mask[row] = True
                    if int(ex["launch"][k]) == 1:
                        launch[row] = 1.0
                        tgt = id2row.get(int(ex["target"][k]))
                        if tgt is not None and int(ex["amount"][k]) >= 0:
                            src_rows.append(row); tgt_rows.append(tgt)
                            amount.append(int(ex["amount"][k]))
                recs.append({
                    "planets": f["planets"][li].half().cpu(),
                    "planet_mask": f["planet_mask"][li].cpu(),
                    "fleets": f["fleets"][li].half().cpu(),
                    "fleet_mask": f["fleet_mask"][li].cpu(),
                    "glob": f["glob"][li].half().cpu(),
                    "edges": f["edges"][li].half().cpu(),
                    "owned_mask": owned_mask, "launch": launch,
                    "src_rows": torch.tensor(src_rows, dtype=torch.long),
                    "tgt_rows": torch.tensor(tgt_rows, dtype=torch.long),
                    "amount": torch.tensor(amount, dtype=torch.long),
                    "weight": float(ex["weight"]),
                })
        if s < M:
            eng.step([moves[s]])
    return recs


def build_dataset(shard_dir, limit=None, horizon=12, verbose=True):
    paths = sorted(glob.glob(os.path.join(shard_dir, "*.pt")))
    if limit:
        paths = paths[:limit]
    recs = []
    for i, p in enumerate(paths):
        shard = torch.load(p, weights_only=False)
        recs.extend(featurize_shard(shard, horizon))
        if verbose and (i + 1) % 25 == 0:
            print(f"  featurized {i+1}/{len(paths)} games, {len(recs)} states", flush=True)
    return recs


def _owned_arrays(r):
    """(o_src, o_label, o_amt) for one record (label 0=HOLD else 1+target_row;
    amt -1 unless launched). Vectorized + cached on the record so the shuffle
    loop doesn't rebuild it every epoch."""
    cached = r.get("_owned")
    if cached is not None:
        return cached
    P = r["planets"].shape[0]
    label = torch.zeros(P, dtype=torch.long)
    amt = torch.full((P,), -1, dtype=torch.long)
    sr, tr, am = r["src_rows"], r["tgt_rows"], r["amount"]
    if sr.numel():
        label[sr] = 1 + tr
        amt[sr] = am
    o_src = r["owned_mask"].nonzero(as_tuple=True)[0]
    r["_owned"] = (o_src, label[o_src], amt[o_src])
    return r["_owned"]


def collate(batch, device="cpu", hold_keep=None):
    """Pad a minibatch + flatten owned planets (folded categorical). Batched tensors.

    `hold_keep` (train only): keep all launches but only this fraction of HOLD
    rows, reweighting kept holds by 1/hold_keep so the expected (weighted) loss —
    and thus the learned HOLD rate — is unchanged. HOLDs are ~64% of owned rows;
    subsampling them cuts the target-head cost without biasing calibration. Pass
    None (default) to keep every owned row (evaluation)."""
    B = len(batch)
    Pmax = max(r["planets"].shape[0] for r in batch)
    Fmax = max(r["fleets"].shape[0] for r in batch)
    Fmax = max(Fmax, 1)
    planets = torch.zeros(B, Pmax, DP)
    planet_mask = torch.zeros(B, Pmax, dtype=torch.bool)
    fleets = torch.zeros(B, Fmax, DF)
    fleet_mask = torch.zeros(B, Fmax, dtype=torch.bool)
    glob = torch.zeros(B, DG)
    edges = torch.zeros(B, Pmax, Pmax, DE)
    owned_mask = torch.zeros(B, Pmax, dtype=torch.bool)
    launch = torch.zeros(B, Pmax)
    weight = torch.zeros(B)
    o_b, o_src, o_label, o_amt, o_w = [], [], [], [], []
    for b, r in enumerate(batch):
        P = r["planets"].shape[0]; F = r["fleets"].shape[0]
        planets[b, :P] = r["planets"].float()
        planet_mask[b, :P] = r["planet_mask"]
        fleets[b, :F] = r["fleets"].float()
        fleet_mask[b, :F] = r["fleet_mask"]
        glob[b] = r["glob"].float()
        edges[b, :P, :P] = r["edges"].float()
        owned_mask[b, :P] = r["owned_mask"]
        launch[b, :P] = r["launch"]
        weight[b] = r["weight"]
        src, lab, amt = _owned_arrays(r)               # cached on the record
        o_src.append(src); o_label.append(lab); o_amt.append(amt)
        o_b.append(torch.full((src.shape[0],), b, dtype=torch.long))
        o_w.append(torch.full((src.shape[0],), float(r["weight"])))
    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0, dtype=torch.long)
    o_b, o_src, o_label, o_amt = cat(o_b), cat(o_src), cat(o_label), cat(o_amt)
    o_w = torch.cat(o_w) if o_w else torch.zeros(0)
    if hold_keep is not None and hold_keep < 1.0 and o_label.numel():
        holds = o_label == 0
        keep_mask = (~holds) | (torch.rand(o_label.shape[0]) < hold_keep)
        o_w = o_w.clone()
        o_w[holds & keep_mask] /= hold_keep            # importance reweight kept holds
        o_b, o_src, o_label, o_amt, o_w = (o_b[keep_mask], o_src[keep_mask],
                                           o_label[keep_mask], o_amt[keep_mask], o_w[keep_mask])
    out = {
        "planets": planets, "planet_mask": planet_mask, "fleets": fleets,
        "fleet_mask": fleet_mask, "glob": glob, "edges": edges,
        "owned_mask": owned_mask, "launch": launch, "weight": weight,
        # folded owned-planet categorical (label 0=HOLD else 1+target_row)
        "o_b": o_b, "o_src": o_src, "o_label": o_label, "o_amt": o_amt, "o_w": o_w,
    }
    if device != "cpu":
        out = {k: v.to(device) for k, v in out.items()}
    return out
