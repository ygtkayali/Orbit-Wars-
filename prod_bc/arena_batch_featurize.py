"""Batched featurization of compact shards → streamed feature shards.

The Stage-1 trainer featurized one game at a time (B=1) — the arena's worst case,
dominated by per-op dispatch overhead. This batches B games through one
`BatchedEngine`, steps them in lockstep, builds ONE `BatchedView` per turn, and
featurizes every example-lane (game×seat) at that turn in a single `bc_features`
call. Per-op overhead is amortized ~B× (measured: ~5.3 MB/game working set, linear,
so B≈512 ≈ 2.7 GB — comfortable on the 7.7 GB box).

Strong-seat selection (the "better episodes" policy): an example is kept only if
its seat's agent is genuinely strong — strength ≥ --min-strength AND appears in
≥ --min-games games (the anti-fluke gate; 1-game 100%-winrate flukes rank 1.0 but
have games<5). Surviving examples are reweighted with games/(games+K) shrinkage.

Outputs `data/arena_feat/feat_*.pt` (lists of per-(state,seat) records identical
in shape to arena_bc_data.featurize_shard), streamed so RAM stays bounded.
2-player games only (the BC target is 1v1; mixed-A batches would need grouping).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prod_rl.arena.engine import BatchedEngine
from prod_rl.arena.movement_view import BatchedView
from prod_bc.arena_features import bc_features


def strength_counts(folder):
    """{agent: (strength, games)} with strength = winrate*avg_decisiveness_of_wins.

    Cached; `games` is the anti-fluke gate. Falls back to the strength-only cache
    (games=0) if the full scan is unavailable."""
    cache = os.path.join(ROOT, "prod_bc", "data", "agent_strength_counts.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    from rl.offline.teachers import agent_stats
    st = agent_stats(folder)
    out = {a: (s["winrate"] * s["avg_decisiveness_of_wins"], s["games"]) for a, s in st.items()}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save(out, cache)
    return out


def _lane_record(f, li, ex):
    """Build one training record from featurized lane `li` and its labels."""
    pids_row = f["planet_ids"][li]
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
                src_rows.append(row); tgt_rows.append(tgt); amount.append(int(ex["amount"][k]))
    # Compact to LIVE planets: the batch pads every lane to the batch-max slot
    # count (P~40 incl. comets/dead), and edges [P,P,DE] are 91% of the record.
    # Keeping only alive rows shrinks edges ~P^2 / A^2 (~4x) with no information
    # loss — collate pads variable A and the model masks identically, so full-P
    # eval still matches. src/tgt rows are alive by construction -> remap valid.
    keep = f["planet_mask"][li].cpu().nonzero(as_tuple=True)[0]      # [A]
    remap = torch.full((P,), -1, dtype=torch.long)
    remap[keep] = torch.arange(keep.numel())
    sr = remap[torch.tensor(src_rows, dtype=torch.long)] if src_rows else torch.zeros(0, dtype=torch.long)
    tr = remap[torch.tensor(tgt_rows, dtype=torch.long)] if tgt_rows else torch.zeros(0, dtype=torch.long)
    edges = f["edges"][li].half().cpu()[keep][:, keep]              # [A,A,DE]
    return {
        "planets": f["planets"][li].half().cpu()[keep],
        "planet_mask": f["planet_mask"][li].cpu()[keep],
        "fleets": f["fleets"][li].half().cpu(),
        "fleet_mask": f["fleet_mask"][li].cpu(),
        "glob": f["glob"][li].half().cpu(),
        "edges": edges,
        "owned_mask": owned_mask[keep], "launch": launch[keep],
        "src_rows": sr, "tgt_rows": tr,
        "amount": torch.tensor(amount, dtype=torch.long),
        "weight": float(ex["_w"]),
    }


def featurize_batch(shards, horizon, device):
    """Featurize one batch of (already strength-filtered) shards. Yields records."""
    seeds = [s["seed"] for s in shards]
    players = shards[0]["players"]
    moves = [s["moves"] for s in shards]
    B = len(shards)
    # (turn -> list of (b_local, example)) across the whole batch
    by_turn = defaultdict(list)
    maxM = 0
    for b, s in enumerate(shards):
        maxM = max(maxM, len(s["moves"]))
        for ex in s["examples"]:
            if ex.get("_keep"):
                by_turn[ex["step"]].append((b, ex))
    eng = BatchedEngine(seeds, players=players, device=device)
    recs = []
    for t in range(maxM + 1):
        lanes = by_turn.get(t)
        if lanes:
            view = BatchedView(eng, horizon).build()
            pid = torch.tensor([int(ex["seat"]) for _, ex in lanes], dtype=torch.long, device=eng.device)
            game_of = torch.tensor([b for b, _ in lanes], dtype=torch.long, device=eng.device)
            f = bc_features(view, eng, pid, game_of, horizon)
            for li, (b, ex) in enumerate(lanes):
                rec = _lane_record(f, li, ex)
                rec["game"] = shards[b].get("episode", seeds[b])
                recs.append(rec)
        if t < maxM:
            step_moves = [(moves[b][t] if t < len(moves[b]) else [[] for _ in range(players)])
                          for b in range(B)]
            eng.step(step_moves)
    return recs


def main():
    ap = argparse.ArgumentParser(description="Batched feature extraction")
    ap.add_argument("--shards", default=os.path.join(ROOT, "prod_bc", "data", "arena_shards"))
    ap.add_argument("--folder", default=os.path.join(ROOT, "orbit-wars-episodes-06-12"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "data", "arena_feat"))
    ap.add_argument("--limit", type=int, default=None, help="max games")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--min-strength", type=float, default=0.4)
    ap.add_argument("--min-games", type=int, default=5)
    ap.add_argument("--shrink-k", type=float, default=10.0)
    ap.add_argument("--flush", type=int, default=40000, help="records per feature shard")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() if device == "cuda" else 4)

    sc = strength_counts(args.folder)
    paths = sorted(glob.glob(os.path.join(args.shards, "*.pt")))
    if args.limit:
        paths = paths[:args.limit]

    # load + strong-seat filter; keep 2p AND 4p games that retain >=1 strong seat.
    # Group by player count: a BatchedEngine batch must be uniform-A.
    by_players = {2: [], 4: []}
    kept_ex = total_ex = 0
    for p in paths:
        sh = torch.load(p, weights_only=False)
        if sh["players"] not in by_players:
            continue
        any_keep = False
        for ex in sh["examples"]:
            total_ex += 1
            strv, g = sc.get(ex["agent"], (0.0, 0))
            keep = (strv >= args.min_strength) and (g >= args.min_games)
            ex["_keep"] = keep
            if keep:
                ex["_w"] = float(ex["weight"]) * (g / (g + args.shrink_k))
                kept_ex += 1; any_keep = True
        if any_keep:
            by_players[sh["players"]].append(sh)
    print(f"[batch_feat] {len(by_players[2])} 2p + {len(by_players[4])} 4p games "
          f"(w/ strong seat), kept {kept_ex}/{total_ex} examples, device={device}, "
          f"B={args.batch}", flush=True)

    t0 = time.time()
    buf, shard_i, n_written = [], 0, 0

    def flush(force=False):
        """Write feature shards of at most --flush records each (drains buf in
        flush-sized chunks so shard files stay RAM-friendly for streaming train)."""
        nonlocal buf, shard_i, n_written
        while len(buf) >= args.flush or (force and buf):
            chunk = buf[:args.flush]
            del buf[:args.flush]
            torch.save(chunk, os.path.join(args.out, f"feat_{shard_i:04d}.pt"))
            n_written += len(chunk); shard_i += 1

    for players, games in sorted(by_players.items()):
        for i in range(0, len(games), args.batch):
            batch = games[i:i + args.batch]
            recs = featurize_batch(batch, args.horizon, device)
            buf.extend(recs)
            print(f"  {players}p batch {i//args.batch} ({len(batch)} games) -> {len(recs)} "
                  f"states [{n_written + len(buf)} total, {time.time()-t0:.0f}s]", flush=True)
            flush()
    flush(force=True)
    print(f"[batch_feat] {n_written} states -> {shard_i} shards in {args.out} "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
