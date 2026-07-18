"""Compact per-planet BC extraction for the ARENA pipeline (Stage-1).

Unlike `bc_extract.py` (which stores full archive features per state, ~44GB at
scale), this stores only what the arena trainer needs to *re-featurize on the
fly*: the game `seed`, player count, the full per-turn move sequence (to step
`BatchedEngine` back to any decision state), and per-(state, seat) per-planet
action labels. Features are computed later on GPU from `BatchedView`.

Label alignment (validated this session, see HANDOFF.md §4 + arena notes):
kaggle records `steps[s+1].action` as the move taken FROM `obs[s]`; stepping
`obs[s]` with `steps[s+1].action` reproduces `obs[s+1]` bit-exact. So the
decision state is `obs[s]` and its label is `steps[s+1].action` (the reference
`bc_extract` pairs `obs[t]` with `action[t]`, an off-by-one — it featurizes the
post-launch state). We use the corrected alignment: `first_hit_planet` geometry
is read from `obs[s]`, the state the launch was actually aimed from.

Per owned planet at `obs[s]`: launch (0/1), target (planet_id the launch first
sweeps, via `invert.first_hit_planet`), amount (fraction bucket = sent/avail).
Targets are stored as planet_ids (stable across obs / arena slot order); the
trainer resolves them to `BatchedView` rows. One shard per game, streamable.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time

import numpy as np
import torch

logging.disable(logging.INFO)   # quiet kaggle_environments import banner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# NOTE: the archived extraction helpers (rl.offline / rl.state) are imported
# LAZILY inside the extraction functions below — they're only needed when BUILDING
# shards from replays (run where archive/ is present). Importing this module just
# for its constants (e.g. AMOUNT_FRACS, used by the per-planet driver) must NOT
# require `rl`: the Kaggle PPO kernel imports AMOUNT_FRACS here but ships no archive/.

# Amount = fraction of the source's available ships (mirror bc_extract).
AMOUNT_FRACS = (0.25, 0.5, 0.75, 1.0)


def _amount_bucket(sent, avail):
    if avail <= 0:
        return len(AMOUNT_FRACS) - 1
    frac = sent / avail
    return int(np.argmin([abs(frac - f) for f in AMOUNT_FRACS]))


def _teacher_launches(gs, action):
    """from_id -> (target_id, sent) for the largest launch per source.

    Same resolution as bc_extract._teacher_launches, but `gs` is built from the
    DECISION state `obs[s]` (the state the launch was aimed from)."""
    from rl.offline import invert                  # lazy: extraction-only (see top note)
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


def extract_game(path, strength, shrink_k=0.0, game_counts=None, agents=None):
    """Return a compact shard dict for one replay, or None to skip.

    shard = {seed, players, moves, examples}. `moves[i]` is the per-player move
    list applied to advance arena state S_i -> S_{i+1} (== steps[i+1].action).
    Each example featurizes at arena `step` = i (state S_i == obs[i]).

    agents: if given (a set of TeamNames), keep a LABEL only for seats played by
    one of those agents — the de-mix curation. The game itself is untouched (every
    seat still replays via `moves`); only the supervised seats are restricted. 2p
    and 4p games are both kept; in a 4p game only the curated seat(s) get labeled."""
    from rl.offline import episodes                # lazy: extraction-only (see top note)
    from rl.state import GameState                 # lazy: extraction-only (see top note)
    if agents is not None:
        # cheap head-read: skip the full 2MB parse if no curated agent is in this game.
        try:
            head = open(path, encoding="utf-8", errors="ignore").read(4000)
        except OSError:
            return None
        if not any(a in head for a in agents):
            return None
    try:
        data = json.load(open(path))
    except (OSError, ValueError):
        return None
    info = data.get("info", {}) or {}
    seed = info.get("seed")
    steps = data.get("steps") or []
    if seed is None or len(steps) < 2:
        return None
    players = len(steps[0])
    names = info.get("TeamNames") or []
    rewards = data.get("rewards") or []
    if not rewards or any(r is None for r in rewards):
        return None  # errored/unfinished game (no valid outcome)
    try:
        meta = episodes.game_meta(data)
    except (TypeError, ValueError, IndexError):
        return None
    if meta["rewards"] and max(meta["rewards"]) <= 0:
        pass  # keep; decisiveness weight already folds outcome
    game_w = float(meta["weight"])

    # moves[i] (i in 0..M-1) advances S_i -> S_{i+1}; it is steps[i+1].action.
    M = len(steps) - 1
    moves = []
    examples = []
    for i in range(M):
        action_per_seat = []
        for p in range(players):
            act = steps[i + 1][p].get("action") or []
            # normalize to list of [from, angle, ships]
            mv = [[int(m[0]), float(m[1]), int(m[2])] for m in act
                  if m and len(m) >= 3]
            action_per_seat.append(mv)
        moves.append(action_per_seat)

        # labels: decision state is obs[i] (== steps[i].observation), per seat
        for p in range(players):
            if agents is not None and (names[p] if p < len(names) else None) not in agents:
                continue                                  # de-mix: only label curated seats
            obs = steps[i][p].get("observation")
            if obs is None:
                continue
            gs = GameState(obs)
            owned = [pid for pid, pl in gs.planet_by_id.items()
                     if pl.owner == gs.player and pid not in gs.comet_planet_ids]
            if not owned:
                continue
            launches = _teacher_launches(gs, action_per_seat[p])
            K = len(owned)
            pids = np.array(owned, dtype=np.int32)
            launch = np.zeros(K, dtype=np.int8)
            target = np.full(K, -1, dtype=np.int32)
            amount = np.full(K, -1, dtype=np.int8)
            row_of = {pid: r for r, pid in enumerate(owned)}
            for from_id, (tgt_id, sent) in launches.items():
                r = row_of.get(from_id)
                if r is None:
                    continue
                launch[r] = 1
                target[r] = tgt_id
                amount[r] = _amount_bucket(sent, max(1, int(gs.planet_by_id[from_id].ships)))
            agent = names[p] if p < len(names) else None
            w = float(strength.get(agent, 1.0)) * game_w
            if shrink_k > 0 and game_counts is not None and agent in game_counts:
                n = game_counts[agent]
                w = float(strength.get(agent, 1.0)) * (n / (n + shrink_k)) * game_w
            examples.append({
                "step": i, "seat": p,
                "planet_ids": pids, "launch": launch,
                "target": target, "amount": amount,
                "weight": w, "agent": agent,
            })
    if not examples:
        return None
    return {"seed": int(seed), "players": int(players),
            "moves": moves, "examples": examples,
            "episode": meta["episode_id"]}


def _load_strength():
    cache = os.path.join(ROOT, "prod_bc", "data", "agent_strength.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    return {}


def main():
    ap = argparse.ArgumentParser(description="Compact arena BC extraction")
    ap.add_argument("--folder", default=os.path.join(ROOT, "orbit-wars-episodes-06-12"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "data", "arena_shards"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-strength", action="store_true")
    ap.add_argument("--shrink-k", type=float, default=0.0,
                    help="games/(games+K) shrinkage on strength weights (0=off)")
    ap.add_argument("--agents", default=None,
                    help="comma-separated TeamNames allowlist: label ONLY seats played "
                         "by these agents (de-mix curation). Games are kept in full; only "
                         "supervised seats are restricted. Default = label every seat.")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    strength = {} if args.no_strength else _load_strength()
    agents = set(a.strip() for a in args.agents.split(",")) if args.agents else None
    if agents:
        print(f"[arena_extract] curating labels to {len(agents)} agents: {sorted(agents)}", flush=True)
    paths = sorted(glob.glob(os.path.join(args.folder, "*.json")))
    if args.limit:
        paths = paths[:args.limit]
    todo = [p for p in paths
            if not os.path.exists(os.path.join(
                args.out, f"{os.path.splitext(os.path.basename(p))[0]}.pt"))]
    print(f"[arena_extract] {len(paths)} games, {len(todo)} remaining, "
          f"strength={len(strength)} agents", flush=True)

    t0 = time.time()
    n_ex = n_launch = done = skipped = 0

    def _emit(path, shard):
        nonlocal n_ex, n_launch, done, skipped
        done += 1
        if shard is None:
            skipped += 1
        else:
            ep = os.path.splitext(os.path.basename(path))[0]
            torch.save(shard, os.path.join(args.out, f"{ep}.pt"))
            n_ex += len(shard["examples"])
            n_launch += sum(int(e["launch"].sum()) for e in shard["examples"])
        if done % 25 == 0:
            print(f"  {done}/{len(todo)} games, {n_ex} states, {n_launch} launch "
                  f"({time.time()-t0:.0f}s)", flush=True)

    if args.workers <= 1:
        for path in todo:
            _emit(path, extract_game(path, strength, args.shrink_k, agents=agents))
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")     # fork deadlocks with torch (memory note)
        with ctx.Pool(args.workers, initializer=_winit, initargs=(strength, agents)) as pool:
            for path, shard in pool.imap_unordered(_wjob, todo):
                _emit(path, shard)
    print(f"[arena_extract] {n_ex} states, {n_launch} launch-labels, "
          f"{skipped} skipped, {time.time()-t0:.0f}s -> {args.out}", flush=True)


_STRENGTH = {}
_AGENTS = None


def _winit(st, agents=None):
    global _STRENGTH, _AGENTS
    _STRENGTH = st
    _AGENTS = agents
    torch.set_num_threads(1)   # workers stay single-threaded (memory note)


def _wjob(path):
    return path, extract_game(path, _STRENGTH, agents=_AGENTS)


if __name__ == "__main__":
    main()
