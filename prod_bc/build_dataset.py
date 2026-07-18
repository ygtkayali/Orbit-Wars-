"""Build the supervised imitation dataset: Jake Will's turns as prod_rl-style
TurnRecords over production_high's candidate list.

Per Jake turn we drive ``ProducerLiteRuntime`` (the real planner) on Jake's
logged observation, capture production_high's per-candidate features + base
scores + the per-iteration validity masks, and *teacher-force* the greedy
``select_fn`` along Jake's launches: each iteration we pick the still-valid
candidate whose (source planet, target planet) matches one of Jake's inverted
launches, recording that pick as the supervised label; when none of Jake's
remaining launches is selectable we record STOP. The result per turn is exactly
a ``prod_rl.driver.TurnRecord`` whose ``actions`` are Jake's choices, so the
trainer can reuse ``driver.turn_stats`` verbatim.

Each turn carries its game's decisiveness weight (archive ``decisiveness``).

Run:
    python -m prod_bc.build_dataset --limit 30 --out prod_bc/data/jake_stage0.pt
    python -m prod_bc.build_dataset --workers 4 --out prod_bc/data/jake_full.pt
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "archive") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "archive"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# archive replay primitives (validated by the inversion hit-rate gate)
from rl.offline import episodes, invert          # noqa: E402
from rl.state import GameState                    # noqa: E402

# prod_rl candidate featurizer + record type (imported, never modified)
from prod_rl.features import candidate_features, FEATURE_DIM   # noqa: E402
from prod_rl.driver import TurnRecord                          # noqa: E402

TEACHER = "Jake Will"
STOP = -1   # select_fn stop sentinel; recorded as action == C downstream


def _jake_launch_pairs(raw_obs, action, seat):
    """Set of (source_id, target_id) planet pairs Jake fired this turn.

    Target recovered by forward-sim inversion (same predictor the engine uses);
    drops sun/out-of-bounds/self/comet hits — the unreachable-edge residue of
    the 98% inversion gate."""
    gs = GameState(raw_obs)
    pairs = set()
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
        pairs.add((from_id, tgt_id))
    return pairs


class _Extractor:
    """Hook pair for one runtime: capture candidates + teacher-force Jake."""

    def __init__(self):
        self.planet_ids = None      # [P] row -> planet id, set per turn
        self.remaining = set()      # Jake's unconsumed (src_id, tgt_id) pairs
        self.rec = None
        self.src_slot = None
        self.tgt_slot = None

    def begin_turn(self, planet_ids, jake_pairs):
        self.planet_ids = planet_ids
        self.remaining = set(jake_pairs)
        self.rec = None

    def score_adjust(self, feats, obs):
        C = int(feats["score"].shape[0])
        self.src_slot = feats["source"].long()
        self.tgt_slot = feats["target"].long()
        self.rec = TurnRecord(
            turn=0,
            features=candidate_features(feats, obs).detach(),
            base_score=feats["score"].detach().clone(),
        )
        return torch.zeros(C, dtype=feats["score"].dtype, device=feats["score"].device)

    def select_fn(self, masked):
        rec = self.rec
        C = int(masked.shape[0])
        mask = torch.isfinite(masked)
        if not bool(mask.any()):
            return STOP   # forced stop: no choice existed -> nothing to learn
        choice = C        # STOP unless a remaining Jake launch is selectable
        if self.remaining:
            pid = self.planet_ids
            for c in mask.nonzero(as_tuple=True)[0].tolist():
                pair = (int(pid[self.src_slot[c]]), int(pid[self.tgt_slot[c]]))
                if pair in self.remaining:
                    choice = c
                    self.remaining.discard(pair)
                    break
        rec.masks.append(mask.clone())
        rec.actions.append(choice)
        rec.logprobs.append(0.0)
        return STOP if choice == C else choice


def _record_to_payload(rec, episode, weight):
    return {
        "episode": episode,
        "weight": float(weight),
        "features": rec.features.to(torch.float32),
        "base_score": rec.base_score.to(torch.float32),
        "masks": [m.clone() for m in rec.masks],
        "actions": list(rec.actions),
    }


def build_game(path, mod):
    """All of Jake's turns in one replay -> list of turn payloads. One fresh
    ProducerLiteRuntime per game so the planner's rolling movement cache rolls
    in turn order (as in live play)."""
    ext = _Extractor()
    runtime = mod.ProducerLiteRuntime(
        score_adjust=ext.score_adjust, select_fn=ext.select_fn)
    out = []
    for rec in episodes.iter_file_records(
            path, agent_filter={TEACHER}, drop_draws=False, actions_only=False):
        raw_obs, seat = rec["obs"], rec["seat"]
        obs_tensors = mod.single_obs_to_tensor(raw_obs, player_id=seat)
        if int(obs_tensors["planets"].shape[0]) == 0:
            continue
        planet_ids = obs_tensors["planets"][..., 0].long()
        ext.begin_turn(planet_ids, _jake_launch_pairs(raw_obs, rec["action"], seat))
        with torch.no_grad():
            runtime.tensor_action(obs_tensors)
        if ext.rec is not None and ext.rec.actions:
            out.append(_record_to_payload(ext.rec, rec["episode_id"], rec["weight"]))
    return out


def _scan_jake_paths(folder, stop_at=None):
    """Replay paths Jake played, by reading each file's TeamNames (json.load is
    the cost). ``stop_at`` early-stops the scan for subset runs."""
    import json
    found = []
    for p in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            with open(p) as fh:
                info = json.load(fh).get("info", {}) or {}
        except (OSError, ValueError):
            continue
        if TEACHER in (info.get("TeamNames") or []):
            found.append(p)
            if stop_at and len(found) >= stop_at:
                break
    return found


def _game_paths(folder, limit=None):
    """Jake's replay paths. Full list cached to data/jake_games.txt (the scan is
    a 21GB parse); subset (--limit) early-stops instead of scanning everything."""
    cache = os.path.join(ROOT, "prod_bc", "data", "jake_games.txt")
    if os.path.exists(cache):
        with open(cache) as fh:
            paths = [ln.strip() for ln in fh if ln.strip() and os.path.exists(ln.strip())]
        if paths:
            return paths[:limit] if limit else paths
    if limit:
        return _scan_jake_paths(folder, stop_at=limit)
    paths = _scan_jake_paths(folder)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w") as fh:
        fh.write("\n".join(paths) + "\n")
    return paths


def _worker(path):
    from prod_rl.loader import load_production_high
    return build_game(path, load_production_high())


def main():
    ap = argparse.ArgumentParser(description="Build Jake-Will imitation dataset")
    ap.add_argument("--folder", default=os.path.join(ROOT, "orbit-wars-episodes-06-12"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "data", "jake_stage0.pt"))
    ap.add_argument("--limit", type=int, default=None, help="first N Jake games")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    paths = _game_paths(args.folder, args.limit)
    print(f"[build] {len(paths)} Jake games -> {args.out}", flush=True)

    turns = []
    if args.workers <= 1:
        from prod_rl.loader import load_production_high
        mod = load_production_high()
        for i, p in enumerate(paths):
            turns.extend(build_game(p, mod))
            if (i + 1) % 5 == 0:
                print(f"  {i+1}/{len(paths)} games, {len(turns)} turns "
                      f"({time.time()-t0:.0f}s)", flush=True)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")   # fork deadlocks with torch (memory note)
        with ctx.Pool(args.workers) as pool:
            for i, game_turns in enumerate(pool.imap_unordered(_worker, paths)):
                turns.extend(game_turns)
                if (i + 1) % 10 == 0:
                    print(f"  {i+1}/{len(paths)} games, {len(turns)} turns "
                          f"({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_launch = sum(sum(1 for a in t["actions"] if a != t["features"].shape[0]) for t in turns)
    torch.save({"turns": turns, "feature_dim": FEATURE_DIM, "teacher": TEACHER,
                "n_games": len(paths)}, args.out)
    print(f"[build] {len(turns)} turns, {n_launch} launch-decisions, "
          f"{time.time()-t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
