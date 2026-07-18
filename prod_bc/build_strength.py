"""Build agent-strength caches for one day's episodes.

Two caches, both keyed by agent (TeamName), both = winrate * avg_decisiveness_of_wins
(the dragger/cap-farmer down-weight). They feed different stages:

  - agent_strength[_<tag>].pt        {agent: strength}
        used by arena_extract.py to WEIGHT each shard example.
  - agent_strength_counts[_<tag>].pt {agent: (strength, games)}
        used by arena_columnar.py (featurize) for the min_strength/min_games FILTER.

Writes a dated copy (`_<tag>`) AND overwrites the active no-tag file the rest of the
pipeline reads. Strength is per-DAY (competitors resubmit daily), so rebuild before
extracting/featurizing each day. Skips errored episodes (missing/None rewards).

    python prod_bc/build_strength.py --folder orbit-wars-episodes-06-14
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
from collections import defaultdict

import torch

logging.disable(logging.INFO)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl.offline import episodes   # noqa: E402


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def build(folder):
    """Return (strength {agent: s}, counts {agent: (s, games)}) for a folder."""
    stats = defaultdict(lambda: {"games": 0, "wins": 0, "win_weights": []})
    bad = 0
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            bad += 1; continue
        rewards = data.get("rewards") or []
        if not rewards or any(r is None for r in rewards):   # errored/unfinished game
            bad += 1; continue
        try:
            m = episodes.game_meta(data)
        except Exception:
            bad += 1; continue
        names, rewards = m["team_names"], m["rewards"]
        top = max(rewards); n_top = rewards.count(top)
        for p, name in enumerate(names):
            if p >= len(rewards):
                continue
            s = stats[name]; s["games"] += 1
            if rewards[p] == top and n_top == 1:             # sole winner (not a draw)
                s["wins"] += 1
                s["win_weights"].append(m["weight"])
    strength, counts = {}, {}
    for name, s in stats.items():
        sc = (s["wins"] / s["games"] if s["games"] else 0.0) * _mean(s["win_weights"])
        strength[name] = sc
        counts[name] = (sc, s["games"])
    return strength, counts, bad


def main():
    ap = argparse.ArgumentParser(description="Build per-day agent-strength caches")
    ap.add_argument("--folder", required=True, help="episode dir, e.g. orbit-wars-episodes-06-14")
    ap.add_argument("--tag", default=None, help="dated suffix (default: trailing MM-DD of --folder)")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "prod_bc", "data"))
    args = ap.parse_args()

    tag = args.tag or os.path.basename(args.folder.rstrip("/")).split("episodes-")[-1]
    strength, counts, bad = build(args.folder)
    os.makedirs(args.data_dir, exist_ok=True)
    for name, obj in [("agent_strength", strength), ("agent_strength_counts", counts)]:
        torch.save(obj, os.path.join(args.data_dir, f"{name}_{tag}.pt"))   # dated
        torch.save(obj, os.path.join(args.data_dir, f"{name}.pt"))          # active
    print(f"[strength] {len(strength)} agents, {bad} games skipped -> "
          f"agent_strength_{tag}.pt + agent_strength_counts_{tag}.pt (active set to {tag})")
    for n, sc in sorted(strength.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {str(n):28} {sc:.3f}")


if __name__ == "__main__":
    main()
