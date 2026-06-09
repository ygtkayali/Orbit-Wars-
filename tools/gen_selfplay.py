#!/usr/bin/env python3
"""Generate local self-play episode replays (kaggle JSON) for BC training.

No kaggle.json needed -- runs the env locally. Teacher = main_agent (the strongest
NON-held-out agent); games are main_agent vs old_top_agent so the two seats are
distinct files (no shared module-global state), and `--agent winning` in train_bc
clones whichever seat won. new_agent.py is deliberately NOT used (held-out judge).

Output JSON matches rl/offline/episodes.py: top-level `rewards`, `steps[t][p] =
{observation, action}`, and `info.{TeamNames,seed}`.

Usage (from repo root):
    python tools/gen_selfplay.py --out episodes_selfplay -n 40 --workers 6
"""
import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

logging.disable(logging.INFO)
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PAIRINGS = (("main.py", "old_top_agent.py"), ("old_top_agent.py", "main.py"))
NAME = {"main.py": "main_agent", "old_top_agent.py": "old_top"}


def _run_one(seed, side, out_dir, turns):
    from kaggle_environments import make
    agents = list(PAIRINGS[side])
    cfg = {"seed": int(seed)}
    if turns:
        cfg["episodeSteps"] = int(turns)
    env = make("orbit_wars", configuration=cfg, debug=False)
    env.run(agents)
    js = env.toJSON()
    # episodes.py reads rewards at top level (present in toJSON) + info.{TeamNames,seed}
    js.setdefault("info", {})
    js["info"]["seed"] = int(seed)
    js["info"]["TeamNames"] = [NAME[a] for a in agents]
    path = os.path.join(out_dir, f"sp_{int(seed):05d}_{side}.json")
    with open(path, "w") as fh:
        json.dump(js, fh, separators=(",", ":"))
    return path, (js.get("rewards") or []), len(js.get("steps") or [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="episodes_selfplay")
    ap.add_argument("-n", "--n-seeds", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--turns", type=int, default=None, help="episodeSteps cap (default: env default 500)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = str(REPO_ROOT / args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(args.seed0 + i, side) for i in range(args.n_seeds) for side in (0, 1)]
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, seed, side, out_dir, args.turns): (seed, side)
                for seed, side in jobs}
        for fut in as_completed(futs):
            seed, side = futs[fut]
            try:
                path, rewards, nsteps = fut.result()
                done += 1
                print(f"[{done}/{len(jobs)}] seed={seed} side={side} "
                      f"rewards={rewards} steps={nsteps}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[ERR] seed={seed} side={side}: {exc!r}", flush=True)
    print(f"DONE: {done}/{len(jobs)} episodes -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
