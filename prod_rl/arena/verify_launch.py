"""Gate: the tensor launch path (return_tensors=True -> engine._apply_launch_
tensors) must produce identical games to the Python-list path. The rollout uses
the tensor path, but verify_engine/verify_driver exercise the list path, so this
closes that coverage gap. Run on CPU (parity); on CUDA it additionally smoke-runs
the tensor path.

Run:  python -m prod_rl.arena.verify_launch
"""
from __future__ import annotations

import argparse

import torch

from .engine import BatchedEngine
from .movement_view import BatchedView
from .planner_batch import BatchedPlanner
from .rollout_batched import _lane_layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--turns", type=int, default=120)
    ap.add_argument("--seed0", type=int, default=555_000)
    args = ap.parse_args()
    B, A = args.games, args.players
    seeds = [args.seed0 + i for i in range(B)]
    el = BatchedEngine(seeds, players=A); pl_l = BatchedPlanner(B * A, players=A)
    et = BatchedEngine(seeds, players=A); pl_t = BatchedPlanner(B * A, players=A)
    pid, go = _lane_layout(B, A, el.device); H = pl_l.cfg["horizon"]
    bad = None
    for t in range(args.turns):
        vl = BatchedView(el, horizon=H).build()
        ml = pl_l.plan(vl, pid, go)            # call ONCE (plan is stateful)
        el.step([ml[b * A:(b + 1) * A] for b in range(B)])
        vt = BatchedView(et, horizon=H).build()
        et.step(pl_t.plan(vt, pid, go, return_tensors=True))
        do = int((el.owner != et.owner).sum())
        ds = float((el.ships - et.ships).abs().max())
        df = int((el.f_alive != et.f_alive).sum())
        if (do or ds > 1e-9 or df) and bad is None:
            bad = (t, do, ds, df); break
    if bad:
        t, do, ds, df = bad
        print(f"LAUNCH GATE FAIL @turn {t}: owner_cells={do} ships_maxdiff={ds:.3g} "
              f"fleet_diff={df}")
    else:
        print(f"LAUNCH GATE: tensor path == list path over {args.turns} turns "
              f"({B} games {A}p) -> PASS")


if __name__ == "__main__":
    main()
