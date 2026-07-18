"""V4.1 gate: zero-init policy (greedy) == scripted planner, move-for-move.

A fresh ResidualScorer has zero-init head/stop_head, so its residual is 0 and
its stop logit is the constant STOP_LOGIT_INIT == roi_threshold. Greedy decode
through the batched driver must therefore reproduce the scripted batched planner
exactly. Runs two planner instances on the SAME view each turn (objective state
stays in sync under zero residual) and compares emitted moves across N lanes.

Run:  python -m prod_rl.arena.verify_driver --games 8 --max-turns 150
"""
from __future__ import annotations

import argparse

import torch

from prod_rl.archive.residual.policy import ResidualScorer
from .driver_batched import BatchedResidualDriver
from .engine import BatchedEngine
from .movement_view import BatchedView
from .planner_batch import BatchedPlanner
from .rollout_batched import _lane_layout
from .verify_planner import classify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=555_000)
    ap.add_argument("--max-turns", type=int, default=150)
    args = ap.parse_args()
    B, A = args.games, args.players
    seeds = [args.seed0 + i for i in range(B)]
    eng = BatchedEngine(seeds, players=A)
    p_scr = BatchedPlanner(B * A, players=A)
    p_pol = BatchedPlanner(B * A, players=A)
    model = ResidualScorer().eval()
    driver = BatchedResidualDriver(model, greedy=True)
    pid, go = _lane_layout(B, A, eng.device)
    H = p_scr.cfg["horizon"]

    diffs = ulps = total = 0
    first = None
    turn = 0
    while not bool(eng.done.all()) and turn < args.max_turns:
        view = BatchedView(eng, horizon=H).build()
        scripted = p_scr.plan(view, pid, go)
        policy = p_pol.plan(view, pid, go, score_adjust=driver.score_adjust,
                            select_fn=driver.select_fn)
        driver.take_turn_record()
        live = ~eng.done
        for n in range(B * A):
            if not bool(live[n // A]):
                continue
            total += 1
            v = classify(policy[n], scripted[n])
            if v == "diff":
                diffs += 1
                if first is None:
                    first = (turn, n, scripted[n], policy[n])
            elif v == "angle_ulp":
                ulps += 1
        eng.step([scripted[b * A:(b + 1) * A] for b in range(B)])
        turn += 1

    print(f"{B} games x {A}p, {turn} turns, {total} live seat-turns")
    print(f"  decision-exact: {total - diffs}/{total}  ({ulps} angle-ulp)")
    if first:
        t, n, s, p = first
        print(f"  first diff turn {t} lane {n}\n  scripted: {s}\n  policy:   {p}")
    print(f"  -> {'PASS' if diffs == 0 else 'FAIL'}")


if __name__ == "__main__":
    main()
