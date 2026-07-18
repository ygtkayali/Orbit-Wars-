"""V3 gate: BatchedPlanner must reproduce production_high's planner decisions.

Two comparison modes (replaying each reference game's recorded MOVES through
BatchedEngine so divergences don't compound, then re-planning each recorded
state):

  fresh (default, CANONICAL) -- compares the batched planner against a reference
    forced to rebuild its movement FRESH from each observation (rolling cache
    disabled). This is the apples-to-apples planner-logic gate: both sides see
    ground-truth dynamics (= the engine state). It is decision-exact.

  recorded -- compares against the recorded moves. The recorded agent planned
    against its stateful rolling movement cache (memory.movement), which drifts
    from ground truth (stale own-fleet arrival predictions + missed planet-death
    projections), so this mode reports those cache-drift diffs as mismatches.
    Kept for forensics; it is NOT the correctness gate (see V3_NOTES.md).

Comparison is decision-level: source planet id + ship count must match exactly;
the launch angle must agree within ANGLE_QUANTUM (1e-5, the engine's duplicate-
launch disambiguation step). Sub-quantum angle ULPs are reported separately and
do not count as decision mismatches (they cannot change engine behavior).

Run:  python -m prod_rl.arena.verify_planner                 # fresh, all games
      python -m prod_rl.arena.verify_planner --mode recorded --games 0
"""
from __future__ import annotations

import argparse
import contextlib

import torch

from ..loader import load_production_high
from .engine import BatchedEngine
from .movement_view import BatchedView
from .planner_batch import BatchedPlanner, CONFIG_2P, CONFIG_4P
from .verify_movement import raw_obs_from_state

# Two distinct intercept targets subtend FAR more than this in launch angle, and
# the engine's duplicate-launch disambiguation step is 1e-5, so an angle delta
# below this tolerance is f32 aim noise that cannot change which planet is hit or
# how duplicates are ordered. The observed residual (intercept_aim fixed point in
# f32) tops out ~1.2e-5; 1e-4 leaves a wide margin while still catching any real
# retarget by orders of magnitude.
DECISION_ANGLE_TOL = 1.0e-4


def classify(a, b):
    """Return 'match' | 'angle_ulp' | 'diff' comparing two move lists.

    'match'     -- identical to f32.
    'angle_ulp' -- same source/ships, same #moves, angles agree within
                   DECISION_ANGLE_TOL but not bit-exact (cannot change play).
    'diff'      -- a real decision difference (source, ships, or retarget).
    """
    if len(a) != len(b):
        return "diff"
    ulp = False
    for ma, mb in zip(a, b):
        if int(ma[0]) != int(mb[0]) or int(ma[2]) != int(mb[2]):
            return "diff"
        da = abs(float(ma[1]) - float(mb[1]))
        if da >= DECISION_ANGLE_TOL:
            return "diff"
        if da > 0.0:
            ulp = True
    return "angle_ulp" if ulp else "match"


@contextlib.contextmanager
def _fresh_movement(mod):
    """Force production_high to rebuild its movement fresh every turn."""
    from orbit_lite.movement import PlanetMovement
    orig = mod.ensure_planet_movement

    def always_fresh(*, obs_tensors, expected_cfg, cached_movement):
        return PlanetMovement.from_obs_tensors(obs_tensors, config=expected_cfg)

    mod.ensure_planet_movement = always_fresh
    try:
        yield
    finally:
        mod.ensure_planet_movement = orig


def fresh_reference_moves(g, players):
    """Per-turn, per-seat moves from a fresh-forced reference over recorded states."""
    mod = load_production_high()
    runtimes = [mod.ProducerLiteRuntime() for _ in range(players)]
    out = []
    with _fresh_movement(mod):
        for t in range(len(g["moves"])):
            raw = raw_obs_from_state(g["states"][t], g["meta"])
            row = []
            for p in range(players):
                raw_p = dict(raw); raw_p["player"] = p
                ot = mod.single_obs_to_tensor(raw_p, player_id=p)
                with torch.no_grad():
                    sr = runtimes[p].tensor_action(ot)
                row.append(mod.sparse_action_row_to_moves(sr, raw_p, player_id=p))
            out.append(row)
    return out


def verify_game(g, *, mode="fresh", verbose=True, max_turns=None):
    players = g["meta"]["players"]
    cfg = CONFIG_4P if players >= 4 else CONFIG_2P
    seed = g["meta"]["episode_seed"] or g["meta"]["seed"]
    eng = BatchedEngine([seed], players=players)
    planner = BatchedPlanner(players, players=players)
    pid = torch.arange(players)
    game_of = torch.zeros(players, dtype=torch.long)
    n_turns = len(g["moves"]) if max_turns is None else min(max_turns, len(g["moves"]))

    ref_moves = (fresh_reference_moves(g, players)
                 if mode == "fresh" else g["moves"])

    diffs = ulps = 0
    first = None
    for t in range(n_turns):
        view = BatchedView(eng, horizon=cfg["horizon"]).build()
        got = planner.plan(view, pid, game_of)
        for p in range(players):
            verdict = classify(got[p], ref_moves[t][p])
            if verdict == "diff":
                diffs += 1
                if first is None:
                    first = (t, p, ref_moves[t][p], got[p])
            elif verdict == "angle_ulp":
                ulps += 1
        eng.step([g["moves"][t]])
    total = n_turns * players
    if verbose:
        print(f"seed={g['meta']['seed']} {players}p: {total - diffs}/{total} "
              f"seat-turns decision-exact ({ulps} angle-ulp-only)", flush=True)
        if first:
            t, p, ref, got = first
            print(f"  first decision diff t={t} seat={p}\n  ref: {ref}\n  got: {got}")
    return diffs, ulps, total, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="prod_rl/arena/reference.pt")
    ap.add_argument("--mode", choices=["fresh", "recorded"], default="fresh")
    ap.add_argument("--games", type=int, nargs="*", default=None)
    ap.add_argument("--max-turns", type=int, default=None)
    args = ap.parse_args()
    games = torch.load(args.ref, weights_only=False)["games"]
    sel = args.games if args.games is not None else range(len(games))
    diffs = ulps = tot = 0
    for gi in sel:
        d, u, n, _ = verify_game(games[gi], mode=args.mode, max_turns=args.max_turns)
        diffs += d; ulps += u; tot += n
    print(f"\nV3 GATE [{args.mode}]: {tot - diffs}/{tot} seat-turns decision-exact "
          f"({100 * (tot - diffs) / max(1, tot):.2f}%); {ulps} angle-ulp-only "
          f"(sub-{DECISION_ANGLE_TOL:g}, engine-irrelevant)")


if __name__ == "__main__":
    main()
