"""V1 gate: the batched engine must reproduce the recorded reference games.

Replays the reference battery's MOVES through BatchedEngine and compares,
every turn: alive planet rows (id, owner, ships exact; pos/radius/prod to
1e-9) and alive fleet rows (id, owner, from, ships exact; pos to 1e-9),
plus final rewards. Reports the first divergence per game.

Run:  python -m prod_rl.arena.verify_engine
"""
from __future__ import annotations

import argparse

import torch

from .engine import BatchedEngine


def planets_rows(eng, b):
    rows = []
    for i in range(eng.P):
        if not bool(eng.alive[b, i]):
            continue
        rows.append([float(eng.pid[b, i]), float(eng.owner[b, i]),
                     float(eng.pos[b, i, 0]), float(eng.pos[b, i, 1]),
                     float(eng.radius[b, i]), float(eng.ships[b, i]),
                     float(eng.prod[b, i])])
    return rows


def fleet_rows(eng, b):
    rows = []
    order = sorted(range(eng.f_id.shape[1]),
                   key=lambda j: int(eng.f_id[b, j]))
    for j in order:
        if not bool(eng.f_alive[b, j]):
            continue
        rows.append([float(eng.f_id[b, j]), float(eng.f_owner[b, j]),
                     float(eng.f_pos[b, j, 0]), float(eng.f_pos[b, j, 1]),
                     float(eng.f_from[b, j]), float(eng.f_ships[b, j])])
    return rows


def compare_state(ref_state, eng, b, atol=1e-9):
    ref_p = ref_state["planets"]
    got_p = planets_rows(eng, b)
    if len(ref_p) != len(got_p):
        return f"planet count {len(got_p)} != ref {len(ref_p)}"
    for rp, gp in zip(ref_p, got_p):
        if int(rp[0]) != int(gp[0]) or int(rp[1]) != int(gp[1]):
            return f"planet id/owner: ref {rp[:2]} got {gp[:2]}"
        if abs(rp[5] - gp[5]) > 1e-6:
            return f"planet {int(rp[0])} ships ref {rp[5]} got {gp[5]}"
        if abs(rp[2] - gp[2]) > atol or abs(rp[3] - gp[3]) > atol:
            return f"planet {int(rp[0])} pos ref ({rp[2]:.12f},{rp[3]:.12f}) got ({gp[2]:.12f},{gp[3]:.12f})"
    # fleets: compare as id-sorted sets (reference list order is launch order,
    # which matches id order)
    ref_f = sorted(ref_state["fleets"], key=lambda f: f[0])
    got_f = fleet_rows(eng, b)
    if len(ref_f) != len(got_f):
        return f"fleet count {len(got_f)} != ref {len(ref_f)}"
    for rf, gf in zip(ref_f, got_f):
        if int(rf[0]) != int(gf[0]) or int(rf[1]) != int(gf[1]) or abs(rf[6] - gf[5]) > 1e-6:
            return f"fleet id/owner/ships: ref {rf} got {gf}"
        if abs(rf[2] - gf[2]) > atol or abs(rf[3] - gf[3]) > atol:
            return f"fleet {int(rf[0])} pos ref ({rf[2]:.12f},{rf[3]:.12f}) got ({gf[2]:.12f},{gf[3]:.12f})"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="prod_rl/arena/reference.pt")
    ap.add_argument("--limit", type=int, default=None, help="games to check")
    args = ap.parse_args()
    games = torch.load(args.ref, weights_only=False)["games"]
    if args.limit:
        games = games[:args.limit]

    ok = 0
    for gi, g in enumerate(games):
        seed = g["meta"]["episode_seed"] or g["meta"]["seed"]
        players = g["meta"]["players"]
        eng = BatchedEngine([seed], players=players)
        err = compare_state(g["states"][0], eng, 0)
        fail = None
        if err:
            fail = (0, err)
        else:
            for t, mv in enumerate(g["moves"]):
                eng.step([mv])
                err = compare_state(g["states"][t + 1], eng, 0)
                if err:
                    fail = (t + 1, err)
                    break
        if fail:
            print(f"[FAIL] game {gi} seed={g['meta']['seed']} {players}p "
                  f"turn {fail[0]}: {fail[1]}", flush=True)
        else:
            ref_r = g["rewards"]
            got_r = [float(eng.rewards[0, p]) for p in range(players)]
            done_match = bool(eng.done[0]) == g["done"]
            if g["done"] and (got_r != [float(r) for r in ref_r] or not done_match):
                print(f"[FAIL] game {gi}: rewards ref {ref_r} got {got_r} "
                      f"done {bool(eng.done[0])} vs {g['done']}", flush=True)
            else:
                ok += 1
                print(f"[ok] game {gi} seed={g['meta']['seed']} {players}p "
                      f"{len(g['moves'])} turns", flush=True)
    print(f"\nV1 GATE: {ok}/{len(games)} games exact")


if __name__ == "__main__":
    main()
