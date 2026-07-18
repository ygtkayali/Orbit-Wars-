"""Offline fidelity benchmark: how well a checkpoint's decode matches HELD-OUT EXPERT
decisions, decomposed by game phase and divergence type.

Anchored to expert TRAJECTORIES (the curated shards), not a fixed sparring opponent,
so it measures imitation fidelity / drift directly — the more valid offline signal
(see the panel-isn't-a-compass arc). Reuses the engine replay + bc_features, decodes
the policy GREEDILY at each labeled state (deterministic == comparable), and compares
to the expert's logged per-planet move.

What it tells you that plain held-out top1 cannot:
  - fire-agreement BY PHASE: among planets where the expert FIRED, did the policy fire?
    The opening row IS the passivity meter (low opening fire-agreement = the freeze).
  - divergence TYPES: passive (held vs expert-fired), aggressive (fired vs expert-held),
    mis-target (both fire, wrong planet), mis-size (right planet, wrong amount).
  - expert STAGE PROFILE: the ship/planet/prod lead winning experts hold at 15/40/100
    (the "what good looks like" reference for the training-eval stageΔ line).

NOTE divergence != mistake for a PPO model (it is trained to diverge toward winning);
read the PATTERN (where/how it deviates), not a quality verdict. For the BC, fire/
target agreement IS the objective.

Run:
  python -m prod_bc.diag_offline --ckpt prod_rl/checkpoints/pp_ppo_curated54_slim.pt \
         --shards prod_bc/data/arena_shards_curated4 --limit 200
"""
from __future__ import annotations

import argparse
import collections
import glob
import os

import torch

from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_bc.arena_features import bc_features
from prod_rl.arena.engine import BatchedEngine
from prod_rl.arena.movement_view import BatchedView

_REACH = 2  # edge channel index for `reachable` (matches arena_submission)

PHASES = (("opening", 0, 40), ("mid", 40, 100), ("late", 100, 10 ** 9))


def _phase(step):
    for name, lo, hi in PHASES:
        if lo <= step < hi:
            return name
    return "late"


def _seat_adv(eng, b, seat, A):
    """(ship, planet, prod) lead of `seat` over the mean opponent in game b."""
    owner = eng.owner[b]
    alive = eng.alive[b] & ~eng.is_comet[b]
    ships, prod = eng.ships[b], eng.prod[b]
    sh = [float((ships * ((owner == a) & alive)).sum()) for a in range(A)]
    pl = [float(((owner == a) & alive).sum()) for a in range(A)]
    pr = [float((prod * ((owner == a) & alive)).sum()) for a in range(A)]

    def adv(v):
        mine = v[seat]
        return mine - (sum(v) - mine) / max(1, A - 1)
    return adv(sh), adv(pl), adv(pr)


@torch.no_grad()
def _decode_planet(model, emb, ctx, edges, b0, src, pmask0):
    """Greedy folded decode for one owned planet -> (fire, target_row, amount_bucket).
    Mirrors arena_submission.decode (argmax instead of sample = deterministic)."""
    sr = torch.tensor([src], device=edges.device)
    hold = model.hold_logits_batched(emb, ctx, b0, sr)[0]
    tl = model.target_logits_batched(emb, ctx, edges, b0, sr)[0]
    reach = (edges[0, :, :, _REACH] > 0.5)[src].clone()
    reach[src] = False
    reach &= pmask0
    tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
    combined = torch.cat([hold.view(1), tl])         # row 0 == HOLD
    choice = int(combined.argmax())
    if choice == 0 or not bool(reach.any()):
        return False, -1, -1
    tgt = choice - 1
    al = model.amount_logits_batched(emb, ctx, edges, b0, sr,
                                     torch.tensor([tgt], device=edges.device))[0]
    return True, tgt, int(al.argmax())


@torch.no_grad()
def _eval_game(model, shard, horizon, device, agree, stage):
    """Replay one game; at each labeled state decode + compare to the expert label."""
    seeds = [shard["seed"]]
    A = shard["players"]
    eng = BatchedEngine(seeds, players=A, device=device)
    moves = shard["moves"]
    by_turn = collections.defaultdict(list)
    for ex in shard["examples"]:
        by_turn[ex["step"]].append(ex)
    stage_turns = {15, 40, 100}
    for t in range(len(moves) + 1):
        if t in stage_turns:
            for ex in by_turn.get(t, ()):
                sh, pl, pr = _seat_adv(eng, 0, ex["seat"], A)
                stage[t]["ship"].append(sh); stage[t]["planet"].append(pl)
                stage[t]["prod"].append(pr)
        for ex in by_turn.get(t, ()):
            seat = ex["seat"]
            pid = torch.tensor([seat], device=eng.device)
            game_of = torch.zeros(1, dtype=torch.long, device=eng.device)
            view = BatchedView(eng, horizon).build()
            f = bc_features(view, eng, pid, game_of, horizon)
            planets, pmask, edges = f["planets"], f["planet_mask"], f["edges"]
            emb, ctx = model.encode(planets, pmask, f["fleets"], f["fleet_mask"],
                                    f["glob"], edges)
            own = (planets[0, :, 0] > 0.5) & pmask[0]
            pid_row = view.planet_ids[0]
            b0 = torch.zeros(1, dtype=torch.long, device=eng.device)
            id2row = {int(p): r for r, p in enumerate(pid_row.tolist()) if p >= 0}
            exp = {}                                        # planet_row -> (fire, tgt_row, amt)
            for k in range(len(ex["planet_ids"])):
                r = id2row.get(int(ex["planet_ids"][k]))
                if r is None:
                    continue
                if int(ex["launch"][k]) == 1:
                    exp[r] = (True, id2row.get(int(ex["target"][k]), -1), int(ex["amount"][k]))
                else:
                    exp[r] = (False, -1, -1)
            ph = _phase(t)
            for src in own.nonzero(as_tuple=True)[0].tolist():
                if src not in exp:
                    continue
                e_fire, e_tgt, e_amt = exp[src]
                p_fire, p_tgt, p_amt = _decode_planet(model, emb, ctx, edges, b0, src, pmask[0])
                a = agree[ph]
                a["n"] += 1
                if e_fire:
                    a["expert_fired"] += 1
                    if p_fire:
                        a["fire_match"] += 1
                        if p_tgt == e_tgt:
                            a["target_match"] += 1
                            if p_amt == e_amt:
                                a["amount_match"] += 1
                            else:
                                a["mis_size"] += 1
                        else:
                            a["mis_target"] += 1
                    else:
                        a["passive"] += 1               # expert fired, policy held = the freeze
                else:
                    if p_fire:
                        a["aggressive"] += 1            # expert held, policy fired
                    else:
                        a["hold_match"] += 1
        if t < len(moves):
            eng.step([moves[t]])


def _pct(n, d):
    return f"{100.0 * n / d:5.1f}%" if d else "  n/a"


def main():
    ap = argparse.ArgumentParser(description="offline expert-fidelity benchmark (phased)")
    ap.add_argument("--ckpt", required=True, help="BC/PPO checkpoint (path)")
    ap.add_argument("--shards", default=os.path.join("prod_bc", "data", "arena_shards_curated4"),
                    help="held-out expert shard dir (*.pt)")
    ap.add_argument("--limit", type=int, default=200, help="# games to score")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    mk = ck.get("model_kwargs") or {k: ck[k] for k in ("hidden", "arch", "n_layers", "n_heads", "hm")
                                    if k in ck}
    model = ArenaPerPlanetBC(**mk).to(args.device).eval()
    model.load_state_dict(ck["model"])
    horizon = int(ck.get("horizon") or 18)

    paths = sorted(glob.glob(os.path.join(args.shards, "*.pt")))[:args.limit]
    agree = {ph: collections.Counter() for ph, _, _ in PHASES}
    stage = {t: {"ship": [], "planet": [], "prod": []} for t in (15, 40, 100)}
    print(f"[offline] {os.path.basename(args.ckpt)} vs {len(paths)} held-out expert games "
          f"({args.shards})", flush=True)
    for i, p in enumerate(paths):
        try:
            _eval_game(model, torch.load(p, weights_only=False), horizon, args.device, agree, stage)
        except Exception as e:
            print(f"  skip {os.path.basename(p)}: {type(e).__name__}", flush=True)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(paths)} games", flush=True)

    print("\n=== expert-fidelity by phase (greedy decode vs expert label) ===")
    print(f"{'phase':<8}{'n':>7}{'fire-agree':>12}{'target':>9}{'amount':>9}"
          f"{'passive':>9}{'aggr':>8}{'mis-tgt':>9}{'mis-sz':>8}")
    for ph, _, _ in PHASES:
        a = agree[ph]
        ef = a["expert_fired"]
        both = a["fire_match"]
        print(f"{ph:<8}{a['n']:>7}{_pct(a['fire_match'], ef):>12}"
              f"{_pct(a['target_match'], both):>9}{_pct(a['amount_match'], a['target_match']):>9}"
              f"{_pct(a['passive'], ef):>9}{_pct(a['aggressive'], a['n'] - ef):>8}"
              f"{_pct(a['mis_target'], both):>9}{_pct(a['mis_size'], a['target_match']):>8}")
    print("\n  fire-agree = of expert FIRES, policy also fired (opening row = passivity meter)")
    print("  passive = expert fired, policy HELD   |   aggr = expert held, policy fired")

    print("\n=== expert stage profile (the 'good play' reference: lead vs mean opponent) ===")
    print(f"{'turn':>6}{'shipΔ':>9}{'planetΔ':>10}{'prodΔ':>9}{'n':>7}")
    for t in (15, 40, 100):
        s = stage[t]
        n = len(s["ship"])
        mean = lambda v: (sum(v) / len(v)) if v else 0.0
        print(f"{t:>6}{mean(s['ship']):>+9.1f}{mean(s['planet']):>+10.2f}"
              f"{mean(s['prod']):>+9.2f}{n:>7}")


if __name__ == "__main__":
    main()
