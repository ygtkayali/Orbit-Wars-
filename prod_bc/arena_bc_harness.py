"""Closed-loop harness: arena per-planet BC plays real games vs new_agent.

The arena BC is trained on `arena_features` (BatchedView geometry), so it cannot
be driven from a kaggle obs directly. We run the real kaggle env manually (it
feeds new_agent a true obs and is the engine ground truth) and mirror every
applied move into a SHADOW `BatchedEngine` built from the episode seed — arena
== kaggle is bit-exact (validated in arena_extract), so the shadow stays in sync
and supplies arena features for the BC decode each turn.

Decode: for every owned planet with launch logit > tau, pick a reachable target
(argmax/sample over the edge-reachable set), an amount-fraction bucket -> ships,
and aim with the archive `geometry.aim_angle` on a GameState built from the real
obs. Emit raw [from_id, angle, ships]; the same move list advances both engines.

Reports win-rate (paired seeds, both seats), launches/turn (freeze check), and
runs a shadow-sync assertion on the first turns of each game.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from itertools import count

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl.geometry import aim_angle                       # noqa: E402
from rl.state import GameState                          # noqa: E402
from prod_rl.loader import import_kaggle_make, seat_observation  # noqa: E402
from prod_rl.arena.engine import BatchedEngine          # noqa: E402
from prod_rl.arena.movement_view import BatchedView     # noqa: E402
from prod_bc.arena_features import bc_features          # noqa: E402
from prod_bc.arena_bc_model import ArenaPerPlanetBC     # noqa: E402
from prod_bc.arena_extract import AMOUNT_FRACS          # noqa: E402

_REACH = 2   # edge channel index for `reachable`


def _shadow_ships(eng):
    return {int(eng.pid[0, j]): round(float(eng.ships[0, j]), 2)
            for j in range(eng.P) if eng.pid[0, j] >= 0 and bool(eng.alive[0, j])}


def _obs_ships(obs):
    return {int(p[0]): round(float(p[5]), 2) for p in obs.get("planets", [])}


def decode(model, f, gs, view, generator, temp=1.0, hold_bias=0.0,
           amount_argmax=False):
    """Faithful decode: per owned planet, SAMPLE the folded {HOLD|target}
    categorical (HOLD => no launch), then sample the amount. No threshold, no
    gate. -> raw engine moves [[from_id, angle, ships], ...].

    "A" decode knobs (default = no-op = the original sampled decode):
      - `temp`: softmax temperature on the {HOLD|target} categorical. <1 sharpens
        toward the mode (cuts the low-probability launch tail = scatter); keeps
        stochastic escape so it is not the hard freeze pure argmax caused.
      - `hold_bias`: added to the HOLD logit before softmax. >0 holds more
        (fewer/concentrated launches), <0 fires more. The deploy-time analog of
        the train-time --hold-weight.
      - `amount_argmax`: pick the most-likely amount bucket instead of sampling,
        biasing toward whole "big shots" rather than partial dribbles."""
    planets, pmask, edges = f["planets"], f["planet_mask"], f["edges"]
    emb, ctx = model.encode(planets, pmask, f["fleets"], f["fleet_mask"], f["glob"], edges)
    own = (planets[0, :, 0] > 0.5) & pmask[0]
    pid_row = view.planet_ids[0]
    reach_all = edges[0, :, :, _REACH] > 0.5
    b0 = torch.zeros(1, dtype=torch.long)
    moves = []
    for src in own.nonzero(as_tuple=True)[0].tolist():
        sr = torch.tensor([src])
        hold = model.hold_logits_batched(emb, ctx, b0, sr)[0]
        tl = model.target_logits_batched(emb, ctx, edges, b0, sr)[0]
        reach = reach_all[src].clone(); reach[src] = False; reach &= pmask[0]
        tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
        combined = torch.cat([hold.view(1) + hold_bias, tl])     # [1+P], row 0 == HOLD
        choice = int(torch.multinomial(torch.softmax(combined / temp, 0), 1,
                                       generator=generator))
        if choice == 0:                                          # HOLD
            continue
        tgt = choice - 1
        al = model.amount_logits_batched(emb, ctx, edges, b0, sr, torch.tensor([tgt]))[0]
        bucket = (int(al.argmax()) if amount_argmax
                  else int(torch.multinomial(torch.softmax(al, 0), 1, generator=generator)))
        src_id, tgt_id = int(pid_row[src]), int(pid_row[tgt])
        sp = gs.planet_by_id.get(src_id)
        if sp is None or tgt_id not in gs.planet_by_id:
            continue
        send = min(int(sp.ships), max(1, int(round(AMOUNT_FRACS[bucket] * int(sp.ships)))))
        if send <= 0:
            continue
        angle = aim_angle(sp.x, sp.y, sp.radius, tgt_id, gs.planet_by_id,
                          gs.orbiting_planet_ids, gs.angular_velocity, send,
                          gs.comet_groups, gs.comet_planet_ids, turn=gs.turn)
        if angle is None:
            continue
        moves.append([src_id, float(angle), int(send)])
    return moves


def _fresh_new_agent():
    spec = importlib.util.spec_from_file_location(
        f"_harness_new_agent_{next(_CTR)}", os.path.join(ROOT, "production_high/main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CTR = count()


def play_game(model, seed, seat, horizon, generator, sync_turns=20,
              temp=1.0, hold_bias=0.0, amount_argmax=False):
    make = import_kaggle_make()
    env = make("orbit_wars")
    env.configuration.seed = seed
    env.info = None
    env.reset(num_agents=2)
    epi = dict(env.info or {}).get("seed")
    shadow = BatchedEngine([epi if epi is not None else seed], players=2)
    opp = _fresh_new_agent()
    launches = turns = t = 0
    desync = 0
    while not env.done:
        view = BatchedView(shadow, horizon).build()
        f = bc_features(view, shadow, torch.tensor([seat]), torch.zeros(1, dtype=torch.long), horizon)
        gs = GameState(seat_observation(env, seat))
        m_bc = decode(model, f, gs, view, generator, temp=temp,
                      hold_bias=hold_bias, amount_argmax=amount_argmax)
        m_opp = opp.agent(seat_observation(env, 1 - seat)) or []
        if t < sync_turns and _shadow_ships(shadow) != _obs_ships(env.state[0]["observation"]):
            desync += 1
        mv = [None, None]
        mv[seat] = m_bc
        mv[1 - seat] = m_opp
        env.step(mv)
        shadow.step([mv])
        launches += len(m_bc); turns += 1; t += 1
    rewards = [env.state[p].get("reward") for p in range(2)]
    rewards = [(-1e9 if r is None else r) for r in rewards]
    top = max(rewards)
    rs = rewards[seat]
    win = 1.0 if (rs == top and rewards.count(top) == 1) else (0.5 if rs == top else 0.0)
    return win, launches / max(1, turns), desync


def main():
    ap = argparse.ArgumentParser(description="Closed-loop arena BC vs new_agent")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "prod_bc", "checkpoints", "arena_bc_full.pt"))
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--seed0", type=int, default=900_000)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.5,
                    help="A: softmax temperature on {HOLD|target} (<1 = less scatter). "
                         "Production default 0.7 (concentrates fire; +27pp win vs new_agent)")
    ap.add_argument("--hold-bias", type=float, default=0.0,
                    help="A: added to HOLD logit (>0 = hold more / concentrate)")
    ap.add_argument("--amount-argmax", action="store_true",
                    help="A: argmax the amount bucket (whole 'big shots' vs dribbles)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    model = ArenaPerPlanetBC(ck.get("hidden", 128), arch=ck.get("arch", "deepset"),
                             n_layers=ck.get("n_layers", 2), n_heads=ck.get("n_heads", 4), hm=ck.get("hm", 64))
    model.load_state_dict(ck["model"]); model.eval()
    gen = torch.Generator().manual_seed(args.rng)
    print(f"[harness] {args.ckpt} sampled decode | "
          f"{args.seeds} seeds x2 = {2*args.seeds} games vs new_agent | "
          f"temp={args.temp:g} hold_bias={args.hold_bias:g} "
          f"amount_argmax={args.amount_argmax}", flush=True)

    wins, lpt, desyncs = [], [], 0
    with torch.no_grad():
        for i in range(args.seeds):
            for seat in (0, 1):
                w, l, d = play_game(model, args.seed0 + i, seat, args.horizon, gen,
                                    temp=args.temp, hold_bias=args.hold_bias,
                                    amount_argmax=args.amount_argmax)
                wins.append(w); lpt.append(l); desyncs += d
                print(f"  seed {args.seed0+i} seat {seat}: "
                      f"{'WIN ' if w==1 else 'loss' if w==0 else 'draw'} "
                      f"launch/turn={l:.1f}{' DESYNC!' if d else ''}", flush=True)
    print(f"\n[harness] win_rate={np.mean(wins):.3f} ({int(sum(w==1 for w in wins))}/"
          f"{len(wins)} wins, {int(sum(w==0.5 for w in wins))} draws) | "
          f"launches/turn={np.mean(lpt):.2f} | froze_frac={np.mean([l==0 for l in lpt]):.2f} | "
          f"desync_turns={desyncs}", flush=True)


if __name__ == "__main__":
    main()
