"""Trace ONE game (arena BC vs new_agent) turn-by-turn to diagnose the 0% loss.

Logs both sides' planet/ship counts and classifies every BC move as
relay(ally) / attack(enemy) / expand(neutral) + whether ships are leaving home.
"""
from __future__ import annotations

import os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl.geometry import aim_angle
from rl.state import GameState
from prod_rl.loader import import_kaggle_make, seat_observation
from prod_rl.arena.engine import BatchedEngine
from prod_rl.arena.movement_view import BatchedView
from prod_bc.arena_features import bc_features
from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_bc.arena_extract import AMOUNT_FRACS

SEAT = 0
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 900000
GEN = torch.Generator().manual_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)


def decode(model, f, gs, view):
    """Folded {HOLD|target} sampled decode (same as arena_bc_harness)."""
    planets, pmask, edges = f["planets"], f["planet_mask"], f["edges"]
    emb, ctx = model.encode(planets, pmask, f["fleets"], f["fleet_mask"], f["glob"], edges)
    own = (planets[0, :, 0] > 0.5) & pmask[0]
    pid_row = view.planet_ids[0]
    reach_all = edges[0, :, :, 2] > 0.5
    b0 = torch.zeros(1, dtype=torch.long)
    moves, info = [], []
    for src in own.nonzero(as_tuple=True)[0].tolist():
        sr = torch.tensor([src])
        hold = model.hold_logits_batched(emb, ctx, b0, sr)[0]
        tl = model.target_logits_batched(emb, ctx, edges, b0, sr)[0]
        reach = reach_all[src].clone(); reach[src] = False; reach &= pmask[0]
        tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
        combined = torch.cat([hold.view(1), tl])
        choice = int(torch.multinomial(torch.softmax(combined, 0), 1, generator=GEN))
        if choice == 0:
            continue
        tgt = choice - 1
        bucket = int(torch.multinomial(torch.softmax(
            model.amount_logits_batched(emb, ctx, edges, b0, sr, torch.tensor([tgt]))[0], 0), 1, generator=GEN))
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
            info.append((src_id, tgt_id, gs.planet_by_id[tgt_id].owner, send, "AIM_NONE"))
            continue
        moves.append([src_id, float(angle), int(send)])
        info.append((src_id, tgt_id, gs.planet_by_id[tgt_id].owner, send, "ok"))
    return moves, info


def main():
    ck = torch.load(os.path.join(ROOT, "prod_bc", "checkpoints", "arena_bc_folded.pt"),
                    weights_only=False, map_location="cpu")
    model = ArenaPerPlanetBC(ck.get("hidden", 128), arch=ck.get("arch", "deepset"),
                             n_layers=ck.get("n_layers", 2), n_heads=ck.get("n_heads", 4), hm=ck.get("hm", 64))
    model.load_state_dict(ck["model"]); model.eval()
    import importlib.util
    spec = importlib.util.spec_from_file_location("na", os.path.join(ROOT, "new_agent.py"))
    opp = importlib.util.module_from_spec(spec); spec.loader.exec_module(opp)

    make = import_kaggle_make(); env = make("orbit_wars")
    env.configuration.seed = SEED; env.info = None; env.reset(num_agents=2)
    epi = dict(env.info or {}).get("seed")
    shadow = BatchedEngine([epi if epi is not None else SEED], players=2)

    def counts(obs, owner):
        ps = [p for p in obs["planets"] if p[1] == owner]
        return len(ps), int(sum(p[5] for p in ps))

    t = 0
    with torch.no_grad():
        while not env.done:
            obs0 = env.state[0]["observation"]
            bp, bs = counts(obs0, SEAT); op, os_ = counts(obs0, 1 - SEAT)
            neut = sum(1 for p in obs0["planets"] if p[1] == -1 and p[0] not in obs0.get("comet_planet_ids", []))
            view = BatchedView(shadow, 12).build()
            f = bc_features(view, shadow, torch.tensor([SEAT]), torch.zeros(1, dtype=torch.long), 12)
            gs = GameState(seat_observation(env, SEAT))
            m_bc, info = decode(model, f, gs, view)
            kinds = {"ally": 0, "enemy": 0, "neutral": 0}
            for (s, tg, ow, snd, st) in info:
                k = "ally" if ow == SEAT else "enemy" if ow >= 0 else "neutral"
                kinds[k] += 1
            if t % 10 == 0 or t < 6:
                detail = " ".join(f"{s}->{tg}({'A' if ow==SEAT else 'E' if ow>=0 else 'N'})x{snd}{'!' if st!='ok' else ''}"
                                  for (s, tg, ow, snd, st) in info[:6])
                print(f"t{t:3d} | BC P={bp:2d} S={bs:4d} | OPP P={op:2d} S={os_:4d} | neut={neut:2d} | "
                      f"launch {len(m_bc):2d} (A{kinds['ally']}/E{kinds['enemy']}/N{kinds['neutral']}) | {detail}", flush=True)
            m_opp = opp.agent(seat_observation(env, 1 - SEAT)) or []
            mv = [None, None]; mv[SEAT] = m_bc; mv[1 - SEAT] = m_opp
            env.step(mv); shadow.step([mv]); t += 1
    obs0 = env.state[0]["observation"]
    bp, bs = counts(obs0, SEAT); op, os_ = counts(obs0, 1 - SEAT)
    r = [env.state[p].get("reward") for p in range(2)]
    print(f"\nFINAL t{t} | BC P={bp} S={bs} | OPP P={op} S={os_} | rewards={r}")


if __name__ == "__main__":
    main()
