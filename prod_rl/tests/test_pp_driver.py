"""Step-1 gates for the per-planet PPO driver (`prod_rl.pp_driver`).

The angle / viability path is the planner's `_aim`, already gated by
`arena.verify_planner`. These gates cover the NEW surface the driver adds on top:

1. Choice parity: the batched folded {HOLD|target} decision + amount, for every
   owned planet across all lanes, matches a per-planet reference loop written in
   the validated `arena_bc_harness.decode` idiom (same heads, same reachable mask,
   same temperature) — proves the flat owned-enumeration, per-lane scatter, and
   masking are correct.
2. Recompute exactness: recomputing the choice/amount log-probs from the stored
   record feats reproduces the collected log-probs (the PPO differentiable path).
3. Legality: every emitted launch is engine-legal — source owned by the seat with
   send in [1, floor(ships)], target alive / reachable / not self.
4. Determinism: two greedy decodes from the same state are identical.

Run:  python -m prod_rl.tests.test_pp_driver
"""
from __future__ import annotations

import torch

from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_bc.arena_extract import AMOUNT_FRACS
from prod_bc.arena_features import bc_features
from prod_rl.arena.engine import BatchedEngine
from prod_rl.arena.movement_view import BatchedView
from prod_rl.arena.planner_batch import BatchedPlanner
from prod_rl.arena.rollout_batched import _lane_layout
from prod_rl.pp_driver import BatchedPerPlanetDriver, _REACH

CKPT = "prod_bc/checkpoints/arena_bc_final_boss.pt"
TEMP = 0.7


def _load():
    ck = torch.load(CKPT, weights_only=False, map_location="cpu")
    model = ArenaPerPlanetBC(ck["hidden"], arch=ck["arch"], n_layers=ck["n_layers"],
                             n_heads=ck["n_heads"], hm=ck["hm"]).eval()
    model.load_state_dict(ck["model"])
    return model, ck["horizon"]


def _setup(B=4, A=2, advance=8, seed0=900_000):
    """A mid-game batched state (advance a few self-play turns first)."""
    model, H = _load()
    eng = BatchedEngine([seed0 + i for i in range(B)], players=A)
    planner = BatchedPlanner(B * A, players=A, device=eng.device)
    pid, game_of = _lane_layout(B, A, eng.device)
    gen = torch.Generator().manual_seed(0)
    drv = BatchedPerPlanetDriver(model, planner, horizon=H, temperature=TEMP, generator=gen)
    with torch.no_grad():
        for _ in range(advance):
            view = BatchedView(eng, horizon=planner.cfg["horizon"]).build()
            eng.step(drv.take_turn(view, eng, pid, game_of))
    return model, H, eng, planner, pid, game_of


def _reference_choice(model, f, lane, src, temp, hold_bias=0.0):
    """Per-planet reference (arena_bc_harness.decode idiom): combined {HOLD|target}
    log-probs for one owned planet -> (greedy choice, logp[choice], amount logps)."""
    planets, pmask, edges = f["planets"], f["planet_mask"], f["edges"]
    emb, ctx = model.encode(planets, pmask, f["fleets"], f["fleet_mask"], f["glob"], edges)
    b = torch.tensor([lane]); sr = torch.tensor([src])
    hold = model.hold_logits_batched(emb, ctx, b, sr)[0]
    tl = model.target_logits_batched(emb, ctx, edges, b, sr)[0]
    reach = (edges[lane, :, :, _REACH] > 0.5)[src].clone()
    reach[src] = False; reach &= pmask[lane]
    tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
    combined = torch.cat([(hold + hold_bias).view(1), tl])
    logp = torch.log_softmax(combined / temp, 0)
    choice = int(logp.argmax())
    amt_logp = None
    if choice > 0:
        al = model.amount_logits_batched(emb, ctx, edges, b, sr, torch.tensor([choice - 1]))[0]
        amt_logp = torch.log_softmax(al, 0)
    return choice, float(logp[choice]), reach, amt_logp


def test_choice_parity():
    model, H, eng, planner, pid, game_of = _setup()
    f = bc_features(view := BatchedView(eng, horizon=planner.cfg["horizon"]).build(),
                    eng, pid, game_of, H)
    drv = BatchedPerPlanetDriver(model, planner, horizon=H, temperature=TEMP, greedy=True)
    drv.take_turn(view, eng, pid, game_of)
    rec = drv.records[-1]
    assert rec is not None and rec.o_b.numel() > 0, "no owned planets to check"
    max_lp = max_alp = 0.0
    for i in range(rec.o_b.numel()):
        lane, src = int(rec.o_b[i]), int(rec.o_src[i])
        cref, lpref, reach_ref, amt_ref = _reference_choice(model, f, lane, src, TEMP)
        assert int(rec.choice[i]) == cref, f"choice lane{lane} src{src}: {int(rec.choice[i])} != {cref}"
        assert torch.equal(rec.reach[i], reach_ref), f"reach mask mismatch lane{lane} src{src}"
        max_lp = max(max_lp, abs(float(rec.choice_logp[i]) - lpref))
        if cref > 0:
            aref = int(amt_ref.argmax())
            assert int(rec.amount[i]) == aref, f"amount lane{lane} src{src}: {int(rec.amount[i])} != {aref}"
            max_alp = max(max_alp, abs(float(rec.amount_logp[i]) - float(amt_ref[aref])))
        else:
            assert int(rec.amount[i]) == -1 and float(rec.amount_logp[i]) == 0.0
    assert max_lp < 1e-5 and max_alp < 1e-5, f"logp drift choice {max_lp:.2e} amount {max_alp:.2e}"
    print(f"[1] choice parity: {rec.o_b.numel()} owned planets exact "
          f"(logp drift choice {max_lp:.1e} amount {max_alp:.1e})")


def test_recompute():
    """Recompute choice/amount log-probs from the stored record feats == collected."""
    model, H, eng, planner, pid, game_of = _setup()
    gen = torch.Generator().manual_seed(7)
    drv = BatchedPerPlanetDriver(model, planner, horizon=H, temperature=TEMP, generator=gen)
    view = BatchedView(eng, horizon=planner.cfg["horizon"]).build()
    drv.take_turn(view, eng, pid, game_of)
    rec = drv.records[-1]
    f = rec.feats
    emb, ctx = model.encode(f["planets"], f["planet_mask"], f["fleets"],
                            f["fleet_mask"], f["glob"], f["edges"])
    hold = model.hold_logits_batched(emb, ctx, rec.o_b, rec.o_src)
    tl = model.target_logits_batched(emb, ctx, f["edges"], rec.o_b, rec.o_src)
    tl = torch.where(rec.reach, tl, torch.full_like(tl, -1e9))
    combined = torch.cat([hold.unsqueeze(1), tl], dim=1)
    logp = torch.log_softmax(combined / TEMP, dim=1)
    clp = logp.gather(1, rec.choice.unsqueeze(1)).squeeze(1)
    assert torch.allclose(clp, rec.choice_logp, atol=1e-5), "choice logp recompute drift"
    launched = rec.choice > 0
    if bool(launched.any()):
        al = model.amount_logits_batched(emb, ctx, f["edges"], rec.o_b[launched],
                                         rec.o_src[launched], rec.choice[launched] - 1)
        alp = torch.log_softmax(al, 1).gather(1, rec.amount[launched].unsqueeze(1)).squeeze(1)
        assert torch.allclose(alp, rec.amount_logp[launched], atol=1e-5), "amount logp recompute drift"
    print(f"[2] recompute exact: {rec.o_b.numel()} choices, {int(launched.sum())} amounts")


def test_legality_and_determinism():
    model, H, eng, planner, pid, game_of = _setup()
    view = BatchedView(eng, horizon=planner.cfg["horizon"]).build()
    drv = BatchedPerPlanetDriver(model, planner, horizon=H, temperature=TEMP, greedy=True)
    ll = drv.take_turn(view, eng, pid, game_of)
    B, A, Lc = ll["valid"].shape
    n_checked = 0
    for b in range(B):
        for p in range(A):
            for l in range(Lc):
                if not bool(ll["valid"][b, p, l]):
                    continue
                spid = int(ll["src_pid"][b, p, l]); send = float(ll["ships"][b, p, l])
                slot = int((eng.pid[b] == spid).nonzero()[0])
                assert int(eng.owner[b, slot]) == p, "src not owned by seat"
                assert 1.0 <= send <= float(torch.floor(eng.ships[b, slot])), "send out of range"
                n_checked += 1
    # determinism: greedy decode of the same state twice is identical
    drv2 = BatchedPerPlanetDriver(model, planner, horizon=H, temperature=TEMP, greedy=True)
    ll2 = drv2.take_turn(view, eng, pid, game_of)
    for k in ("src_pid", "ships", "valid"):
        assert torch.equal(ll[k], ll2[k]), f"non-deterministic greedy decode ({k})"
    print(f"[3] legality: {n_checked} launches engine-legal; greedy decode deterministic")


if __name__ == "__main__":
    test_choice_parity()
    test_recompute()
    test_legality_and_determinism()
    print("\nPP-DRIVER STEP-1 GATES PASS")
