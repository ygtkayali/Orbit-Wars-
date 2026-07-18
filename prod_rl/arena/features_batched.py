"""V4.1: batched candidate featurizer — [N, C, F], byte-equal to features.py.

The policy trains in the arena but deploys through production_high's single-game
``score_adjust`` hook (which uses ``prod_rl.features.candidate_features``), so the
batched feature matrix MUST match the single-game one element-for-element given
the same state (gated by verify_features.py). Each column here maps 1:1 to a
column in features.py; see that file for the rationale of each signal.

Input is the planner's ``plan`` locals dict (the score_adjust hook payload) plus
the planner instance (for the cheap-pressure oracle). All tensors carry a leading
lane axis [N]; the candidate axis is C = S*T in the planner's reshape order.
"""
from __future__ import annotations

import math

import torch

from prod_rl.archive.residual.features import FEATURE_DIM   # re-export the dim so model shapes stay shared

_SHIP_LOG = math.log1p(100.0)


def _logn(x):
    return torch.log1p(x.clamp(min=0.0)) / _SHIP_LOG


def candidate_features_batched(planner, loc) -> torch.Tensor:
    """[N, C, F] feature matrix from the batched score_adjust payload."""
    score = loc["score"]                       # [N, C]
    N, C = score.shape
    dt = score.dtype
    d = score.device
    valid = loc["cand_valid"]                  # [N, C] bool
    cand_tgt = loc["cand_tgt"]                 # [N, C] long (planet slot)
    cand_src = loc["cand_src"]
    eta = loc["cand_eta"].to(dt)               # [N, C]
    send = loc["cand_send"].to(dt)
    is_def = loc["cand_is_def"].to(dt)
    pid = loc["pid"]                           # [N]
    owner = loc["owner"]                       # [N, P] owner_abs
    ships0 = loc["ships"].to(dt)               # [N, P]
    prod = loc["prod"].to(dt)
    H = int(loc["H"])
    P = owner.shape[1]
    pidL = pid.view(N, 1)

    # floor_margin = (sizes - floor_at) in candidate order (same reshape as plan)
    floor_margin = (loc["sizes"] - loc["floor_at"]).reshape(N, C).to(dt)

    g1 = lambda t, idx: t.gather(1, idx)       # [N,P]-> [N,C]
    tgt_owner = g1(owner, cand_tgt)
    tgt_enemy = (tgt_owner >= 0) & (tgt_owner != pidL)
    expo = loc.get("expo")
    exp_at_tgt = (g1(expo.to(dt), cand_tgt) if expo is not None
                  else torch.zeros(N, C, dtype=dt, device=d))

    cols = [
        torch.where(valid, score, torch.zeros_like(score)),
        _logn(send),
        floor_margin / 100.0,
        is_def,
        tgt_enemy.to(dt),
        exp_at_tgt / 100.0,
        g1(prod, cand_tgt) / 5.0,
        _logn(g1(ships0, cand_src)),
    ]

    # --- dynamics block: inbound buckets + do-nothing pre-combat projection ----
    # features.py reads status.arrivals_by_owner = [P, H+1, A] (index k == step k,
    # index 0 empty); the view's fleet_buckets is that with the step-0 frame
    # dropped. Prepend it back so k_arr indexes identically (else off-by-one step).
    buckets = loc["buckets"].to(dt)             # [N, P, H, A]
    A = buckets.shape[-1]
    arr = torch.cat([torch.zeros_like(buckets[:, :, :1]), buckets], dim=2)  # [N,P,H+1,A]
    H_arr = arr.shape[2]
    k_arr = (eta.clamp(min=1.0, max=float(H_arr)).ceil().long() - 1).clamp(0, H_arr - 1)
    cum = arr.cumsum(dim=2)                      # [N, P, H+1, A]
    cum_tgt = cum.gather(1, cand_tgt.view(N, C, 1, 1).expand(N, C, H_arr, A))
    at_arr = cum_tgt.gather(2, k_arr.view(N, C, 1, 1).expand(N, C, 1, A)).squeeze(2)  # [N,C,A]
    fr_tgt = at_arr.gather(2, pid.view(N, 1, 1).expand(N, C, 1)).squeeze(2)
    en_tgt = at_arr.sum(dim=-1) - fr_tgt
    total = cum[:, :, -1, :]                    # [N, P, A] inbound over full horizon
    cum_src = total.gather(1, cand_src.view(N, C, 1).expand(N, C, A))
    fr_src = cum_src.gather(2, pid.view(N, 1, 1).expand(N, C, 1)).squeeze(2)
    en_src = cum_src.sum(dim=-1) - fr_src

    pre_s = loc["pre_s"].to(dt)                 # [N, P, H+1]
    pre_o = loc["pre_o"]
    Hs = pre_s.shape[-1]
    ks = k_arr.clamp(0, Hs - 1)
    def_at = pre_s.gather(1, cand_tgt.view(N, C, 1).expand(N, C, Hs)).gather(
        2, ks.view(N, C, 1)).squeeze(2)         # [N, C]
    own_at = pre_o.gather(1, cand_tgt.view(N, C, 1).expand(N, C, Hs)).gather(
        2, ks.view(N, C, 1)).squeeze(2)
    own_mine = (own_at == pidL).to(dt)
    own_enemy = ((own_at >= 0) & (own_at != pidL)).to(dt)
    growth = def_at - g1(ships0, cand_tgt)

    step_lane = loc["view"].step0[loc["gl"]].to(dt)        # [N]
    phase = (step_lane / 500.0).view(N, 1).expand(N, C)
    cols += [
        _logn(fr_tgt), _logn(en_tgt), _logn(def_at), own_mine, own_enemy,
        growth / 100.0, _logn(fr_src), _logn(en_src),
        eta / max(1.0, float(H)), phase,
    ]

    # --- pressure block (reachable enemy/friendly mass) -----------------------
    cross = loc["cross"]; alive0 = loc["alive0"]; K_eta = loc["K_eta"]
    ep = planner._cheap_pressure(cross, ships0, owner, alive0, pid, K_eta, friendly=False)
    fp = planner._cheap_pressure(cross, ships0, owner, alive0, pid, K_eta, friendly=True)
    cols += [
        _logn(g1(ep, cand_tgt)),
        _logn(g1(fp, cand_tgt)),
        (g1(fp, cand_tgt) - g1(ep, cand_tgt)) / 100.0,
        _logn(g1(ep, cand_src)),
    ]

    out = torch.stack(cols, dim=-1)             # [N, C, F]
    assert out.shape[-1] == FEATURE_DIM, (out.shape[-1], FEATURE_DIM)
    return torch.where(valid.view(N, C, 1), out, torch.zeros_like(out))
