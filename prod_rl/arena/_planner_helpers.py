"""Batched planner helper passes (bound as BatchedPlanner methods).

Each mirrors a sourced single-game function exactly (see V3_NOTES.md):
garrison recurrence + flow terms (garrison_launch.py), exposure pressure
(planner_core), objective front hysteresis (objective.py), regroup
(planner_core._plan_regroup), cheap pressure (main.cheap_enemy_pressure),
duplicate disambiguation (movement_step).
"""
from __future__ import annotations

import torch
from torch import Tensor

from .movement_view import fleet_speed_f32

CENTER = 50.0
NEG_INF = float("-inf")
WEDGE_ETA, SUPPORT_ETA, SUSTAIN_K = 15.0, 20.0, 0.1
SWITCH_MARGIN, SWITCH_PERSIST = 1.4, 3


def _per_step_survivor(arr: Tensor):
    A = arr.shape[-1]
    if A >= 2:
        top2 = arr.topk(k=2, dim=-1)
        top_s, sec_s = top2.values[..., 0], top2.values[..., 1]
        top_o = top2.indices[..., 0].long()
    else:
        top_s, top_o = arr.max(dim=-1)
        sec_s = torch.zeros_like(top_s)
        top_o = top_o.long()
    tied = top_s == sec_s
    surv = torch.where(tied, torch.zeros_like(top_s), (top_s - sec_s).clamp(min=0.0))
    return top_o, surv


def _recurrence(self, init_owner, init_ships, prod, alive, arrivals):
    """[N,R] rows: walk production->combat for k=1..H. Returns 4x [N,R,H+1]."""
    H = arrivals.shape[2]
    oo = torch.empty(*init_owner.shape, H + 1, dtype=init_owner.dtype,
                     device=init_owner.device)
    ss = torch.empty(*init_ships.shape, H + 1, dtype=init_ships.dtype,
                     device=init_ships.device)
    po, ps = torch.empty_like(oo), torch.empty_like(ss)
    oo[..., 0] = init_owner; ss[..., 0] = init_ships
    po[..., 0] = init_owner; ps[..., 0] = init_ships
    so, sv = _per_step_survivor(arrivals)                       # [N,R,H]
    st_o, st_s = init_owner.clone(), init_ships.clone()
    for k in range(1, H + 1):
        a_b, a_n = alive[..., k - 1], alive[..., k]
        st_s = st_s + torch.where(a_b & (st_o >= 0), prod, torch.zeros_like(prod))
        po[..., k] = torch.where(a_n, st_o, torch.full_like(st_o, -1))
        ps[..., k] = torch.where(a_n, st_s, torch.zeros_like(st_s))
        s_o, s_s = so[..., k - 1], sv[..., k - 1]
        hc = (s_s > 0.0) & a_n
        same = st_o == s_o
        diff = st_s - s_s
        wins = (~same) & (diff < 0.0)
        st_s = torch.where(hc, torch.where(same, st_s + s_s, diff.abs()), st_s)
        st_o = torch.where(hc & wins, s_o, st_o)
        st_o = torch.where(a_n, st_o, torch.full_like(st_o, -1))
        st_s = torch.where(a_n, st_s, torch.zeros_like(st_s))
        oo[..., k] = st_o; ss[..., k] = st_s
    return oo, ss, po, ps


def _flow_terms(self, owner, pre_o, pre_s, arr_full, prod, alive):
    """[N,R,...] -> (produced, combat_lost) [N,R,A]."""
    A = arr_full.shape[-1]
    H = owner.shape[-1] - 1
    dt = pre_s.dtype
    a_idx = torch.arange(A, device=owner.device)
    producing = owner[..., :H]
    amount = prod.unsqueeze(-1) * alive[..., :H].to(dt)
    oh = producing.unsqueeze(-1) == a_idx
    produced = (amount.unsqueeze(-1) * oh.to(dt)).sum(dim=-2)
    arr_k = arr_full[..., 1:, :]
    so, sv = _per_step_survivor(arr_k)
    survived = torch.where(a_idx == so.unsqueeze(-1), sv.unsqueeze(-1),
                           torch.zeros_like(sv).unsqueeze(-1))
    att_lost = (arr_k - survived).clamp(min=0.0)
    p_o, p_s = pre_o[..., 1:], pre_s[..., 1:]
    fights = (sv > 0.0) & (so != p_o) & (so >= 0)
    g_loss = torch.where(fights, torch.minimum(p_s, sv), torch.zeros_like(p_s))
    is_sv = (a_idx == so.unsqueeze(-1)) & fights.unsqueeze(-1)
    is_pr = (a_idx == p_o.unsqueeze(-1)) & fights.unsqueeze(-1) & (p_o >= 0).unsqueeze(-1)
    g_lost = g_loss.unsqueeze(-1) * (is_sv.to(dt) + is_pr.to(dt))
    return produced, (att_lost + g_lost).sum(dim=-2)


def _exposure(self, x, y, ships, prod, enemy, K_eta):
    """planner_core.exposure_pressure, batched. [N,P]."""
    N, _, P = x.shape
    H = max(1, min(int(K_eta), x.shape[1] - 1))
    X, Y = x[:, :H + 1], y[:, :H + 1]
    dx = X.unsqueeze(3) - X.unsqueeze(2)                       # [N,H+1,Pe,Pb]
    dy = Y.unsqueeze(3) - Y.unsqueeze(2)
    dmat = torch.sqrt((dx * dx + dy * dy).clamp(min=0.0))
    d0 = dmat[:, 0]
    min_d, amin = dmat[:, 1:].min(dim=1)
    min_t = (amin + 1).to(x.dtype)
    closing = min_d < d0
    strength = ships.unsqueeze(2) + prod.unsqueeze(2) * min_t   # [N,Pe,Pb]
    speed = fleet_speed_f32(strength.clamp(min=1.0))
    tt = torch.ceil(min_d / speed.clamp(min=1e-6))
    gate = enemy.unsqueeze(2) & closing & (min_d >= 1.0) & (tt > 0)
    contrib = torch.where(gate, strength / tt.clamp(min=1.0), torch.zeros_like(strength))
    return contrib.sum(dim=1)


def _cheap_pressure(self, cross, ships, owner, alive0, pid, K_eta, friendly):
    """main.cheap_enemy_pressure (optionally friendly mass). [N,P]."""
    N, _, P, _ = cross.shape
    d0 = cross[:, 0]                                            # [N, Psrc, Ptgt]
    speeds = fleet_speed_f32(ships.clamp(min=1e-6))
    reach = (speeds.unsqueeze(2) * float(K_eta)).clamp(min=1e-6)
    if friendly:
        mass = alive0 & (owner == pid.view(N, 1))
    else:
        mass = alive0 & (owner >= 0) & (owner != pid.view(N, 1))
    eye = torch.eye(P, dtype=torch.bool, device=cross.device).unsqueeze(0)
    valid = mass.unsqueeze(2) & alive0.unsqueeze(1) & ~eye
    decay = (1.0 - d0 / reach).clamp(min=0.0)        # reach already [N,P,1]
    contrib = torch.where(valid, ships.unsqueeze(2) * decay, torch.zeros_like(decay))
    return contrib.sum(dim=1)


def _objective(self, score_st, cand_tgt, cand_is_def, tgt_idx, cross, ships,
               prod, owner, alive0, me, enemy, neutral, expo, ids, P):
    """objective.select_front, batched with per-lane tensor state.

    Returns wedge membership per candidate [N, C] (committed-front targets).
    """
    N, S, T = score_st.shape
    d = score_st.device
    dt = score_st.dtype
    # per-target best flow -> per-planet (zeros init, amax incl. self)
    best_short = score_st.amax(dim=1)                           # [N, T]
    best_short = torch.where(torch.isfinite(best_short), best_short,
                             torch.zeros_like(best_short))
    ptf = torch.zeros(N, P, dtype=dt, device=d)
    ptf.scatter_reduce_(1, tgt_idx, best_short, reduce="amax", include_self=True)

    dist0 = cross[:, 0]                                        # [N, P, P]
    speed = fleet_speed_f32(ships.clamp(min=1.0)).unsqueeze(2)
    eta = torch.ceil(dist0 / speed.clamp(min=1e-6))            # [N, Pa, Pt]
    attackable = enemy | neutral
    wedge = (eta <= WEDGE_ETA) & attackable.unsqueeze(1) & alive0.unsqueeze(1)
    enemy_wedge = (wedge & enemy.unsqueeze(1)).any(dim=2)      # [N, Pa]
    flow = ptf.clamp(min=0.0)
    prox = 1.0 / (1.0 + eta)
    value = (wedge.to(dt) * prox * flow.unsqueeze(1)).sum(dim=2)
    support = (eta <= SUPPORT_ETA) & me.unsqueeze(2) & alive0.unsqueeze(2)
    backing = (support.to(dt) * prod.unsqueeze(2)).sum(dim=1)  # [N, Pa]
    sustain = backing / (1.0 + SUSTAIN_K * expo)
    valid_a = me & alive0 & enemy_wedge
    front = torch.where(valid_a, value * (1.0 + sustain),
                        torch.full_like(value, NEG_INF))

    any_valid = torch.isfinite(front).any(dim=1)               # [N]
    best_a = front.argmax(dim=1)                                # first-max on CPU
    best_sc = front.gather(1, best_a.unsqueeze(1)).squeeze(1)
    best_id = ids.gather(1, best_a.unsqueeze(1)).squeeze(1)

    # current anchor slot per lane (-1 if gone)
    a_match = ids == self.obj_anchor.view(N, 1)
    has_anchor = (self.obj_anchor >= 0) & a_match.any(dim=1)
    a_slot = a_match.to(torch.int64).argmax(dim=1)
    held_ew = torch.where(has_anchor,
                          enemy_wedge.gather(1, a_slot.unsqueeze(1)).squeeze(1),
                          torch.zeros(N, dtype=torch.bool, device=d))

    adopt = any_valid & (~has_anchor | ~held_ew)
    keep = any_valid & ~adopt
    cur_sc = torch.where(keep, front.gather(1, a_slot.unsqueeze(1)).squeeze(1),
                         torch.zeros(N, dtype=dt, device=d))
    challenge = keep & (best_a != a_slot) & (best_sc > cur_sc * SWITCH_MARGIN)
    same_chal = challenge & (best_id == self.challenger)
    self.streak = torch.where(same_chal, self.streak + 1,
                              torch.where(challenge, torch.ones_like(self.streak),
                                          torch.zeros_like(self.streak)))
    self.challenger = torch.where(challenge, best_id,
                                  torch.full_like(self.challenger, -1))
    promote = challenge & (self.streak >= SWITCH_PERSIST)
    adopt_now = adopt | promote
    self.obj_anchor = torch.where(adopt_now, best_id, self.obj_anchor)
    self.obj_committed = torch.where(adopt_now, torch.zeros_like(self.obj_committed),
                                     self.obj_committed)
    self.challenger = torch.where(promote, torch.full_like(self.challenger, -1),
                                  self.challenger)
    self.streak = torch.where(promote, torch.zeros_like(self.streak), self.streak)
    self.obj_committed = torch.where(keep, self.obj_committed + 1, self.obj_committed)
    # clear when nothing valid
    self.obj_anchor = torch.where(any_valid, self.obj_anchor,
                                  torch.full_like(self.obj_anchor, -1))
    self.challenger = torch.where(any_valid, self.challenger,
                                  torch.full_like(self.challenger, -1))
    self.streak = torch.where(any_valid, self.streak, torch.zeros_like(self.streak))

    # wedge of committed anchor (recompute slot post-adopt)
    a_match2 = ids == self.obj_anchor.view(N, 1)
    has2 = (self.obj_anchor >= 0) & a_match2.any(dim=1)
    a_slot2 = a_match2.to(torch.int64).argmax(dim=1)
    wedge_committed = torch.where(
        has2.view(N, 1), wedge.gather(1, a_slot2.view(N, 1, 1).expand(N, 1, P)).squeeze(1),
        torch.zeros(N, P, dtype=torch.bool, device=d))
    wedge_c = wedge_committed.gather(1, cand_tgt) & ~cand_is_def
    return wedge_c


def _regroup(self, x, y, radii, alive0, is_comet, me, ships, leftover,
             g_owner, g_ships, cross, owner, pid, cfg, H, K_eta):
    """planner_core._plan_regroup, batched. Returns [N,S] entry tensors."""
    N, P = ships.shape
    d = ships.device
    from .planner_batch import candidate_indices, stable_argmax
    min_send = cfg["min_send"]
    src_mask = me & alive0 & (leftover >= min_send)
    S = min(cfg["regroup_S"], P)
    src_idx, src_exists = candidate_indices(leftover, src_mask, S)
    lo = leftover.gather(1, src_idx)
    orig = ships.gather(1, src_idx)
    drain = self._safe_drain(g_owner, g_ships, src_idx, ships, pid, H)
    committed = (orig - lo).clamp(min=0.0)
    cap = torch.minimum(lo, (drain - committed).clamp(min=0.0)).floor()
    can_send = src_exists & (cap >= min_send)

    press = self._cheap_pressure(cross, ships, owner, alive0, pid, K_eta,
                                 friendly=False)
    dst_mask = me & alive0 & ~is_comet
    T = min(cfg["regroup_T"], P)
    dst_idx, dst_exists = candidate_indices(press, dst_mask, T)

    sizes = cap.unsqueeze(2).expand(N, S, T)
    reach = self._reachable(x, y, radii, src_idx, dst_idx, sizes,
                            K_eta=cfg["regroup_time"])
    angle, eta, viable = self._aim(x, y, radii, alive0, src_idx, dst_idx,
                                   sizes, H, screen_mask=reach)
    viable &= reach

    sp = press.gather(1, src_idx).unsqueeze(2)
    dp = press.gather(1, dst_idx).unsqueeze(1)
    gap = dp - sp
    H_axis = g_owner.shape[-1]
    dst_owner = g_owner.gather(1, dst_idx.unsqueeze(-1).expand(N, T, H_axis))
    k = torch.ceil(eta).clamp(min=0, max=H_axis - 1).long()     # [N,S,T]
    o_at_k = dst_owner.unsqueeze(1).expand(N, S, T, H_axis).gather(
        -1, k.unsqueeze(-1)).squeeze(-1)
    still_mine = o_at_k == pid.view(N, 1, 1)
    valid = (viable & still_mine
             & (src_idx.unsqueeze(2) != dst_idx.unsqueeze(1))
             & (gap > cfg["regroup_delta"])
             & (eta <= cfg["regroup_time"])
             & can_send.unsqueeze(2) & dst_exists.unsqueeze(1))
    sc = torch.where(valid, gap - 1e-3 * eta, torch.full_like(gap, NEG_INF))
    best_t = stable_argmax(sc)                                   # [N,S]
    best_sc = sc.gather(2, best_t.unsqueeze(2)).squeeze(2)
    bv = torch.isfinite(best_sc)
    nar = torch.arange(N, device=d).view(N, 1).expand(N, S)
    sar = torch.arange(S, device=d).view(1, S).expand(N, S)
    best_dst = dst_idx.gather(1, best_t)
    best_angle = angle[nar, sar, best_t]
    return (src_idx, best_dst,
            torch.where(bv, cap, torch.zeros_like(cap)),
            torch.where(bv, best_angle, torch.zeros_like(best_angle)),
            bv)


def _disambiguate(self, e_src, e_angle, e_send, e_valid):
    """movement_step.disambiguate_duplicate_launches: k-th dup of
    (src, angle, ships) among EARLIER valid entries gets angle += k*1e-5."""
    N, L = e_src.shape
    same = ((e_src.unsqueeze(2) == e_src.unsqueeze(1))
            & (e_angle.unsqueeze(2) == e_angle.unsqueeze(1))
            & (e_send.unsqueeze(2) == e_send.unsqueeze(1))
            & e_valid.unsqueeze(2) & e_valid.unsqueeze(1))
    earlier = torch.arange(L, device=e_src.device)
    tri = earlier.view(1, L) < earlier.view(L, 1)                # j < i
    dup_count = (same & tri.unsqueeze(0)).sum(dim=2).to(e_angle.dtype)
    return e_angle + dup_count * 1.0e-5
