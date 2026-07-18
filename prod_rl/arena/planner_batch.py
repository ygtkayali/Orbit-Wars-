"""V3: batched production_high planner over BatchedView.

Plans for N lanes (= game x seat pairs) simultaneously, reproducing
plan_lite_waves + payload emission move-for-move (see V3_NOTES.md for the
sourced spec and verify_planner.py for the gate).

Conventions: float32 everywhere; per-lane tensors carry leading [N]; planet
axis is the view's obs-order slot space; every tie-break is a stable sort /
lowest-index argmax, mirroring planner_core's device-stable selection.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from .movement_view import BatchedView, fleet_speed_f32

CENTER = 50.0
BOARD = 100.0
SUN_RADIUS = 10.0
LAUNCH_OFF = 0.1
HIT_OFF = 0.0
FP_ITERS = 6
NEG_INF = float("-inf")
BIG = 1e30

CONFIG_2P = dict(horizon=18, S_cap=12, n_attack=12, n_def=4, W=6, roi=1.5,
                 min_send=4.0, exposure_w=0.1, objective_w=0.4, tail=2.0,
                 weak_boost=0.0, denial_tilt=0.0, regroup_time=7.0,
                 regroup_delta=0.25, regroup_S=6, regroup_T=7)
CONFIG_4P = dict(CONFIG_2P, horizon=13, S_cap=6, n_def=2, regroup_time=6.0,
                 regroup_T=8, weak_boost=0.2, denial_tilt=0.2)
# objective constants
WEDGE_ETA, SUPPORT_ETA, SUSTAIN_K, SWITCH_MARGIN, SWITCH_PERSIST = 15, 20, 0.1, 1.4, 3
STAGE_HANDICAP = 6.0


def stable_topk(values: Tensor, k: int) -> Tensor:
    return torch.argsort(values, dim=-1, descending=True, stable=True)[..., :max(1, k)]


def stable_argmax(scores: Tensor) -> Tensor:
    C = scores.shape[-1]
    is_max = scores == scores.max(dim=-1, keepdim=True).values
    idx = torch.arange(C, device=scores.device).expand_as(scores)
    return torch.where(is_max, idx, torch.full_like(idx, C)).argmin(dim=-1)


def candidate_indices(values: Tensor, mask: Tensor, cap: int):
    """Batched _candidate_indices: [N,P] -> ([N,K] idx, [N,K] exists)."""
    ranked = torch.where(mask, values, torch.full_like(values, NEG_INF))
    idx = stable_topk(ranked, cap)
    return idx, ranked.gather(-1, idx) > NEG_INF


class BatchedPlanner:
    """Stateful (objective hysteresis) batched planner for fixed lanes."""

    def __init__(self, n_lanes: int, players: int, device="cpu",
                 stage_targets: int = 0):
        self.N = n_lanes
        self.A = players
        self.cfg = CONFIG_4P if players >= 4 else CONFIG_2P
        self.stage_targets = int(stage_targets)
        d = torch.device(device)
        self.obj_anchor = torch.full((n_lanes,), -1, dtype=torch.long, device=d)
        self.obj_score = torch.zeros(n_lanes, device=d)
        self.obj_committed = torch.zeros(n_lanes, dtype=torch.long, device=d)
        self.challenger = torch.full((n_lanes,), -1, dtype=torch.long, device=d)
        self.streak = torch.zeros(n_lanes, dtype=torch.long, device=d)

    def reset_lane_state(self, mask: Tensor):
        self.obj_anchor[mask] = -1
        self.obj_score[mask] = 0.0
        self.obj_committed[mask] = 0
        self.challenger[mask] = -1
        self.streak[mask] = 0

    # ------------------------------------------------------------------------
    def plan(self, view: BatchedView, pid: Tensor, game_of: Tensor,
             score_adjust=None, select_fn=None, return_tensors: bool = False):
        """Plan all lanes. pid [N] long, game_of [N] long (lane -> view game).

        Returns LaunchEntries-style padded tensors + emitted moves per lane.
        """
        cfg = self.cfg
        N, A = self.N, self.A
        d = view.x.device
        H = view.H
        K_eta = max(1, min(cfg["horizon"], H))
        W = cfg["W"]

        gl = game_of
        # per-lane gathers of per-game view tensors
        x = view.x[gl]; y = view.y[gl]                       # [N, H+1, P]
        alive_steps = view.alive_by_step[gl]
        P = x.shape[-1]
        ids = view.planet_ids[gl]                            # [N, P]
        owner = view.owner[gl]
        ships = view.ships0[gl]
        prod = view.prod[gl]
        radii = view.radii[gl]
        is_comet = view.is_comet[gl]
        g_owner = view.g_owner[gl]                           # [N, P, H+1]
        g_ships = view.g_ships[gl]
        pre_o = view.g_pre_owner[gl]
        pre_s = view.g_pre_ships[gl]
        buckets = view.fleet_buckets[gl]                     # [N, P, H, A]
        cross = view.cross_dist[gl]                          # [N, K+1, P, P]
        alive0 = view.alive0[gl]
        me = owner == pid.view(N, 1)
        enemy = (owner >= 0) & ~me & alive0
        neutral = (owner == -1) & alive0

        # 1-2. sources
        src_mask = me & alive0 & (ships >= cfg["min_send"])
        src_idx, src_exists = candidate_indices(ships, src_mask, min(cfg["S_cap"], P))
        S = src_idx.shape[1]

        # 3. targets
        attack_mask = (enemy | neutral) & alive0 & ~is_comet
        prox = self._min_dist(cross, alive_steps, src_mask, attack_mask, K_eta)
        pref = torch.where(attack_mask, -prox, torch.full_like(prox, NEG_INF))
        atk_idx, atk_exists = candidate_indices(pref, attack_mask, min(cfg["n_attack"], P))
        R = min(cfg["n_def"], P)
        own_h = g_owner[..., 1:]                              # [N, P, H]
        flips = me.unsqueeze(-1) & (own_h != pid.view(N, 1, 1))
        any_flip = flips.any(dim=-1)
        flip_turn = stable_argmax(flips.to(torch.int64)) + 1   # [N, P]
        urg = prod * (float(H) - flip_turn.to(prod.dtype)).clamp(min=0.0) + ships
        urg = torch.where(any_flip, urg, torch.full_like(urg, NEG_INF))
        def_idx, def_exists = candidate_indices(urg, any_flip, R)
        tgt_idx = torch.cat([atk_idx, def_idx], dim=1)
        tgt_exists = torch.cat([atk_exists, def_exists], dim=1)
        n_pre_stage = tgt_idx.shape[1]
        if self.stage_targets > 0:
            press = self._cheap_pressure(cross, ships, owner, alive0, pid, K_eta,
                                         friendly=False)
            ranked = torch.where(me & alive0, press, torch.full_like(press, NEG_INF))
            st_idx = stable_topk(ranked, min(self.stage_targets, P))
            st_exists = ranked.gather(1, st_idx) > NEG_INF
            dup = (st_idx.unsqueeze(2) == tgt_idx.unsqueeze(1)).any(dim=2)
            st_exists &= ~dup
            tgt_idx = torch.cat([tgt_idx, st_idx], dim=1)
            tgt_exists = torch.cat([tgt_exists, st_exists], dim=1)
        T = tgt_idx.shape[1]
        ar = torch.arange(N, device=d)
        tgt_mine = me.gather(1, tgt_idx)                       # [N, T]

        # 5. drain & sizes
        drain = self._safe_drain(g_owner, g_ships, src_idx, ships, pid, H)
        sizes = drain.floor().unsqueeze(2).expand(N, S, T)

        # 6. floors
        K = min(K_eta, H)
        g_ships_t = g_ships.gather(1, tgt_idx.unsqueeze(-1).expand(N, T, H + 1))
        g_owner_t = g_owner.gather(1, tgt_idx.unsqueeze(-1).expand(N, T, H + 1))
        defenders = g_ships_t[..., 1:K + 1]                    # [N, T, K]
        mine_at_k = g_owner_t[..., 1:K + 1] == pid.view(N, 1, 1)
        floor = torch.where(mine_at_k, torch.ones_like(defenders),
                            (defenders + 1.0).clamp(min=1.0).ceil())

        # 7. reachability
        reach = self._reachable(x, y, radii, src_idx, tgt_idx, sizes, K_eta)

        # 8. aim (screen only reachable candidates — superset of viability)
        angle, eta, viable = self._aim(x, y, radii, alive0, src_idx, tgt_idx,
                                       sizes, H, screen_mask=reach)
        viable &= eta <= float(K_eta)
        viable &= reach

        # 9. floor gate + validity
        k_arr = (eta.clamp(min=1.0, max=float(K)).ceil().long() - 1).clamp(0, K - 1)
        floor_at = floor.unsqueeze(1).expand(N, S, T, K).gather(
            -1, k_arr.unsqueeze(-1)).squeeze(-1)
        src_slot = src_idx.unsqueeze(2).expand(N, S, T)
        tgt_slot = tgt_idx.unsqueeze(1).expand(N, S, T)
        valid = (viable & (sizes >= floor_at) & (sizes >= 1.0)
                 & (src_slot != tgt_slot)
                 & src_exists.unsqueeze(2) & tgt_exists.unsqueeze(1))

        C = S * T
        cand_src = src_slot.reshape(N, C)
        cand_tgt = tgt_slot.reshape(N, C)
        cand_tshort = torch.arange(T, device=d).view(1, 1, T).expand(N, S, T).reshape(N, C)
        cand_send = torch.where(valid, sizes, torch.zeros_like(sizes)).reshape(N, C)
        cand_angle = angle.reshape(N, C)
        cand_eta = torch.where(valid, eta, torch.ones_like(eta)).reshape(N, C)
        cand_valid = valid.reshape(N, C)
        cand_is_def = tgt_mine.gather(1, cand_tshort)

        # 10. flow score
        score = self._flow_score(
            cand_src, cand_tgt, cand_send, cand_eta, cand_valid, pid,
            g_owner, g_ships, pre_o, pre_s, buckets, prod, alive_steps,
            owner, ships, cfg)
        score = torch.where(cand_valid, score, torch.full_like(score, NEG_INF))

        # 11. exposure
        if cfg["exposure_w"] > 0:
            expo = self._exposure(x, y, ships, prod, enemy, K_eta)    # [N, P]
            pen = torch.where(cand_is_def, torch.zeros_like(score),
                              cfg["exposure_w"] * expo.gather(1, cand_tgt))
            score = score - pen
        else:
            expo = torch.zeros(N, P, device=d)

        # 12. objective
        if cfg["objective_w"] > 0:
            wedge_c = self._objective(score.view(N, S, T), cand_tgt, cand_is_def,
                                      tgt_idx, cross, ships, prod, owner, alive0,
                                      me, enemy, neutral, expo, ids, P)
            boost = torch.where(wedge_c & (score > 0), score * cfg["objective_w"],
                                torch.zeros_like(score))
            score = score + boost

        # 13. staging handicap + hook
        if self.stage_targets > 0 and T > n_pre_stage:
            is_stage = cand_tshort >= n_pre_stage
            score = torch.where(is_stage & torch.isfinite(score),
                                score - STAGE_HANDICAP, score)
        if score_adjust is not None:
            score = score_adjust(self, locals())

        # 14. greedy
        w_src = torch.zeros(N, W, dtype=torch.long, device=d)
        w_tgt = torch.zeros(N, W, dtype=torch.long, device=d)
        w_send = torch.zeros(N, W, device=d)
        w_angle = torch.zeros(N, W, device=d)
        w_eta = torch.ones(N, W, device=d)
        w_active = torch.zeros(N, W, dtype=torch.bool, device=d)
        taken = ~tgt_exists                                     # [N, T]
        used_src = torch.zeros(N, P, dtype=torch.bool, device=d)
        defended = torch.zeros(N, P, dtype=torch.bool, device=d)
        budget = ships.clone()
        lane_done = torch.zeros(N, dtype=torch.bool, device=d)
        for w in range(W):
            m = (torch.isfinite(score) & ~taken.gather(1, cand_tshort)
                 & (cand_send <= budget.gather(1, cand_src))
                 & ~used_src.gather(1, cand_tgt)
                 & ~(defended.gather(1, cand_src) & cand_valid))
            masked = torch.where(m, score, torch.full_like(score, NEG_INF))
            best = stable_argmax(masked)                        # [N]
            best_sc = masked.gather(1, best.unsqueeze(1)).squeeze(1)
            fire = (~lane_done) & torch.isfinite(best_sc) & (best_sc > cfg["roi"])
            if select_fn is not None:
                fire, best = select_fn(self, masked, fire, best, w)
            lane_done |= ~fire
            sel_src = cand_src.gather(1, best.unsqueeze(1)).squeeze(1)
            sel_tgt = cand_tgt.gather(1, best.unsqueeze(1)).squeeze(1)
            sel_send = cand_send.gather(1, best.unsqueeze(1)).squeeze(1)
            w_src[:, w] = torch.where(fire, sel_src, torch.zeros_like(sel_src))
            w_tgt[:, w] = torch.where(fire, sel_tgt, torch.zeros_like(sel_tgt))
            w_send[:, w] = torch.where(fire, sel_send, torch.zeros_like(sel_send))
            w_angle[:, w] = torch.where(
                fire, cand_angle.gather(1, best.unsqueeze(1)).squeeze(1),
                torch.zeros_like(sel_send))
            w_eta[:, w] = torch.where(
                fire, cand_eta.gather(1, best.unsqueeze(1)).squeeze(1),
                torch.ones_like(sel_send))
            w_active[:, w] = fire
            # bookkeeping
            deb = torch.zeros_like(budget)
            deb.scatter_add_(1, sel_src.unsqueeze(1),
                             torch.where(fire, sel_send, torch.zeros_like(sel_send)).unsqueeze(1))
            budget = (budget - deb).clamp(min=0.0)
            sel_short = cand_tshort.gather(1, best.unsqueeze(1)).squeeze(1)
            taken[ar, sel_short] |= fire
            used_src[ar, sel_src] |= fire
            sel_def = cand_is_def.gather(1, best.unsqueeze(1)).squeeze(1)
            defended[ar, sel_tgt] |= fire & sel_def

        # 15. regroup
        r_src, r_tgt, r_send, r_angle, r_valid = self._regroup(
            x, y, radii, alive0, is_comet, me, ships, budget, g_owner, g_ships,
            cross, owner, pid, cfg, H, K_eta)

        # 16-17. entries -> per-lane moves
        e_src = torch.cat([w_src, r_src], dim=1)
        e_send = torch.cat([w_send, r_send], dim=1)
        e_angle = torch.cat([w_angle, r_angle], dim=1)
        e_valid = torch.cat([w_active, r_valid], dim=1)
        e_angle = self._disambiguate(e_src, e_angle, e_send, e_valid)
        src_pid = ids.gather(1, e_src)
        if return_tensors:
            return self._launch_tensors(
                src_pid, e_angle, e_send, e_valid, pid, game_of)
        return self._launch_lists(src_pid, e_angle, e_send, e_valid)

    def _launch_tensors(self, src_pid, angle, send, valid, pid, game_of):
        """Return padded launch tensors [B,A,L] without host sync."""
        A = self.A
        B = max(1, src_pid.shape[0] // A)
        L = src_pid.shape[1]
        shape = (B, A, L)
        out_src = torch.zeros(shape, dtype=torch.long, device=src_pid.device)
        out_angle = torch.zeros(shape, dtype=angle.dtype, device=angle.device)
        out_send = torch.zeros(shape, dtype=send.dtype, device=send.device)
        out_valid = torch.zeros(shape, dtype=torch.bool, device=valid.device)
        out_src[game_of, pid] = src_pid
        out_angle[game_of, pid] = angle
        out_send[game_of, pid] = send
        out_valid[game_of, pid] = valid & (send >= 1.0)
        return {"src_pid": out_src, "angle": out_angle,
                "ships": out_send, "valid": out_valid}

    def _launch_lists(self, src_pid, angle, send, valid):
        N = src_pid.shape[0]
        L = src_pid.shape[1]
        # Pull to host once (.tolist()) so move emission does no per-element
        # device sync — matters on CUDA where each .item() is a stall.
        pid_of = src_pid.tolist()
        ang = angle.tolist(); snd = send.tolist(); val = valid.tolist()
        moves = []
        for n in range(N):
            mv = []
            for l in range(L):
                if val[n][l] and snd[n][l] >= 1.0:
                    mv.append([int(pid_of[n][l]), float(ang[n][l]), int(snd[n][l])])
            moves.append(mv)
        return moves

    # -- helper passes (each mirrors the sourced single-game function) ----------
    def _min_dist(self, cross, alive_steps, src_mask, tgt_mask, K_eta):
        K = min(K_eta, cross.shape[1] - 1)
        c = cross[:, 1:K + 1].clone()                          # [N, K, P, P]
        c.masked_fill_(~alive_steps[:, 1:K + 1].unsqueeze(2), float("inf"))
        c.masked_fill_(~src_mask.unsqueeze(1).unsqueeze(3), float("inf"))
        c.masked_fill_(~tgt_mask.unsqueeze(1).unsqueeze(2), float("inf"))
        best = c.amin(dim=(1, 2))
        return torch.where(torch.isfinite(best), best, torch.zeros_like(best))

    def _safe_drain(self, g_owner, g_ships, src_idx, ships, pid, H):
        N, S = src_idx.shape
        tr_s = g_ships.gather(1, src_idx.unsqueeze(-1).expand(N, S, H + 1))[..., 1:]
        tr_o = g_owner.gather(1, src_idx.unsqueeze(-1).expand(N, S, H + 1))[..., 1:]
        held = (tr_o == pid.view(N, 1, 1)) & (tr_s > 0.0)
        cap = torch.where(held, tr_s, torch.full_like(tr_s, float("inf")))
        slack = cap.min(dim=-1).values
        cur = ships.gather(1, src_idx)
        return torch.minimum(slack, cur).clamp(min=0.0)

    def _reachable(self, x, y, radii, src_idx, tgt_idx, sizes, K_eta):
        N, S = src_idx.shape
        T = tgt_idx.shape[1]
        K = max(1, min(x.shape[1] - 1, int(math.ceil(float(K_eta)))))
        sx = x[:, 0].gather(1, src_idx).view(N, S, 1, 1)
        sy = y[:, 0].gather(1, src_idx).view(N, S, 1, 1)
        tx = x[:, :K + 1].gather(2, tgt_idx.unsqueeze(1).expand(N, K + 1, T))
        ty = y[:, :K + 1].gather(2, tgt_idx.unsqueeze(1).expand(N, K + 1, T))
        axx, ayy = tx[:, :K].unsqueeze(1), ty[:, :K].unsqueeze(1)     # [N,1,K,T]
        bxx, byy = tx[:, 1:].unsqueeze(1), ty[:, 1:].unsqueeze(1)
        abx, aby = bxx - axx, byy - ayy
        apx, apy = sx - axx, sy - ayy
        den = (abx * abx + aby * aby).clamp(min=1e-12)
        u = ((apx * abx + apy * aby) / den).clamp(0.0, 1.0)
        cx, cy = axx + u * abx, ayy + u * aby
        seg = torch.sqrt(((sx - cx) ** 2 + (sy - cy) ** 2).clamp(min=0.0))
        sr = radii.gather(1, src_idx).view(N, S, 1, 1)
        tr = radii.gather(1, tgt_idx).view(N, 1, 1, T)
        surf = (seg - (sr + tr + (LAUNCH_OFF + HIT_OFF))).clamp(min=0.0)
        kv = torch.arange(1, K + 1, device=x.device, dtype=x.dtype).view(1, 1, K, 1)
        ratio = surf / kv
        ratio = torch.where(kv <= float(K_eta), ratio, torch.full_like(ratio, float("inf")))
        min_ratio = ratio.amin(dim=2)                                 # [N,S,T]
        speed = fleet_speed_f32(sizes.clamp(min=1.0))
        ok = min_ratio <= speed * (1.0 + 1e-4)
        return ok & (src_idx.unsqueeze(2) != tgt_idx.unsqueeze(1))

    def _aim(self, x, y, radii, alive0, src_idx, tgt_idx, sizes, H, screen_mask=None):
        N, S = src_idx.shape
        T = tgt_idx.shape[1]
        dt = x.dtype
        d = x.device
        P = x.shape[-1]
        ST = S * T
        # Per-source / per-target base quantities (small: [N,S], [N,T]). Fleet
        # speed is constant across targets (sizes broadcasts the per-source drain).
        sx_s = x[:, 0].gather(1, src_idx); sy_s = y[:, 0].gather(1, src_idx)   # [N,S]
        sr_s = radii.gather(1, src_idx)
        speed_s = fleet_speed_f32(sizes[:, :, 0].clamp(min=1.0)).clamp(min=1e-6)
        t0x_t = x[:, 0].gather(1, tgt_idx); t0y_t = y[:, 0].gather(1, tgt_idx)  # [N,T]
        t1x_t = x[:, 1].gather(1, tgt_idx); t1y_t = y[:, 1].gather(1, tgt_idx)
        tr_t = radii.gather(1, tgt_idx)
        R_t = torch.sqrt(((t0x_t - CENTER) ** 2 + (t0y_t - CENTER) ** 2).clamp(min=0.0))
        a0_t = torch.atan2(t0y_t - CENTER, t0x_t - CENTER)
        a1_t = torch.atan2(t1y_t - CENTER, t1x_t - CENTER)
        om_t = torch.atan2(torch.sin(a1_t - a0_t), torch.cos(a1_t - a0_t))
        # Active-gating: only candidates in screen_mask (= reachability, a strict
        # superset of viability) can be viable. Compact to those [N,M] and run
        # BOTH the aim fixed-point and the heavy [N,M,H,P] swept-hit on
        # M = max-reachable instead of S*T (production_high active-gating;
        # per-candidate independent so results are identical). Non-screened ->
        # eta=inf, viable=False, angle=0 (never fired).
        if screen_mask is None:
            screen_mask = torch.ones(N, S, T, dtype=torch.bool, device=d)
        sm = (screen_mask & (src_idx.unsqueeze(2) != tgt_idx.unsqueeze(1))).reshape(N, ST)
        M = max(1, int(sm.sum(dim=1).max()))
        order = torch.argsort(sm.to(torch.int8), dim=1, descending=True, stable=True)
        cidx = order[:, :M]                                            # [N,M] flat (s,t)
        cvalid = sm.gather(1, cidx)                                    # [N,M]
        s_of = cidx // T; t_of = cidx % T                             # [N,M]
        sx = sx_s.gather(1, s_of); sy = sy_s.gather(1, s_of); sr = sr_s.gather(1, s_of)
        speed = speed_s.gather(1, s_of)                               # [N,M]
        t0x = t0x_t.gather(1, t_of); t0y = t0y_t.gather(1, t_of)
        tr = tr_t.gather(1, t_of); R = R_t.gather(1, t_of)
        a0 = a0_t.gather(1, t_of); om = om_t.gather(1, t_of)
        mtgt = tgt_idx.gather(1, t_of).to(dt)                         # [N,M] target slot
        gap = sr + LAUNCH_OFF + tr + HIT_OFF
        d0 = torch.sqrt(((t0x - sx) ** 2 + (t0y - sy) ** 2).clamp(min=0.0))
        t_st = ((d0 - gap) / speed).clamp(min=0.0, max=float(H))
        for _ in range(FP_ITERS):
            angp = a0 + om * t_st
            txp = CENTER + R * torch.cos(angp)
            typ = CENTER + R * torch.sin(angp)
            dd = torch.sqrt(((txp - sx) ** 2 + (typ - sy) ** 2).clamp(min=0.0))
            t_st = ((dd - gap) / speed).clamp(min=0.0, max=float(H))
        angp = a0 + om * t_st
        txp = CENTER + R * torch.cos(angp)
        typ = CENTER + R * torch.sin(angp)
        angle_m = torch.atan2(typ - sy, txp - sx)                     # [N,M]
        mca = torch.cos(angle_m); msa = torch.sin(angle_m)
        mlx = sx + mca * (sr + LAUNCH_OFF); mly = sy + msa * (sr + LAUNCH_OFF)
        msp = speed

        k = torch.arange(H + 1, device=d, dtype=dt)
        fx = mlx.unsqueeze(-1) + mca.unsqueeze(-1) * msp.unsqueeze(-1) * k    # [N,M,H+1]
        fy = mly.unsqueeze(-1) + msa.unsqueeze(-1) * msp.unsqueeze(-1) * k
        f0x, f0y = fx[..., :-1], fy[..., :-1]
        f1x, f1y = fx[..., 1:], fy[..., 1:]
        pox = x[:, :-1, :].unsqueeze(1)                                # [N,1,H,P]
        poy = y[:, :-1, :].unsqueeze(1)
        pnx = x[:, 1:, :].unsqueeze(1)
        pny = y[:, 1:, :].unsqueeze(1)
        d0x = f0x.unsqueeze(-1) - pox                                  # [N,M,H,P]
        d0y = f0y.unsqueeze(-1) - poy
        dvx = (f1x - f0x).unsqueeze(-1) - (pnx - pox)
        dvy = (f1y - f0y).unsqueeze(-1) - (pny - poy)
        a = dvx * dvx + dvy * dvy
        b = 2.0 * (d0x * dvx + d0y * dvy)
        c = d0x * d0x + d0y * d0y - (radii.view(N, 1, 1, P) ** 2)
        near0 = a < 1e-12
        disc = b * b - 4.0 * a * c
        safe_a = torch.where(near0, torch.ones_like(a), a)
        sq = torch.sqrt(disc.clamp(min=0.0))
        t1 = (-b - sq) / (2.0 * safe_a)
        t2 = (-b + sq) / (2.0 * safe_a)
        hit = torch.where(near0, c <= 0.0, (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0))
        hit = hit & alive0.view(N, 1, 1, P)
        steph = torch.arange(1, H + 1, device=d, dtype=dt).view(1, 1, H, 1)
        phs = torch.where(hit, steph, torch.full_like(steph.expand_as(hit), BIG)).amin(dim=2)  # [N,M,P]
        first_step = phs.amin(dim=2)                                   # [N,M]
        is_first = phs == first_step.unsqueeze(-1)
        slot_f = torch.arange(P, device=d, dtype=dt).view(1, 1, P)
        contact = torch.where(is_first, slot_f, torch.full_like(slot_f.expand_as(is_first), BIG)).amin(dim=2)
        oob = (f1x < 0) | (f1x > BOARD) | (f1y < 0) | (f1y > BOARD)
        vx, vy = f1x - f0x, f1y - f0y
        wx, wy = CENTER - f0x, CENTER - f0y
        vv = (vx * vx + vy * vy).clamp(min=1e-12)
        tt = ((wx * vx + wy * vy) / vv).clamp(0.0, 1.0)
        cxp, cyp = f0x + tt * vx, f0y + tt * vy
        sun = ((cxp - CENTER) ** 2 + (cyp - CENTER) ** 2) < SUN_RADIUS ** 2
        env = oob | sun
        death = torch.where(env, steph.squeeze(-1).expand_as(env),
                            torch.full_like(env, BIG, dtype=dt)).amin(dim=2)   # [N,M]
        ht = (first_step <= death) & (first_step < BIG)
        viable_m = ht & (contact == mtgt) & cvalid                    # [N,M]
        eta_m = torch.where(viable_m, first_step, torch.full_like(first_step, float("inf")))
        # scatter angle/eta/viable back to [N,S,T] (non-reachable: 0/inf/False)
        angle = torch.zeros(N, ST, dtype=dt, device=d)
        angle.scatter_(1, cidx, angle_m)
        eta = torch.full((N, ST), float("inf"), dtype=dt, device=d)
        eta.scatter_(1, cidx, eta_m)
        viable = torch.zeros(N, ST, dtype=torch.bool, device=d)
        viable.scatter_(1, cidx, viable_m)
        return angle.view(N, S, T), eta.view(N, S, T), viable.view(N, S, T)

    def _flow_score(self, cand_src, cand_tgt, cand_send, cand_eta, cand_valid,
                    pid, g_owner, g_ships, pre_o, pre_s, buckets, prod,
                    alive_steps, owner, ships, cfg):
        N, C = cand_src.shape
        A = self.A
        H = buckets.shape[2]
        d = cand_src.device
        dt = cand_send.dtype
        alive_pm = alive_steps.permute(0, 2, 1)                        # [N, P, H+1]
        base_prod_pp, base_comb_pp = self._flow_terms(
            g_owner, pre_o, pre_s,
            torch.cat([torch.zeros_like(buckets[:, :, :1]), buckets], dim=2),
            prod, alive_pm)                                            # [N, P, A]

        h_idx = (cand_eta.ceil().long() - 1).clamp(0, H - 1)
        # two affected rows per candidate: target (credit) and source (debit)
        bi = torch.arange(N, device=d).view(N, 1).expand(N, C).reshape(-1)
        ci = torch.arange(C, device=d).view(1, C).expand(N, C).reshape(-1)

        def row(planet_idx, debit, credit_h, credit_o, credit_s):
            arr = buckets.gather(1, planet_idx.view(N, C, 1, 1).expand(N, C, H, A)).clone()
            if credit_h is not None:
                arr.index_put_((bi, ci, credit_h.reshape(-1), credit_o.reshape(-1)),
                               credit_s.reshape(-1), accumulate=True)
            io = g_owner[..., 0].gather(1, planet_idx)
            is_ = (g_ships[..., 0].gather(1, planet_idx) - debit).clamp(min=0.0)
            ipr = prod.gather(1, planet_idx)
            ial = alive_pm.gather(1, planet_idx.unsqueeze(-1).expand(N, C, H + 1))
            o_t, s_t, po_t, ps_t = self._recurrence(io, is_, ipr, ial, arr)
            arrf = torch.cat([torch.zeros_like(arr[:, :, :1]), arr], dim=2)
            pp, cc = self._flow_terms(o_t, po_t, ps_t, arrf, ipr, ial)
            return o_t, pp, cc

        owner_l = pid.view(N, 1).expand(N, C)
        credit_s = torch.where(cand_valid, cand_send, torch.zeros_like(cand_send))
        o_tgt, pp_t, cc_t = row(cand_tgt, torch.zeros_like(credit_s),
                                h_idx, owner_l, credit_s)
        o_src, pp_s, cc_s = row(cand_src, credit_s, None, None, None)
        bp_t = base_prod_pp.gather(1, cand_tgt.view(N, C, 1).expand(N, C, A))
        bc_t = base_comb_pp.gather(1, cand_tgt.view(N, C, 1).expand(N, C, A))
        bp_s = base_prod_pp.gather(1, cand_src.view(N, C, 1).expand(N, C, A))
        bc_s = base_comb_pp.gather(1, cand_src.view(N, C, 1).expand(N, C, A))
        dprod = (pp_t - bp_t) + (pp_s - bp_s)
        dcomb = (cc_t - bc_t) + (cc_s - bc_s)
        net = dprod - dcomb                                             # [N, C, A]
        if cfg["tail"] > 0:
            a_idx = torch.arange(A, device=d)
            Hh = g_owner.shape[-1] - 1
            pr_t = prod.gather(1, cand_tgt) * cfg["tail"]
            pr_s = prod.gather(1, cand_src) * cfg["tail"]
            base_t = g_owner[..., Hh].gather(1, cand_tgt).unsqueeze(-1) == a_idx
            base_so = g_owner[..., Hh].gather(1, cand_src).unsqueeze(-1) == a_idx
            hyp_t = o_tgt[..., Hh].unsqueeze(-1) == a_idx
            hyp_s = o_src[..., Hh].unsqueeze(-1) == a_idx
            net = net + (hyp_t.to(dt) - base_t.to(dt)) * pr_t.unsqueeze(-1)
            net = net + (hyp_s.to(dt) - base_so.to(dt)) * pr_s.unsqueeze(-1)
        net = torch.where(cand_valid.unsqueeze(-1), net, torch.zeros_like(net))

        me_net = net.gather(2, owner_l.view(N, C, 1)).squeeze(2)
        opp_w = self._opp_weights(owner, ships, prod, pid, cfg)         # [N, A] or None
        if opp_w is not None:
            sc = me_net - (net * opp_w.view(N, 1, A)).sum(dim=2)
        else:
            n_opp = max(1, A - 1)
            sc = me_net - (net.sum(dim=2) - me_net) / n_opp
        # weakest-rival boost
        if cfg["weak_boost"] > 0 and self._weakest is not None:
            tgt_owner = owner.gather(1, cand_tgt)
            is_weak = (tgt_owner == self._weakest.view(N, 1))
            tgt_mine_c = owner.gather(1, cand_tgt) == pid.view(N, 1)
            sc = sc + torch.where(is_weak & ~tgt_mine_c & (sc > 0),
                                  sc * cfg["weak_boost"], torch.zeros_like(sc))
        return sc

    def _opp_weights(self, owner, ships, prod, pid, cfg):
        self._weakest = None
        if self.A <= 2:
            return None
        N = owner.shape[0]
        A = self.A
        a_idx = torch.arange(A, device=owner.device)
        mask = (owner.unsqueeze(-1) == a_idx)                           # [N, P, A]
        strength = (ships.unsqueeze(-1) * mask).sum(1) + 10.0 * (prod.unsqueeze(-1) * mask).sum(1)
        live = strength > 0
        live.scatter_(1, pid.view(N, 1), False)
        n_live = live.sum(1)
        lam = cfg["denial_tilt"]
        share = torch.where(live, strength, torch.zeros_like(strength))
        share = share / share.sum(1, keepdim=True).clamp(min=1e-6)
        uniform = live.to(strength.dtype) / n_live.clamp(min=1).view(N, 1)
        w = (1.0 - lam) * uniform + lam * share
        w = torch.where((n_live > 0).view(N, 1) & (lam > 0), w, torch.full_like(w, float("nan")))
        if cfg["weak_boost"] > 0:
            masked = torch.where(live, strength, torch.full_like(strength, float("inf")))
            weakest = stable_argmax(-masked)
            self._weakest = torch.where(n_live > 0, weakest,
                                        torch.full_like(weakest, -9))
        # lanes with no live rivals or lam==0: uniform-mean fallback handled by caller
        if bool(torch.isnan(w).all()):
            return None
        # replace NaN rows with uniform mean over rivals (matches opp_weights=None)
        fallback = torch.zeros_like(w)
        riv = a_idx.view(1, A) != pid.view(N, 1)
        fallback = riv.to(w.dtype) / max(1, A - 1)
        w = torch.where(torch.isnan(w), fallback, w)
        return w

    # remaining helpers (recurrence/flow terms/exposure/objective/regroup/
    # cheap pressure/disambiguate) are in planner_batch_helpers.py
    from ._planner_helpers import (_recurrence, _flow_terms, _exposure,      # type: ignore
                                   _objective, _regroup, _cheap_pressure,
                                   _disambiguate)
