"""V2: batched movement/garrison view — the planner's world model, rebuilt
fresh from engine state every turn for B games at once.

Replaces PlanetMovement's rolling cache + pending-fleet ledger + obs
reconciliation: the arena owns ground truth, so the view is a pure function
of (engine state, horizon). Outputs mirror the single-game pipeline exactly
(same float32 formulas, same op shapes — see verify_movement.py):

  x, y, alive_by_step      [B, H+1, P]   planner's predicted frames
  fleet_buckets            [B, P, H, A]  per-step per-owner inbound mass
  garrison owner/ships     [B, P, H+1]   do-nothing projection (post-combat)
  pre_combat owner/ships   [B, P, H+1]   state an arrival at step k faces
  cross_dist               [B, K+1, P, P] dist(s@0, t@k)

Slot convention: per game, obs order — alive planet slots ascending (engine
preserves creation order, matching obs0.planets), fleets ordered by fleet id
(obs list order). Padded to the batch max with alive=False rows; identical
slot numbering to the single-game adapter is what keeps stable-argmax
tie-breaks byte-compatible.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

BOARD = 100.0
CENTER = 50.0
SUN_RADIUS = 10.0
ROT_LIMIT = 50.0
MAX_SPEED = 6.0


def fleet_speed_f32(ships: Tensor) -> Tensor:
    """Mirror of orbit_lite.geometry.fleet_speed (float32)."""
    ln = torch.log(ships.clamp(min=1.0)) / math.log(1000.0)
    return torch.minimum(1.0 + (MAX_SPEED - 1.0) * ln.clamp(min=0.0) ** 1.5,
                         torch.tensor(MAX_SPEED, dtype=ships.dtype, device=ships.device))


class BatchedView:
    """Per-turn planner world model for B games."""

    def __init__(self, engine, horizon: int):
        self.eng = engine
        self.H = int(horizon)
        self.A = engine.A
        self.device = engine.device

    # -- slot compaction ---------------------------------------------------------
    def _compact_planets(self):
        eng = self.eng
        B = eng.B
        n_alive = eng.alive.sum(dim=1)                      # [B]
        P = int(n_alive.max())
        # per game: indices of alive slots ascending, padded with 0 (masked)
        order = torch.argsort((~eng.alive).to(torch.int8), dim=1, stable=True)  # alive first
        idx = order[:, :P]                                   # [B, P]
        valid = torch.arange(P, device=self.device).view(1, P) < n_alive.view(B, 1)
        return idx, valid, P

    def _compact_fleets(self):
        eng = self.eng
        B = eng.B
        alive = eng.f_alive
        n = alive.sum(dim=1)
        F = max(int(n.max()), 1)
        # order by fleet id among alive (obs list order)
        key = torch.where(alive, eng.f_id, torch.full_like(eng.f_id, 2**60))
        order = torch.argsort(key, dim=1)
        idx = order[:, :F]
        valid = torch.arange(F, device=self.device).view(1, F) < n.view(B, 1)
        return idx, valid, F

    # -- build -------------------------------------------------------------------
    def build(self):
        eng = self.eng
        B, H, A = eng.B, self.H, self.A
        d = self.device
        f32 = torch.float32

        pidx, pvalid, P = self._compact_planets()
        g = lambda t: t.gather(1, pidx)
        self.planet_ids = torch.where(pvalid, g(eng.pid), torch.full_like(g(eng.pid), -1))
        self.owner = torch.where(pvalid, g(eng.owner), torch.full_like(g(eng.owner), -1))
        self.ships0 = torch.where(pvalid, g(eng.ships).to(f32), torch.zeros(B, P, device=d))
        self.prod = torch.where(pvalid, g(eng.prod).to(f32), torch.zeros(B, P, device=d))
        self.radii = g(eng.radius).to(f32)
        x0 = g(eng.pos[..., 0]).to(f32)
        y0 = g(eng.pos[..., 1]).to(f32)
        self.alive0 = pvalid
        self.is_comet = g(eng.is_comet) & pvalid
        step = eng.step_count                                  # [B] entry step value
        self.step0 = step                                      # [B] for game-phase feature

        # orbit params from INITIAL positions (parse_obs formulas, f32)
        ix = g(eng.init_pos[..., 0]).to(f32)
        iy = g(eng.init_pos[..., 1]).to(f32)
        dx0, dy0 = ix - CENTER, iy - CENTER
        orb_r = torch.sqrt(dx0 * dx0 + dy0 * dy0)
        orb_a0 = torch.atan2(dy0, dx0)
        is_orbiting = (pvalid & ~self.is_comet
                       & ((orb_r + self.radii) < ROT_LIMIT) & (orb_r > 0.5))

        # frames: phase(step+k) = max(0, step+k-1)
        offs = torch.arange(H + 1, device=d, dtype=f32)        # [H+1]
        sk = step.view(B, 1).to(f32) + offs.view(1, H + 1)     # [B, H+1]
        phase = (sk - (sk > 0).to(f32)).clamp(min=0.0)
        angvel = eng.angvel.to(f32).view(B, 1, 1)
        ang = orb_a0.view(B, 1, P) + angvel * phase.view(B, H + 1, 1)
        fx = CENTER + orb_r.view(B, 1, P) * torch.cos(ang)
        fy = CENTER + orb_r.view(B, 1, P) * torch.sin(ang)
        x = torch.where(is_orbiting.view(B, 1, P), fx,
                        x0.view(B, 1, P).expand(B, H + 1, P))
        y = torch.where(is_orbiting.view(B, 1, P), fy,
                        y0.view(B, 1, P).expand(B, H + 1, P))
        alive = pvalid.view(B, 1, P).expand(B, H + 1, P).clone()

        # comet overrides: obs path_index = (step-1) - spawn_call; future k adds k
        spawn = g(eng.spawn_call)
        plen = g(eng.path_len)
        cur_idx = (step.view(B, 1) - 1 - spawn)                 # [B, P]
        fut = cur_idx.view(B, 1, P) + torch.arange(H + 1, device=d).view(1, H + 1, 1)
        on = self.is_comet.view(B, 1, P) & (fut >= 0) & (fut < plen.view(B, 1, P))
        Lmax = eng.paths.shape[2]
        paths_c = eng.paths.gather(1, pidx.view(B, P, 1, 1).expand(B, P, Lmax, 2)).to(f32)
        fc = fut.clamp(0, Lmax - 1).permute(0, 2, 1)            # [B, P, H+1]
        cx = paths_c[..., 0].gather(2, fc).permute(0, 2, 1)     # [B, H+1, P]
        cy = paths_c[..., 1].gather(2, fc).permute(0, 2, 1)
        x = torch.where(on, cx, x)
        y = torch.where(on, cy, y)
        alive = torch.where(self.is_comet.view(B, 1, P).expand_as(alive), on, alive)
        # offset 0 = truth
        x[:, 0, :] = x0
        y[:, 0, :] = y0
        alive[:, 0, :] = pvalid
        self.x, self.y, self.alive_by_step = x, y, alive

        # fleets + buckets
        fidx, fvalid, F = self._compact_fleets()
        gf = lambda t: t.gather(1, fidx)
        f_owner = torch.where(fvalid, gf(eng.f_owner), torch.full_like(gf(eng.f_owner), -1))
        f_x = gf(eng.f_pos[..., 0]).to(f32)
        f_y = gf(eng.f_pos[..., 1]).to(f32)
        f_dirx = gf(eng.f_dir[..., 0]).to(f32)
        f_diry = gf(eng.f_dir[..., 1]).to(f32)
        f_ships = torch.where(fvalid, gf(eng.f_ships).to(f32), torch.zeros(B, F, device=d))
        self.fleet_valid = fvalid

        buckets = torch.zeros(B, P, H, A, dtype=f32, device=d)
        if bool(fvalid.any()):
            times = torch.arange(1, H + 1, device=d, dtype=f32).view(1, 1, H)
            speed = fleet_speed_f32(f_ships).clamp(min=1e-6).view(B, F, 1)
            ox = f_x.view(B, F, 1) + f_dirx.view(B, F, 1) * speed * (times - 1.0)
            oy = f_y.view(B, F, 1) + f_diry.view(B, F, 1) * speed * (times - 1.0)
            nx = f_x.view(B, F, 1) + f_dirx.view(B, F, 1) * speed * times
            ny = f_y.view(B, F, 1) + f_diry.view(B, F, 1) * speed * times
            inb = (nx >= 0) & (nx <= BOARD) & (ny >= 0) & (ny <= BOARD)
            # point-to-segment (sun) squared distance
            sx, sy = nx - ox, ny - oy
            l2 = sx * sx + sy * sy
            t = (((CENTER - ox) * sx + (CENTER - oy) * sy) / l2.clamp(min=1e-12)).clamp(0, 1)
            t = torch.where(l2 <= 0, torch.zeros_like(t), t)
            px, py = ox + t * sx - CENTER, oy + t * sy - CENTER
            sun = px * px + py * py < SUN_RADIUS * SUN_RADIUS
            env_kill = (~inb) | sun                              # [B, F, H]

            opx = x[:, :-1, :].unsqueeze(1)                      # [B,1,H,P]
            opy = y[:, :-1, :].unsqueeze(1)
            npx = x[:, 1:, :].unsqueeze(1)
            npy = y[:, 1:, :].unsqueeze(1)
            chk = (alive[:, :-1, :] & (x[:, :-1, :] >= 0) & (y[:, :-1, :] >= 0)).unsqueeze(1)
            d0x = ox.unsqueeze(3) - opx
            d0y = oy.unsqueeze(3) - opy
            dvx = (nx - ox).unsqueeze(3) - (npx - opx)
            dvy = (ny - oy).unsqueeze(3) - (npy - opy)
            a = dvx * dvx + dvy * dvy
            bq = 2.0 * (d0x * dvx + d0y * dvy)
            c = d0x * d0x + d0y * d0y - (self.radii.view(B, 1, 1, P) ** 2)
            disc = bq * bq - 4.0 * a * c
            small = a < 1e-12
            sq = torch.sqrt(disc.clamp(min=0.0))
            t1 = (-bq - sq) / (2.0 * a).clamp(min=1e-30)
            t2 = (-bq + sq) / (2.0 * a).clamp(min=1e-30)
            hit = torch.where(small, c <= 0.0,
                              (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)) & chk  # [B,F,H,P]
            step_hit = hit.any(dim=3)
            # first planet hit in slot order — device-stable (argmax ties are
            # CPU-only first-index; CUDA undefined -> wrong target planet).
            Pn = hit.shape[3]
            pidx4 = torch.arange(Pn, device=d).view(1, 1, 1, Pn)
            first_slot = torch.where(hit, pidx4, torch.full_like(pidx4, Pn)).amin(dim=3)
            kill = step_hit | env_kill
            cum = kill.cummax(dim=2).values
            alive_before = torch.cat([torch.ones(B, F, 1, dtype=torch.bool, device=d),
                                      ~cum[:, :, :-1]], dim=2)
            real_hit = step_hit & alive_before & fvalid.unsqueeze(2)
            has_hit = real_hit.any(dim=2)
            eta = torch.argmax(real_hit.to(torch.int64), dim=2)   # [B, F]
            tgt = first_slot.gather(2, eta.unsqueeze(2)).squeeze(2)
            sel = has_hit
            if bool(sel.any()):
                bi, fi = torch.nonzero(sel, as_tuple=True)
                buckets.index_put_((bi, tgt[bi, fi], eta[bi, fi],
                                    f_owner[bi, fi].clamp(min=0)),
                                   f_ships[bi, fi], accumulate=True)
        self.fleet_buckets = buckets

        # garrison recurrence (plain H-step walk over [B, P])
        go = torch.full((B, P, H + 1), -1, dtype=torch.long, device=d)
        gs = torch.zeros(B, P, H + 1, dtype=f32, device=d)
        po = go.clone()
        ps = gs.clone()
        st_o = self.owner.clone()
        st_s = self.ships0.clone()
        go[..., 0] = st_o; gs[..., 0] = st_s
        po[..., 0] = st_o; ps[..., 0] = st_s
        if A >= 2:
            top2 = buckets.topk(k=2, dim=-1)
            top_s, sec_s = top2.values[..., 0], top2.values[..., 1]
            top_o = top2.indices[..., 0].long()
        else:
            top_s, top_o = buckets.max(dim=-1)
            sec_s = torch.zeros_like(top_s)
            top_o = top_o.long()
        tied = top_s == sec_s
        surv_s = torch.where(tied, torch.zeros_like(top_s), (top_s - sec_s).clamp(min=0.0))
        for k in range(1, H + 1):
            a_before = alive[:, k - 1, :]
            a_now = alive[:, k, :]
            produces = a_before & (st_o >= 0)
            st_s = st_s + torch.where(produces, self.prod, torch.zeros_like(self.prod))
            po[..., k] = torch.where(a_now, st_o, torch.full_like(st_o, -1))
            ps[..., k] = torch.where(a_now, st_s, torch.zeros_like(st_s))
            s_s = surv_s[:, :, k - 1]
            s_o = top_o[:, :, k - 1]
            has_combat = (s_s > 0) & a_now
            same = st_o == s_o
            diff = st_s - s_s
            wins = (~same) & (diff < 0)
            st_s = torch.where(has_combat, torch.where(same, st_s + s_s, diff.abs()), st_s)
            st_o = torch.where(has_combat & wins, s_o, st_o)
            st_o = torch.where(a_now, st_o, torch.full_like(st_o, -1))
            st_s = torch.where(a_now, st_s, torch.zeros_like(st_s))
            go[..., k] = st_o
            gs[..., k] = st_s
        self.g_owner, self.g_ships = go, gs
        self.g_pre_owner, self.g_pre_ships = po, ps

        # cross-k distances
        dx = x[:, 0, :].view(B, 1, P, 1) - x.unsqueeze(2)
        dy = y[:, 0, :].view(B, 1, P, 1) - y.unsqueeze(2)
        self.cross_dist = torch.sqrt((dx * dx + dy * dy).clamp(min=0.0))
        return self
