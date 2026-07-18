"""Lean arena-native per-planet BC featurizer (Stage-1, step 2).

NEW file — does not modify any arena file. Reuses `rewards_batched.critic_features`
(the validated 8-channel planet base + 10-d glob) and AUGMENTS it with the
signals the per-planet policy needs that the critic feature set omits:

  - planet pressure gradient: distance-decayed reachable enemy / friendly ship
    mass per planet (the relay-value signal — where force is needed / available),
  - fleet tokens: per in-flight fleet, perspective-relative,
  - edge tensor [src, tgt]: straight-line eta / distance / reachability /
    capture-need / capturable-now (the target head's per-(source,target) row).

These are LEAN approximations of the archive `featurize` edge/concentration
channels (straight-line eta instead of iterative intercept; step-0 geometry),
computed directly from `BatchedView` tensors so they vectorize on GPU. The gate
(in-dist target acc / launch recall) decides whether the approximation suffices.

Feature dims are exported as DP/DF/DG/DE so the model stays in sync.
"""
from __future__ import annotations

import math

import torch

from prod_rl.arena.rewards_batched import critic_features, proj_strength
from prod_rl.arena.movement_view import fleet_speed_f32

_SHIP100 = math.log1p(100.0)
WORLD_DIAG = math.hypot(100.0, 100.0)   # board corner-to-corner
PRESSURE_TAU = 20.0                      # distance decay (board units) for the gradient

# Lean feature contract (kept in sync with arena_bc_model).
# RAW/informative features only — no derived value heuristics (the model learns
# ROI / frontline / reinforce-timing itself from these primitives).
DP = 17    # critic 8 ++ [enemy_pressure, friendly_pressure]
           #          ++ [inbound_friendly, inbound_enemy, flip_eta_norm]
           #          ++ [dist_nearest_enemy, dist_nearest_own]
           #          ++ [owner_rel_strength, is_weakest_rival]   (4p opponent structure)
DF = 8     # fleet tokens
DG = 14    # critic_features glob (10)
           #          ++ [leader_share, weakest_rival_share, my_rank_frac, n_live_opp_frac]
DE = 5     # edges [eta_norm, dist_norm, reachable, capture_need_norm, capturable_now]


def _fleet_tokens(view, eng, pid, game_of):
    """Per-lane fleet tokens [N,F,DF] + mask [N,F], perspective-relative to pid.

    Fleets are compacted per GAME (ordered by fleet id among alive, like
    BatchedView), then gathered to lanes via game_of with the is_mine/is_enemy
    channels set from each lane's pid."""
    d = view.device
    gl = game_of
    N = pid.shape[0]
    f_alive = eng.f_alive
    B, Fcap = f_alive.shape
    n = f_alive.sum(dim=1)
    F = max(int(n.max()), 1)
    key = torch.where(f_alive, eng.f_id, torch.full_like(eng.f_id, 2**60))
    order = torch.argsort(key, dim=1)[:, :F]                       # [B,F]
    gather = lambda t: t.gather(1, order)
    valid = torch.arange(F, device=d).view(1, F) < n.view(B, 1)    # [B,F]
    f_owner = gather(eng.f_owner)
    f_ships = gather(eng.f_ships).to(torch.float32)
    fx = gather(eng.f_pos[..., 0]).to(torch.float32)
    fy = gather(eng.f_pos[..., 1]).to(torch.float32)
    fdx = gather(eng.f_dir[..., 0]).to(torch.float32)
    fdy = gather(eng.f_dir[..., 1]).to(torch.float32)
    speed = fleet_speed_f32(f_ships)

    # gather to lanes
    fo = f_owner[gl]; fsh = f_ships[gl]; fxx = fx[gl]; fyy = fy[gl]
    fdxx = fdx[gl]; fdyy = fdy[gl]; fsp = speed[gl]
    fmask = valid[gl]
    pidc = pid.view(N, 1)
    is_mine = (fo == pidc) & fmask
    is_enemy = (fo >= 0) & (fo != pidc) & fmask
    tok = torch.stack([
        is_mine.float(), is_enemy.float(),
        torch.log1p(fsh.clamp(min=0.0)) / _SHIP100,
        (fsp - 1.0) / 5.0,
        fxx / 100.0, fyy / 100.0, fdxx, fdyy,
    ], dim=-1)
    tok = torch.where(fmask.unsqueeze(-1), tok, torch.zeros_like(tok))
    return tok, fmask


def _pressure(view, eng, pid, game_of):
    """Distance-decayed reachable ship mass per planet, split enemy/friendly
    from the lane's perspective. [N,P] each. Uses step-0 inter-planet distance."""
    gl = game_of
    N = pid.shape[0]
    owner = view.owner[gl]                       # [N,P]
    alive = view.alive0[gl]
    ships = view.ships0[gl]
    comet = view.is_comet[gl]
    x = view.x[gl][:, 0, :]; y = view.y[gl][:, 0, :]
    pidc = pid.view(N, 1)
    counts = alive & ~comet
    enemy = counts & (owner >= 0) & (owner != pidc)
    friendly = counts & (owner == pidc)
    # pairwise dist [N,P,P]: source k -> planet j
    dx = x.unsqueeze(1) - x.unsqueeze(2)
    dy = y.unsqueeze(1) - y.unsqueeze(2)
    dist = torch.sqrt((dx * dx + dy * dy).clamp(min=0.0))          # [N,Pj,Pk]
    decay = torch.exp(-dist / PRESSURE_TAU)
    em = (ships * enemy.float()).unsqueeze(1)                      # [N,1,Pk]
    fm = (ships * friendly.float()).unsqueeze(1)
    en_press = (decay * em).sum(-1)                               # [N,Pj]
    fr_press = (decay * fm).sum(-1)
    en_press = torch.where(alive, torch.log1p(en_press) / _SHIP100, torch.zeros_like(en_press))
    fr_press = torch.where(alive, torch.log1p(fr_press) / _SHIP100, torch.zeros_like(fr_press))
    return en_press, fr_press


def _positional(view, pid, game_of):
    """Per-planet RAW geometry (step-0): normalized distance to the nearest enemy
    planet and to the nearest own planet. The model derives 'frontline' (closer to
    enemy than to own support) from these itself. [N,P] each."""
    gl = game_of
    N = pid.shape[0]
    owner = view.owner[gl]
    alive = view.alive0[gl] & ~view.is_comet[gl]
    x = view.x[gl][:, 0, :]; y = view.y[gl][:, 0, :]
    pidc = pid.view(N, 1)
    enemy = alive & (owner >= 0) & (owner != pidc)
    own = alive & (owner == pidc)
    dx = x.unsqueeze(2) - x.unsqueeze(1)              # [N,Pj,Pk]
    dy = y.unsqueeze(2) - y.unsqueeze(1)
    dist = torch.sqrt((dx * dx + dy * dy).clamp(min=0.0))
    BIG = WORLD_DIAG * 2.0
    eye = torch.eye(dist.shape[1], device=dist.device, dtype=torch.bool).unsqueeze(0)
    d_en = torch.where(enemy.unsqueeze(1), dist, torch.full_like(dist, BIG)).amin(-1)
    d_own = torch.where(own.unsqueeze(1) & ~eye, dist, torch.full_like(dist, BIG)).amin(-1)
    dne = (d_en / WORLD_DIAG).clamp(max=1.0)
    dno = (d_own / WORLD_DIAG).clamp(max=1.0)
    return dne, dno


def _threat(view, eng, pid, game_of):
    """Per-planet defensive / target-quality signals from ground truth:

    - inbound_friendly / inbound_enemy: log fleet mass converging on each planet
      over the horizon (view.fleet_buckets) — lets the target head avoid
      double-firing covered targets and see contested ones,
    - flip_eta: how soon this OWNED planet loses ownership under the do-nothing
      projection (view.g_owner) — the danger/reinforce signal (a multi-fleet
      combat forward-sim result the model can't cheaply derive). H+1 = safe.

    Returns inbound_fr [N,P], inbound_en [N,P], flip_eta [N,P] float
    (1-based flip step, H+1 if no flip)."""
    gl = game_of
    N = pid.shape[0]
    pidc = pid.view(N, 1)
    bk = view.fleet_buckets[gl]                        # [N,P,H,A] inbound mass per step/owner
    A = bk.shape[-1]
    inbound = bk.sum(dim=2)                            # [N,P,A] over horizon
    P = inbound.shape[1]
    pid_a = pid.view(N, 1, 1).expand(N, P, 1).clamp(0, A - 1)
    fr = inbound.gather(-1, pid_a).squeeze(-1)         # [N,P]
    en = inbound.sum(-1) - fr
    inbound_fr = torch.log1p(fr.clamp(min=0.0)) / _SHIP100
    inbound_en = torch.log1p(en.clamp(min=0.0)) / _SHIP100

    go = view.g_owner[gl]                              # [N,P,H+1] do-nothing owner projection
    H = go.shape[-1] - 1
    mine_now = (view.owner[gl] == pidc) & view.alive0[gl]      # [N,P]
    flips = (go[:, :, 1:] != pidc.unsqueeze(-1)) & mine_now.unsqueeze(-1)   # [N,P,H]
    step_idx = torch.arange(1, H + 1, device=go.device).view(1, 1, H)
    flip_step = torch.where(flips, step_idx, torch.full_like(step_idx, H + 1))
    flip_eta = flip_step.amin(dim=-1).float()          # [N,P] (H+1 where no flip)
    return inbound_fr, inbound_en, flip_eta


def _edges(view, eng, pid, game_of, horizon):
    """Edge tensor [N,P,P,DE], indexed [source_row, target_row].

    Rotation-aware ETA: a fleet from src at constant `speed` reaches radius
    speed*k by step k; first step k where speed*k >= dist(src@0, tgt@k) is the
    intercept (uses the view's future target positions via cross_dist[k], not a
    straight line). capture_need is the PRE-COMBAT garrison the arrival faces at
    that ETA step (view.g_pre_ships), the proper ships-needed signal."""
    gl = game_of
    N = pid.shape[0]
    owner = view.owner[gl]
    alive = view.alive0[gl]
    ships = view.ships0[gl]
    comet = view.is_comet[gl]
    P = owner.shape[1]
    pidc = pid.view(N, 1)
    cross = view.cross_dist[gl]                                   # [N,H+1,Psrc,Ptgt]
    H = cross.shape[1] - 1
    K = max(1, min(int(horizon), H))
    speed = fleet_speed_f32(ships).clamp(min=1e-3)               # [N,Psrc]
    ks = torch.arange(1, K + 1, device=cross.device, dtype=torch.float32)  # [K]
    radius = speed.unsqueeze(-1) * ks.view(1, 1, K)             # [N,Psrc,K]
    dist_k = cross[:, 1:K + 1, :, :].permute(0, 2, 3, 1)        # [N,Psrc,Ptgt,K]
    reached = radius.unsqueeze(2) >= dist_k                     # [N,Psrc,Ptgt,K]
    any_reach = reached.any(-1)                                 # [N,Psrc,Ptgt]
    first_k = torch.argmax(reached.to(torch.int8), dim=-1) + 1  # [N,Psrc,Ptgt] (1-based)
    inf = torch.full_like(first_k, 999, dtype=torch.float32)
    eta = torch.where(any_reach, first_k.float(), inf)
    eta_norm = eta.clamp(max=50.0) / 50.0
    dist0 = cross[:, 0, :, :]                                   # [N,Psrc,Ptgt]
    dist_norm = (dist0 / WORLD_DIAG).clamp(max=1.0)
    reachable = any_reach.float()
    # capture need = pre-combat garrison faced at the ETA step (non-owned targets)
    gpre = view.g_pre_ships[gl]                                 # [N,Ptgt,H+1]
    eta_idx = torch.where(any_reach, first_k, torch.zeros_like(first_k)).clamp(0, H)
    gpre_exp = gpre.unsqueeze(1).expand(N, P, P, H + 1)         # [N,Psrc,Ptgt,H+1]
    need = gpre_exp.gather(-1, eta_idx.unsqueeze(-1)).squeeze(-1)   # [N,Psrc,Ptgt]
    tgt_owned = (owner == pidc).unsqueeze(1)                    # [N,1,Ptgt]
    need = torch.where(tgt_owned | ~any_reach, torch.zeros_like(need), need)
    need_norm = torch.log1p(need.clamp(min=0.0)) / _SHIP100
    capturable = ((ships.unsqueeze(-1) >= need).float()) * reachable
    src_alive = alive.unsqueeze(-1)
    tgt_alive = (alive & ~comet).unsqueeze(1)
    valid = (src_alive & tgt_alive).float()
    edges = torch.stack([eta_norm, dist_norm, reachable, need_norm, capturable], dim=-1)
    edges = edges * valid.unsqueeze(-1)
    return edges


def _opponents(view, eng, pid, game_of):
    """Per-rival opponent structure for FFA (4p) play, from `proj_strength`.

    `proj_strength` is [B,A] (per-owner ships + prod*turns_remaining + fleet
    ships); every other channel here collapses all rivals into one 'enemy'
    bucket, so a 4p policy cannot tell the leader from a collapsing player. These
    restore the per-rival structure production_high's CONFIG_4P exploits — the
    weakest-rival carve-up and leader-tilted denial — keyed on strength-RELATIVE
    quantities only (shares / ranks / is-weakest), never absolute owner ids, so
    they stay seat-invariant and degrade to near-constant signals in 2p.

    Returns per-planet (owner_rel_strength [N,P], is_weakest_rival [N,P]) and
    glob extras (leader_share, weakest_share, my_rank_frac, n_live_opp_frac) each
    [N]. All channels are bounded to [0,1]."""
    gl = game_of
    N = pid.shape[0]
    owner = view.owner[gl]                                      # [N,P] (-1 neutral/dead)
    alive = view.alive0[gl] & ~view.is_comet[gl]
    s = proj_strength(view, eng)[gl].to(torch.float32)         # [N,A]
    A = s.shape[1]
    d = s.device
    a_idx = torch.arange(A, device=d).view(1, A)
    pidc = pid.view(N, 1)
    total = s.sum(1, keepdim=True).clamp(min=1e-6)             # [N,1]
    share = s / total                                          # [N,A] per-owner strength share
    my_strength = s.gather(1, pidc)                            # [N,1]
    is_opp = (a_idx != pidc) & (s > 0.0)                       # [N,A] live opponents
    has_opp = is_opp.any(dim=1)                                # [N]

    # leader = strongest live opponent; weakest = weakest live opponent.
    leader_val = torch.where(is_opp, s, torch.zeros_like(s)).max(dim=1).values        # [N]
    masked = torch.where(is_opp, s, torch.full_like(s, float("inf")))
    weakest_val, weakest_owner = masked.min(dim=1)             # [N], [N]

    tot = total.squeeze(1)
    leader_share = leader_val / tot
    weakest_share = torch.where(has_opp, weakest_val / tot, torch.zeros_like(leader_share))
    live_all = s > 0.0                                         # alive players incl. me
    n_live_all = live_all.sum(1).clamp(min=1).float()
    my_rank_frac = ((s < my_strength) & live_all).sum(1).float() / n_live_all   # 1=strongest, 0=weakest
    n_live_opp_frac = is_opp.sum(1).float() / max(A - 1, 1)

    # per-planet: an enemy planet's owner strength share, and weakest-rival flag.
    is_enemy_pl = (owner >= 0) & (owner != pidc) & alive       # [N,P]
    owner_rel_strength = torch.where(
        is_enemy_pl, share.gather(1, owner.clamp(min=0)), torch.zeros_like(owner, dtype=torch.float32))
    is_weakest_rival = (is_enemy_pl & has_opp.view(N, 1)
                        & (owner == weakest_owner.view(N, 1))).float()
    return (owner_rel_strength, is_weakest_rival,
            leader_share, weakest_share, my_rank_frac, n_live_opp_frac)


def bc_features(view, eng, pid, game_of, horizon=12):
    """Full lean feature dict for the per-planet BC policy.

    Returns planets [N,P,DP], planet_mask [N,P], fleets [N,F,DF],
    fleet_mask [N,F], glob [N,DG], edges [N,P,P,DE], planet_ids [N,P]."""
    base = critic_features(view, eng, pid, game_of)               # planets[..,8], glob[..,10]
    en_press, fr_press = _pressure(view, eng, pid, game_of)
    inbound_fr, inbound_en, flip_eta = _threat(view, eng, pid, game_of)
    dne, dno = _positional(view, pid, game_of)
    (orel, weak_rival, leader_share, weakest_share,
     my_rank_frac, n_live_opp_frac) = _opponents(view, eng, pid, game_of)
    H = view.g_owner.shape[-1] - 1
    flip_eta_norm = (flip_eta / max(1, H)).clamp(max=1.0)
    planets = torch.cat([base["planets"],
                         en_press.unsqueeze(-1), fr_press.unsqueeze(-1),
                         inbound_fr.unsqueeze(-1), inbound_en.unsqueeze(-1),
                         flip_eta_norm.unsqueeze(-1),
                         dne.unsqueeze(-1), dno.unsqueeze(-1),
                         orel.unsqueeze(-1), weak_rival.unsqueeze(-1)], dim=-1)
    glob = torch.cat([base["glob"],
                      leader_share.unsqueeze(-1), weakest_share.unsqueeze(-1),
                      my_rank_frac.unsqueeze(-1), n_live_opp_frac.unsqueeze(-1)], dim=-1)
    fleets, fleet_mask = _fleet_tokens(view, eng, pid, game_of)
    edges = _edges(view, eng, pid, game_of, horizon)
    return {
        "planets": planets, "planet_mask": base["planet_mask"],
        "fleets": fleets, "fleet_mask": fleet_mask,
        "glob": glob, "edges": edges,
        "planet_ids": view.planet_ids[game_of],
    }
