"""V4.2: batched potential, critic features, PBRS reward, and resign.

Ports prod_rl.potential / prod_rl.critic.featurize / the rollout.py reward
stream to the arena's ground-truth engine state, per lane (lane = game x seat).
Per-game quantities (per-owner projected strength, fleet sums) are computed once
on the [B, ...] state and indexed by each lane's (game, pid).

Gated against the single-game functions on recorded states (verify_critic.py).
"""
from __future__ import annotations

import math

import torch

from ..constants import GAMMA, TOTAL_TURNS

_SHIP100 = math.log1p(100.0)
_SHIP1000 = math.log1p(1000.0)
WORLD_SCALE = 50.0


def proj_strength(view, eng):
    """Per-game per-owner projected strength [B, A] (potential.projected_strength).

    planets: alive & owned & not-comet -> ships + prod*turns_remaining;
    fleets: alive & owned -> ships. Neutral/comet excluded.
    """
    B, P = view.owner.shape
    A = eng.A
    d = view.owner.device
    a_idx = torch.arange(A, device=d)
    turns_rem = (TOTAL_TURNS - view.step0).clamp(min=0).to(view.ships0.dtype)  # [B]
    pmask = view.alive0 & (view.owner >= 0) & ~view.is_comet                   # [B,P]
    contrib = view.ships0 + view.prod * turns_rem.view(B, 1)
    oh = (view.owner.unsqueeze(-1) == a_idx) & pmask.unsqueeze(-1)             # [B,P,A]
    strength = (contrib.unsqueeze(-1) * oh).sum(dim=1)                         # [B,A]
    fmask = eng.f_alive & (eng.f_owner >= 0)
    foh = (eng.f_owner.unsqueeze(-1) == a_idx) & fmask.unsqueeze(-1)
    strength = strength + (eng.f_ships.to(strength.dtype).unsqueeze(-1) * foh).sum(dim=1)
    return strength                                                            # [B,A]


def phi0(view, eng):
    """Per-game per-owner Φ0 in [-1,1]: 2*share-1, 0 where no strength. [B,A]."""
    s = proj_strength(view, eng)
    total = s.sum(dim=1, keepdim=True)
    share = torch.where(total > 0, s / total.clamp(min=1e-12), torch.zeros_like(s))
    phi = 2.0 * share - 1.0
    return torch.where(total > 0, phi, torch.zeros_like(phi))                  # [B,A]


def critic_features(view, eng, pid, game_of):
    """Batched critic.featurize -> planets [N,P,8], mask [N,P], glob [N,10]."""
    gl = game_of
    N = pid.shape[0]
    owner = view.owner[gl]                       # [N,P]
    alive = view.alive0[gl]
    ships = view.ships0[gl]
    prod = view.prod[gl]
    comet = view.is_comet[gl]
    x = view.x[gl][:, 0, :]; y = view.y[gl][:, 0, :]   # step-0 positions
    pidc = pid.view(N, 1)
    own = (owner == pidc) & alive
    enemy = (owner >= 0) & (owner != pidc) & alive
    neutral = (owner < 0) & alive
    planets = torch.stack([
        own.float(), enemy.float(), neutral.float(), comet.float(),
        torch.log1p(ships.clamp(min=0.0)) / _SHIP100, prod / 5.0,
        x / WORLD_SCALE, y / WORLD_SCALE,
    ], dim=-1)                                    # [N,P,8]
    planets = torch.where(alive.unsqueeze(-1), planets, torch.zeros_like(planets))

    f_owner = eng.f_owner[gl]; f_ships = eng.f_ships[gl].to(ships.dtype); f_al = eng.f_alive[gl]
    my_fleet = (f_ships * ((f_owner == pidc) & f_al)).sum(1)
    en_fleet = (f_ships * ((f_owner >= 0) & (f_owner != pidc) & f_al)).sum(1)
    s = proj_strength(view, eng)[gl]             # [N,A]
    my_proj = s.gather(1, pid.view(N, 1)).squeeze(1)
    total_proj = s.sum(1).clamp(min=1e-12)
    n_alive = alive.sum(1).clamp(min=1)
    my_pl = own.sum(1); en_pl = enemy.sum(1)
    n_owned = (my_pl + en_pl).clamp(min=1)
    phi_BA = phi0(view, eng)[gl]
    phi_lane = phi_BA.gather(1, pid.view(N, 1)).squeeze(1)
    my_ship_sum = (ships * own).sum(1); en_ship_sum = (ships * enemy).sum(1)
    glob = torch.stack([
        view.step0[gl].to(ships.dtype) / TOTAL_TURNS,
        phi_lane,
        my_proj / total_proj,
        torch.log1p(my_fleet) / _SHIP100,
        torch.log1p(en_fleet) / _SHIP100,
        my_pl.to(ships.dtype) / n_alive,
        en_pl.to(ships.dtype) / n_alive,
        (my_pl - en_pl).to(ships.dtype) / n_owned,
        torch.log1p(my_ship_sum) / _SHIP1000,
        torch.log1p(en_ship_sum) / _SHIP1000,
    ], dim=-1)                                   # [N,10]
    return {"planets": planets, "planet_mask": alive, "glob": glob}


def phi_lane(view, eng, pid, game_of):
    """Per-lane Φ0 [N]."""
    return phi0(view, eng)[game_of].gather(1, pid.view(-1, 1)).squeeze(1)
