"""Shaped-value critic: raw-obs featurizer + DeepSets value net.

Predicts the PBRS shaped value V_shaped(s) = V_env(s) − Φ(s) — the
consistency requirement for feeding shaped rewards into GAE (see
archive/rl/train_league.py docstring). Per-planet features are pooled
(masked mean + max) so the net is permutation-invariant and planet-count
agnostic; Φ0 itself is included as a global feature (it is a deterministic
state function, and the critic's target is defined relative to it).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from .constants import TOTAL_TURNS
from .potential import phi0, projected_strength

PLANET_DIM = 10   # 8 base critic channels + 2 FFA per-rival (owner_rel_strength, is_weakest_rival)
GLOB_DIM = 14     # 10 base + 4 FFA globs (leader_share, weakest_share, my_rank_frac, n_live_opp_frac)
WORLD_SCALE = 50.0     # ROTATION_RADIUS_LIMIT — normalizes coordinates
SHIP_SCALE = 100.0


def featurize(raw_obs, player: int) -> dict[str, np.ndarray]:
    """Raw kaggle obs -> {planets [P,8] f32, planet_mask [P] bool, glob [10] f32}.

    Planet tuple: (id, owner, x, y, radius, ships, production);
    Fleet tuple: (id, owner, x, y, angle, from_planet_id, ships).
    """
    get = raw_obs.get if isinstance(raw_obs, dict) else lambda f, d=None: getattr(raw_obs, f, d)
    planets = get("planets", []) or []
    fleets = get("fleets", []) or []
    comet_ids = set(get("comet_planet_ids", []) or [])
    turn = int(get("step", 0))

    P = len(planets)
    feats = np.zeros((P, PLANET_DIM), dtype=np.float32)
    mask = np.zeros(P, dtype=bool)
    for i, (pid, owner, x, y, _r, ships, production) in enumerate(planets):
        mask[i] = True
        feats[i] = (
            float(owner == player),
            float(owner not in (player, -1)),
            float(owner == -1),
            float(pid in comet_ids),
            math.log1p(float(ships)) / math.log1p(SHIP_SCALE),
            float(production) / 5.0,
            float(x) / WORLD_SCALE,
            float(y) / WORLD_SCALE,
        )

    my_fleet = sum(float(f[6]) for f in fleets if f[1] == player)
    enemy_fleet = sum(float(f[6]) for f in fleets if f[1] not in (player, -1))
    proj = projected_strength(raw_obs)
    total_proj = sum(proj.values()) or 1.0
    my_planets = sum(1 for p in planets if p[1] == player)
    enemy_planets = sum(1 for p in planets if p[1] not in (player, -1))
    n_owned = my_planets + enemy_planets

    glob = np.array([
        turn / TOTAL_TURNS,
        phi0(raw_obs, player),
        proj.get(player, 0.0) / total_proj,
        math.log1p(my_fleet) / math.log1p(SHIP_SCALE),
        math.log1p(enemy_fleet) / math.log1p(SHIP_SCALE),
        my_planets / max(1, P),
        enemy_planets / max(1, P),
        (my_planets - enemy_planets) / max(1, n_owned),
        math.log1p(sum(float(p[5]) for p in planets if p[1] == player)) / math.log1p(1000.0),
        math.log1p(sum(float(p[5]) for p in planets if p[1] not in (player, -1))) / math.log1p(1000.0),
    ], dtype=np.float32)
    return {"planets": feats, "planet_mask": mask, "glob": glob}


class ShapedCritic(nn.Module):
    """DeepSets value net: planet MLP -> masked mean+max pool ++ glob -> MLP -> V."""

    def __init__(self, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.planet_enc = nn.Sequential(
            nn.Linear(PLANET_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + GLOB_DIM, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, planets: Tensor, planet_mask: Tensor, glob: Tensor) -> Tensor:
        """planets [B,P,8], planet_mask [B,P] bool, glob [B,10] -> [B]."""
        emb = self.planet_enc(planets)                                # [B, P, H]
        m = planet_mask.unsqueeze(-1).to(emb.dtype)
        mean = (emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)     # [B, H]
        neg = torch.finfo(emb.dtype).min
        mx = emb.masked_fill(~planet_mask.unsqueeze(-1), neg).amax(dim=1)
        mx = torch.where(planet_mask.any(dim=1, keepdim=True), mx, torch.zeros_like(mx))
        return self.head(torch.cat([mean, mx, glob], dim=-1)).squeeze(-1)
