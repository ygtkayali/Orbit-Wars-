"""Analytic potential Φ0 on raw kaggle observations (port of
archive/rl/potential.py, minus the GameState dependency).

Φ(s) ∈ [-1, 1], centered so Φ(terminal) ≈ terminal reward. PBRS
r = r_env + (γ·Φ(s′) − Φ(s)) is policy-invariant for ANY Φ, so the analytic
projected-strength share is a valid starting potential; a learned P(win|s)
can replace it later behind the same callable contract.
"""
from __future__ import annotations

from .constants import TOTAL_TURNS


def _get(obs, field, default=None):
    if isinstance(obs, dict):
        return obs.get(field, default)
    return getattr(obs, field, default)


def projected_strength(raw_obs) -> dict[int, float]:
    """Per owner: ships + production·turns_remaining over owned planets, plus
    in-flight fleet ships. Neutral (-1) and comet planets excluded — matches
    how the engine scores at the horizon.

    Planet tuple: (id, owner, x, y, radius, ships, production);
    Fleet tuple: (id, owner, x, y, angle, from_planet_id, ships).
    """
    turn = int(_get(obs := raw_obs, "step", 0))
    turns_remaining = max(0, TOTAL_TURNS - turn)
    comet_ids = set(_get(obs, "comet_planet_ids", []) or [])
    proj: dict[int, float] = {}
    for p in _get(obs, "planets", []) or []:
        pid, owner, _x, _y, _r, ships, production = p
        if owner == -1 or pid in comet_ids:
            continue
        proj[owner] = proj.get(owner, 0.0) + float(ships) + float(production) * turns_remaining
    for f in _get(obs, "fleets", []) or []:
        owner = f[1]
        if owner == -1:
            continue
        proj[owner] = proj.get(owner, 0.0) + float(f[6])
    return proj


def phi0(raw_obs, player: int | None = None) -> float:
    """2 · my_share_of_projected_strength − 1, in [-1, 1]; 0.0 when empty."""
    if player is None:
        player = int(_get(raw_obs, "player", 0))
    proj = projected_strength(raw_obs)
    total = sum(proj.values())
    if total <= 0:
        return 0.0
    return 2.0 * (proj.get(int(player), 0.0) / total) - 1.0
