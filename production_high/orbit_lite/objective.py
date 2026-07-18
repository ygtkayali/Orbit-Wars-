"""Flow-native committed-front selection with hysteresis.

Reverse-port of main_agent's ``objective.select_front`` onto production_high's
engine. main_agent scored a front by a hand heuristic
(``value * winnability * (0.5+dom) * (1+sustain)``); here the value/winnability
come from production_high's *own* competitive-flow scorer (the better engine), and
only the genuinely-additive pieces are ported:

- **regional commitment**: a front is ``(anchor, wedge)`` -- an owned springboard
  plus the enemy/neutral planets reachable behind it; we aggregate per-target flow
  over that region instead of scoring planets independently,
- **sustain**: production behind the anchor that can keep resupplying a breakthrough,
  damped by the anchor's own orbital-closing exposure (a multi-turn signal the
  do-nothing flow sim cannot see),
- **persistence**: hysteresis so the committed front is stable across turns and force
  accumulates on one side instead of re-scattering every turn.

State lives on the runtime memory (mutable dict), mirroring main_agent's module-level
persistence but per-instance so reused workers stay isolated.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .geometry import fleet_speed

WEDGE_ETA = 15           # enemy/neutral planets within this eta of the anchor form its wedge
SUPPORT_ETA = 20         # our planets within this eta of the anchor back its resupply
SUSTAIN_THREAT_K = 0.1   # anchor exposure damps sustain: sustain = backing / (1 + K*exposure)
SWITCH_MARGIN = 1.4      # a challenger front must beat the held one by this factor...
SWITCH_PERSIST = 3       # ...for this many consecutive turns before we switch


def fresh_state() -> dict:
    """Initial persistent objective state (store one per runtime memory)."""
    return {"objective": None, "challenger_id": None, "challenger_streak": 0}


def _eta_matrix(dist0: Tensor, ships: Tensor) -> Tensor:
    """``[P_src, P_tgt]`` integer travel-turn estimate ``ceil(dist / fleet_speed(ships_src))``."""
    speed = fleet_speed(ships.clamp(min=1.0)).view(-1, 1)        # [P_src, 1]
    return torch.ceil(dist0 / speed.clamp(min=1e-6))


def _score_fronts(obs, dist0, per_target_flow, exposure):
    """Per-anchor front score and wedge bookkeeping. All tensors over planet slots.

    Returns ``(front_score [P], wedge_mask [P,P], enemy_wedge [P])`` where
    ``wedge_mask[a, t]`` marks target ``t`` in anchor ``a``'s wedge.
    """
    P = int(obs.P)
    dtype = dist0.dtype
    eta = _eta_matrix(dist0, obs.ships.to(dtype))               # [P_a, P_t]
    attackable = (obs.is_enemy | obs.is_neutral)               # [P]
    wedge_mask = (eta <= float(WEDGE_ETA)) & attackable.view(1, P) & obs.alive.view(1, P)
    enemy_wedge = (wedge_mask & obs.is_enemy.view(1, P)).any(dim=1)              # [P_a]

    # Anchor-relative value: positive capture flow over the wedge, each target weighted
    # by proximity to the anchor (1/(1+eta)). This rewards a forward, focused springboard
    # near the high-flow targets over a diffuse central planet whose wedge sprawls -- so
    # the committed front concentrates on one side rather than boosting half the map.
    flow = per_target_flow.to(dtype).clamp(min=0.0)
    prox = 1.0 / (1.0 + eta)                                    # [P_a, P_t]
    value = (wedge_mask.to(dtype) * prox * flow.view(1, P)).sum(dim=1)          # [P_a]

    # backing production: our planets within SUPPORT_ETA of the anchor (eta[p, a]).
    support_mask = (eta <= float(SUPPORT_ETA)) & obs.owned.view(P, 1) & obs.alive.view(P, 1)
    backing = (support_mask.to(dtype) * obs.prod.to(dtype).view(P, 1)).sum(dim=0)   # [P_a]
    sustain = backing / (1.0 + float(SUSTAIN_THREAT_K) * exposure.to(dtype))         # [P_a]

    valid = obs.owned & obs.alive & enemy_wedge
    front_score = torch.where(valid, value * (1.0 + sustain),
                              torch.full_like(value, float("-inf")))
    return front_score, wedge_mask, enemy_wedge


def _slot_of(planet_ids: Tensor, pid: int) -> int | None:
    """Current slot holding game planet id ``pid``, or ``None`` if it's gone."""
    hit = (planet_ids == int(pid)).nonzero(as_tuple=False)
    return int(hit[0, 0].item()) if hit.numel() else None


def _adopt(front_score, wedge_mask, planet_ids, best_a: int) -> dict:
    wedge_slots = wedge_mask[best_a].nonzero(as_tuple=False).flatten()
    wedge_ids = {int(planet_ids[s].item()) for s in wedge_slots}
    return {
        "anchor_id": int(planet_ids[best_a].item()),
        "wedge_ids": wedge_ids,
        "score": float(front_score[best_a].item()),
        "committed_turns": 0,
    }


def select_front(obs, cache, *, per_target_flow, exposure, planet_ids, state):
    """Pick/maintain the committed front with hysteresis. Mutates ``state``.

    ``per_target_flow`` [P]: best competitive-flow of capturing each planet this turn
    (0/neg where none). ``exposure`` [P]: orbital-closing pressure. ``planet_ids`` [P]:
    game ids per slot (stable identity across turns). Returns ``(front_or_None,
    wedge_mask_P)`` -- ``wedge_mask_P`` [P] bool marks the committed front's wedge
    targets this turn (empty if no front).
    """
    P = int(obs.P)
    device = obs.device
    dist0 = cache.cross_dist[0]                                 # [P, P] centre dist now
    front_score, wedge_mask, enemy_wedge = _score_fronts(obs, dist0, per_target_flow, exposure)

    empty_mask = torch.zeros(P, dtype=torch.bool, device=device)
    any_valid = bool(torch.isfinite(front_score).any())
    if not any_valid:
        state["objective"] = None
        state["challenger_id"] = None
        state["challenger_streak"] = 0
        return None, empty_mask

    best_a = int(torch.argmax(front_score).item())
    best_score = float(front_score[best_a].item())
    obj = state["objective"]

    anchor_slot = _slot_of(planet_ids, obj["anchor_id"]) if obj else None
    held_enemy_wedge = bool(enemy_wedge[anchor_slot].item()) if anchor_slot is not None else False

    if obj is None or anchor_slot is None or not held_enemy_wedge:
        # No objective, lost the springboard, or cleared the region -> (re)select.
        state["objective"] = _adopt(front_score, wedge_mask, planet_ids, best_a)
        state["challenger_id"] = None
        state["challenger_streak"] = 0
    else:
        cur_score = float(front_score[anchor_slot].item())
        cand_id = int(planet_ids[best_a].item())
        if best_a != anchor_slot and best_score > cur_score * SWITCH_MARGIN:
            if cand_id == state["challenger_id"]:
                state["challenger_streak"] += 1
            else:
                state["challenger_id"] = cand_id
                state["challenger_streak"] = 1
            if state["challenger_streak"] >= SWITCH_PERSIST:
                state["objective"] = _adopt(front_score, wedge_mask, planet_ids, best_a)
                state["challenger_id"] = None
                state["challenger_streak"] = 0
        else:
            state["challenger_id"] = None
            state["challenger_streak"] = 0
            # Refresh held objective's score + wedge from its still-owned anchor.
            ws = wedge_mask[anchor_slot].nonzero(as_tuple=False).flatten()
            state["objective"]["score"] = cur_score
            state["objective"]["wedge_ids"] = {int(planet_ids[s].item()) for s in ws}
        state["objective"]["committed_turns"] += 1

    obj = state["objective"]
    # Build this turn's wedge mask from the committed anchor (by current slot).
    a_slot = _slot_of(planet_ids, obj["anchor_id"])
    if a_slot is None:
        return obj, empty_mask
    return obj, wedge_mask[a_slot]
