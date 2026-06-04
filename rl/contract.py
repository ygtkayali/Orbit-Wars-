"""Frozen observation + action schema (Phase 0).

The channel-name tuples below ARE the contract: their order defines the index
of each feature in the corresponding tensor. `featurize.py` writes features by
looking these names up via the *_IDX maps, so the encoder and the featurizer
can never silently drift. Appending a channel is backward-compatible; inserting
or reordering is a contract change (bump config.CONTRACT_VERSION).
"""
from dataclasses import dataclass

from . import config

# ---------------------------------------------------------------------------
# Planet token channels (Dp). Defense-group channels are my-planets-only
# (zero elsewhere); threat-on-enemy is enemy-only; comet channels comet-only.
# ---------------------------------------------------------------------------
PLANET_CHANNELS = (
    # identity (perspective-normalized)
    "is_me", "is_neutral", "is_enemy", "enemy_rank_norm", "owner_strength_share",
    # geometry (fixed board scale)
    "x_rel", "y_rel", "r_norm", "sin_theta", "cos_theta", "is_orbiting", "orbital_motion",
    # economy
    "ships_log", "prod_norm",
    # relational
    "dist_my_nearest", "dist_enemy_nearest", "target_security",
    # inbound
    "inbound_friendly", "inbound_enemy", "inbound_enemy_pressure",
    # defense (my planets only, else 0)
    "threat_level", "threat_eta", "required_garrison", "future_gap", "future_gap_eta",
    "exposure", "exposure_danger_zone", "combat_readiness",
    # threat-on-enemy (enemy planets only)
    "in_my_danger_zone",
    # concentration
    "reachable_friendly_mass_k", "min_arrival_eta", "arrival_spread",
    # comet
    "is_comet", "comet_turns_to_expire",
)

# ---------------------------------------------------------------------------
# Fleet token channels (Df). Fleets are deliberately raw so the net can reason
# about individual waves. The two eta_* channels are reserved (computed cheap
# or left 0 in Phase 1; vectorized later under E3).
# ---------------------------------------------------------------------------
FLEET_CHANNELS = (
    "is_mine", "is_enemy", "enemy_rank_norm",
    "ships_log", "fleet_speed_norm",
    "r_norm", "sin_theta", "cos_theta",
    "heading_sin", "heading_cos",
    "dist_to_my_nearest", "from_planet_ref",
    "eta_to_impact", "impact_is_mine",
)

# ---------------------------------------------------------------------------
# Global summary vector (Dg). Tier-4 verdicts (advantage, posture, score) are
# intentionally excluded.
# ---------------------------------------------------------------------------
GLOBAL_CHANNELS = (
    "turn_norm", "turns_remaining_norm", "is_four_player",
    "prod_share", "ship_share", "planet_share",
    "my_ships_log", "my_inflight_log", "enemy_ships_log", "enemy_inflight_log",
    "my_count_norm", "enemy_count_norm", "neutral_count_norm",
    "angular_velocity_norm",
    "num_active_comets_norm", "turns_to_next_comet_norm",
    "strongest_enemy_share", "weakest_enemy_share",
)

# ---------------------------------------------------------------------------
# Edge channels (De), indexed [my_source_row, target_row]. The costly tensor
# (iterative intercept); compute once/turn, cache, vectorize (E3).
# ---------------------------------------------------------------------------
EDGE_CHANNELS = (
    "eta_norm", "capture_need_norm", "distance_norm", "crosses_sun",
    "available_at_s_norm", "capturable_now", "eta_vs_future_gap",
)

# derived dims
DP = len(PLANET_CHANNELS)
DF = len(FLEET_CHANNELS)
DG = len(GLOBAL_CHANNELS)
DE = len(EDGE_CHANNELS)

# name -> index maps (used by featurize to stay in sync with this order)
PLANET_IDX = {n: i for i, n in enumerate(PLANET_CHANNELS)}
FLEET_IDX = {n: i for i, n in enumerate(FLEET_CHANNELS)}
GLOBAL_IDX = {n: i for i, n in enumerate(GLOBAL_CHANNELS)}
EDGE_IDX = {n: i for i, n in enumerate(EDGE_CHANNELS)}


# ---------------------------------------------------------------------------
# Action schema
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LaunchToken:
    """One launch in a turn's autoregressive set.

    `source_row` / `target_row` are row indices into the planet tensor
    (0..P_MAX-1), not planet ids. `amount_bucket` indexes config.AMOUNT_BUCKETS.
    The set is terminated by STOP, which is simply the end of the list.
    """
    source_row: int
    target_row: int
    amount_bucket: int


# A StructuredAction is an ordered list[LaunchToken], length 0..K_MAX_LAUNCHES.
StructuredAction = list


def priority_for(target_owner: int, player: int) -> str:
    """Intent priority is inferable from target ownership (no separate head)."""
    if target_owner == player:
        return "reinforce"
    if target_owner == -1:
        return "expand"
    return "attack"


__all__ = [
    "PLANET_CHANNELS", "FLEET_CHANNELS", "GLOBAL_CHANNELS", "EDGE_CHANNELS",
    "PLANET_IDX", "FLEET_IDX", "GLOBAL_IDX", "EDGE_IDX",
    "DP", "DF", "DG", "DE",
    "LaunchToken", "StructuredAction", "priority_for",
]
