"""GameState -> fixed feature vector for Phi_win (state-level P(win|s)).

Perspective-normalized, fixed-size, GBT-friendly aggregation of the same state
the live agent sees. Keys are prefixed by feature *family* (`family__name`) so
the ablation harness can group them, and the families map onto the RL obs groups
(econ / projected / counts / inbound / threat / exposure_sec / comet).

`position_features(gs, view)` runs on a live `GameState`/`TacticalView`, so the
fitted model is usable as Phi at RL inference time (the requirement for it to be
a shaping potential).
"""
import math

from .. import config
from ..potential import _projected_strength, phi0
from ..tactical import TacticalView
from . import phase

FEATURE_VERSION = "pwin-feats-2"  # +counts__neutral_frac

FAMILIES = ("econ", "projected", "counts", "inbound", "threat",
            "exposure_sec", "comet")

_LOG_REF = math.log(config.SHIPS_LOG_REF)


def _ships_log(x):
    return math.log1p(max(0.0, x)) / _LOG_REF


def family_of(name):
    return name.split("__", 1)[0]


def position_features(gs, view=None):
    """Return an ordered dict of `family__name -> float` for one state.

    `view` (a TacticalView) is built if not supplied; pass a precomputed one to
    avoid recompute when callers already have it."""
    if view is None:
        view = TacticalView.from_gamestate(gs)

    f = {}
    total_strength = sum(gs.owner_strength.values()) or 1
    total_prod = sum(gs.owner_production.values()) or 1
    owned = [p for p in gs.planets if p.owner != -1 and p.id not in gs.comet_planet_ids]

    # --- econ ---------------------------------------------------------------
    f["econ__prod_share"] = gs.my_prod / total_prod
    f["econ__ship_share"] = gs.my_total / total_strength
    f["econ__planet_share"] = (len(gs.my_planets) / len(owned)) if owned else 0.0

    # --- projected (the win metric extrapolated; phi0 family) ---------------
    proj = _projected_strength(gs)
    proj_total = sum(proj.values()) or 1.0
    proj_me = proj.get(gs.player, 0.0)
    f["projected__share"] = proj_me / proj_total
    f["projected__phi0"] = phi0(gs)
    f["projected__me_log"] = _ships_log(proj_me)
    f["projected__enemy_log"] = _ships_log(proj_total - proj_me)

    # --- counts -------------------------------------------------------------
    f["counts__my_norm"] = len(gs.my_planets) / config.P_MAX
    f["counts__enemy_norm"] = len(gs.enemy_planets) / config.P_MAX
    f["counts__neutral_norm"] = len(gs.neutral_planets) / config.P_MAX
    f["counts__neutral_frac"] = phase.neutral_frac(gs)  # expansion progress
    f["counts__turn_norm"] = gs.turn / config.TOTAL_TURNS
    f["counts__turns_remaining_norm"] = max(0, config.TOTAL_TURNS - gs.turn) / config.TOTAL_TURNS
    f["counts__num_players"] = gs.num_players / 4.0
    f["counts__is_four_player"] = 1.0 if gs.is_four_player else 0.0

    # --- inbound (in-flight ships, summed over all planets) -----------------
    f["inbound__enemy_sum"] = _ships_log(sum(view.inbound_enemy.values()))
    f["inbound__friendly_sum"] = _ships_log(sum(view.inbound_friendly.values()))
    f["inbound__enemy_pressure_sum"] = _ships_log(sum(view.inbound_enemy_pressure.values()))

    # --- threat (my planets) ------------------------------------------------
    gaps = [g for (g, _e) in view.future_gap.values()]
    pos_gaps = [g for g in gaps if g > 0]
    f["threat__required_garrison_sum"] = _ships_log(sum(view.required_garrison.values()))
    f["threat__future_gap_sum"] = _ships_log(sum(pos_gaps))
    f["threat__num_threatened_norm"] = len(pos_gaps) / config.P_MAX
    f["threat__max_future_gap"] = _ships_log(max(gaps) if gaps else 0.0)

    # --- exposure / security (my planets) -----------------------------------
    exps = list(view.exposure.values())
    secs = list(view.security.values())
    f["exposure_sec__mean_exposure"] = _ships_log(sum(exps) / len(exps)) if exps else 0.0
    f["exposure_sec__max_exposure"] = _ships_log(max(exps)) if exps else 0.0
    f["exposure_sec__mean_security"] = (sum(secs) / len(secs)) if secs else 0.0
    f["exposure_sec__danger_zone_sum"] = _ships_log(sum(view.exposure_danger_zone.values()))

    # --- comet --------------------------------------------------------------
    f["comet__num_active"] = len(gs.comet_groups) / 8.0
    next_comet = next((s for s in config.COMET_SPAWN_STEPS if s > gs.turn), None)
    f["comet__turns_to_next"] = (
        min(next_comet - gs.turn, 50) / 50.0 if next_comet is not None else 1.0
    )

    return f
