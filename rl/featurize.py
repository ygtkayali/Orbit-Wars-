"""(GameState, TacticalView) -> ObsTensors.

Set-based, masked, perspective- and scale-normalized per the Phase-0 obs layout
in RL_ROADMAP.md. Descriptive features only (Tier 1-3); Tier-4 verdicts are
excluded. Positions use the FIXED 100x100 board scale (not rotated to
perspective); only identity/defense channels are perspective-dependent.

The my-source ETA matrix is computed once and shared by the edge tensor and the
concentration channels (reachable mass / arrival spread) -- the costly part,
flagged for vectorization under E3.
"""
import math
from dataclasses import dataclass

import numpy as np

from .geometry import intercept_travel_turns, fleet_speed

from . import config
from . import contract
from .masks import capture_need_from_eta

# concentration horizon (turns) for "reachable friendly mass within k"
CONCENTRATION_K = 15
_LOG_REF = math.log(config.SHIPS_LOG_REF)


def _ships_log(x):
    return math.log1p(max(0.0, x)) / _LOG_REF


def _polar(x, y):
    dx, dy = x - config.CENTER, y - config.CENTER
    r = math.hypot(dx, dy)
    if r < 1e-9:
        return 0.0, 0.0, 0.0, 1.0
    theta = math.atan2(dy, dx)
    return r / config.CORNER_DIST, math.sin(theta), math.cos(theta), r


def _eta_norm(eta):
    if eta is None or not math.isfinite(eta):
        return 1.0
    return min(int(eta), 50) / 50.0


def _crosses_sun(ax, ay, bx, by):
    # min distance from sun center to segment a-b
    l2 = (ax - bx) ** 2 + (ay - by) ** 2
    if l2 == 0.0:
        d = math.hypot(config.CENTER - ax, config.CENTER - ay)
    else:
        t = max(0.0, min(1.0, ((config.CENTER - ax) * (bx - ax) + (config.CENTER - ay) * (by - ay)) / l2))
        px, py = ax + t * (bx - ax), ay + t * (by - ay)
        d = math.hypot(config.CENTER - px, config.CENTER - py)
    return 1.0 if d < config.SUN_RADIUS else 0.0


@dataclass
class ObsTensors:
    planets: np.ndarray       # [P_MAX, DP] float32
    planet_mask: np.ndarray   # [P_MAX] bool
    fleets: np.ndarray        # [F_MAX, DF] float32
    fleet_mask: np.ndarray    # [F_MAX] bool
    glob: np.ndarray          # [DG] float32
    edges: np.ndarray         # [P_MAX, P_MAX, DE] float32 (source row, target row)
    planet_ids: np.ndarray    # [P_MAX] int (-1 pad)


def _enemy_ranks(gs):
    """owner -> rank-normalized strength position among enemies (0=strongest)."""
    enemies = sorted(
        (o for o in gs.owner_strength if o != gs.player),
        key=lambda o: gs.owner_strength[o], reverse=True,
    )
    denom = max(1, len(enemies) - 1)
    return {o: i / denom for i, o in enumerate(enemies)}


def featurize(gs, view):
    P, F = config.P_MAX, config.F_MAX
    planets = np.zeros((P, contract.DP), dtype=np.float32)
    planet_mask = np.zeros(P, dtype=bool)
    planet_ids = np.full(P, -1, dtype=np.int64)
    fleets = np.zeros((F, contract.DF), dtype=np.float32)
    fleet_mask = np.zeros(F, dtype=bool)
    edges = np.zeros((P, P, contract.DE), dtype=np.float32)

    PI, EI, GI, FI = contract.PLANET_IDX, contract.EDGE_IDX, contract.GLOBAL_IDX, contract.FLEET_IDX

    total_strength = sum(gs.owner_strength.values()) or 1
    enemy_rank = _enemy_ranks(gs)
    comet_set = gs.comet_planet_ids

    # comet expiry lookup: pid -> turns remaining on its path
    comet_remaining = {}
    for group in gs.comet_groups:
        idx = group.get("path_index", 0)
        for i, pid in enumerate(group.get("planet_ids", [])):
            paths = group.get("paths", [])
            if i < len(paths):
                comet_remaining[pid] = max(0, len(paths[i]) - idx)

    # row assignment (stable: order of gs.planets), capped at P_MAX
    rows = list(enumerate(gs.planets[:P]))
    row_of = {p.id: r for r, p in rows}
    my_rows = [r for r, p in rows if p.owner == gs.player and p.id not in comet_set]

    # --- per-planet channels ------------------------------------------------
    for r, p in rows:
        planet_mask[r] = True
        planet_ids[r] = p.id
        is_me = p.owner == gs.player
        is_neutral = p.owner == -1
        is_enemy = not is_me and not is_neutral
        r_norm, sin_t, cos_t, _ = _polar(p.x, p.y)
        orbiting = p.id in gs.orbiting_planet_ids
        is_comet = p.id in comet_set

        planets[r, PI["is_me"]] = 1.0 if is_me else 0.0
        planets[r, PI["is_neutral"]] = 1.0 if is_neutral else 0.0
        planets[r, PI["is_enemy"]] = 1.0 if is_enemy else 0.0
        planets[r, PI["enemy_rank_norm"]] = enemy_rank.get(p.owner, 0.0) if is_enemy else 0.0
        planets[r, PI["owner_strength_share"]] = (
            gs.owner_strength.get(p.owner, 0) / total_strength if p.owner != -1 else 0.0
        )
        planets[r, PI["x_rel"]] = (p.x - config.CENTER) / config.CENTER
        planets[r, PI["y_rel"]] = (p.y - config.CENTER) / config.CENTER
        planets[r, PI["r_norm"]] = r_norm
        planets[r, PI["sin_theta"]] = sin_t
        planets[r, PI["cos_theta"]] = cos_t
        planets[r, PI["is_orbiting"]] = 1.0 if orbiting else 0.0
        planets[r, PI["orbital_motion"]] = (
            (gs.angular_velocity - config.ANGVEL_MIN) / config.ANGVEL_MIN if orbiting else 0.0
        )
        planets[r, PI["ships_log"]] = _ships_log(p.ships)
        planets[r, PI["prod_norm"]] = p.production / config.PROD_MAX
        planets[r, PI["target_security"]] = view.target_security.get(p.id, 0.0)
        planets[r, PI["inbound_friendly"]] = _ships_log(view.inbound_friendly.get(p.id, 0))
        planets[r, PI["inbound_enemy"]] = _ships_log(view.inbound_enemy.get(p.id, 0))
        planets[r, PI["inbound_enemy_pressure"]] = _ships_log(view.inbound_enemy_pressure.get(p.id, 0.0))
        planets[r, PI["is_comet"]] = 1.0 if is_comet else 0.0
        planets[r, PI["comet_turns_to_expire"]] = (
            min(comet_remaining.get(p.id, 0), 40) / 40.0 if is_comet else 0.0
        )

        if is_me:
            level, t_eta = view.threat.get(p.id, (0.0, 0))
            gap, g_eta = view.future_gap.get(p.id, (0.0, 0))
            planets[r, PI["threat_level"]] = _ships_log(level)
            planets[r, PI["threat_eta"]] = _eta_norm(t_eta)
            planets[r, PI["required_garrison"]] = _ships_log(view.required_garrison.get(p.id, 0.0))
            planets[r, PI["future_gap"]] = _ships_log(max(0.0, gap))
            planets[r, PI["future_gap_eta"]] = _eta_norm(g_eta) if gap > 0 else 0.0
            planets[r, PI["exposure"]] = _ships_log(view.exposure.get(p.id, 0.0))
            planets[r, PI["exposure_danger_zone"]] = _ships_log(view.exposure_danger_zone.get(p.id, 0.0))
            planets[r, PI["combat_readiness"]] = _ships_log(view.combat_readiness.get(p.id, 0.0))
        if is_enemy:
            planets[r, PI["in_my_danger_zone"]] = 1.0 if view.in_my_danger_zone.get(p.id, False) else 0.0

    # nearest-distance relational channels (over rows)
    my_xy = [(gs.planet_by_id[planet_ids[r]].x, gs.planet_by_id[planet_ids[r]].y) for r in my_rows]
    enemy_rows = [r for r, p in rows if p.owner not in (gs.player, -1) and p.id not in comet_set]
    enemy_xy = [(gs.planet_by_id[planet_ids[r]].x, gs.planet_by_id[planet_ids[r]].y) for r in enemy_rows]
    for r, p in rows:
        dmin_my = min((math.hypot(p.x - x, p.y - y) for x, y in my_xy if (x, y) != (p.x, p.y)), default=0.0)
        dmin_en = min((math.hypot(p.x - x, p.y - y) for x, y in enemy_xy if (x, y) != (p.x, p.y)), default=0.0)
        planets[r, PI["dist_my_nearest"]] = dmin_my / config.CORNER_DIST
        planets[r, PI["dist_enemy_nearest"]] = dmin_en / config.CORNER_DIST

    # --- my-source ETA matrix (shared by edges + concentration) -------------
    # eta[src_row][tgt_row]; computed with the source's current ships as the
    # send reference (cheap, single iteration of intercept).
    for sr in my_rows:
        src = gs.planet_by_id[planet_ids[sr]]
        send_ref = max(1, int(src.ships))
        avail = int(src.ships)
        for tr, tp in rows:
            if tr == sr:
                continue
            eta = intercept_travel_turns(
                send_ref, src.x, src.y, tp.id,
                gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
            )
            need = capture_need_from_eta(gs, src, tp, eta)
            edges[sr, tr, EI["eta_norm"]] = _eta_norm(eta)
            edges[sr, tr, EI["capture_need_norm"]] = _ships_log(need)
            edges[sr, tr, EI["distance_norm"]] = math.hypot(src.x - tp.x, src.y - tp.y) / config.CORNER_DIST
            edges[sr, tr, EI["crosses_sun"]] = _crosses_sun(src.x, src.y, tp.x, tp.y)
            edges[sr, tr, EI["available_at_s_norm"]] = _ships_log(avail)
            edges[sr, tr, EI["capturable_now"]] = 1.0 if avail >= need else 0.0
            if tp.owner == gs.player:
                gap, g_eta = view.future_gap.get(tp.id, (0.0, 0))
                edges[sr, tr, EI["eta_vs_future_gap"]] = 1.0 if (gap > 0 and eta <= g_eta) else 0.0

    # concentration channels (all planets as potential targets)
    for tr, tp in rows:
        etas, masses = [], 0.0
        for sr in my_rows:
            if sr == tr:
                continue
            eta = edges[sr, tr, EI["eta_norm"]] * 50.0
            etas.append(eta)
            if eta <= CONCENTRATION_K:
                masses += gs.planet_by_id[planet_ids[sr]].ships
        if etas:
            planets[tr, PI["reachable_friendly_mass_k"]] = _ships_log(masses)
            planets[tr, PI["min_arrival_eta"]] = _eta_norm(min(etas))
            planets[tr, PI["arrival_spread"]] = _eta_norm(max(etas) - min(etas))

    # --- fleets -------------------------------------------------------------
    for r, f in enumerate(gs.fleets[:F]):
        fleet_mask[r] = True
        is_mine = f.owner == gs.player
        fr_norm, fsin, fcos, _ = _polar(f.x, f.y)
        dmin_my = min((math.hypot(f.x - x, f.y - y) for x, y in my_xy), default=0.0)
        fleets[r, FI["is_mine"]] = 1.0 if is_mine else 0.0
        fleets[r, FI["is_enemy"]] = 0.0 if is_mine else 1.0
        fleets[r, FI["enemy_rank_norm"]] = 0.0 if is_mine else enemy_rank.get(f.owner, 0.0)
        fleets[r, FI["ships_log"]] = _ships_log(f.ships)
        fleets[r, FI["fleet_speed_norm"]] = fleet_speed(f.ships) / config.MAX_FLEET_SPEED
        fleets[r, FI["r_norm"]] = fr_norm
        fleets[r, FI["sin_theta"]] = fsin
        fleets[r, FI["cos_theta"]] = fcos
        fleets[r, FI["heading_sin"]] = math.sin(f.angle)
        fleets[r, FI["heading_cos"]] = math.cos(f.angle)
        fleets[r, FI["dist_to_my_nearest"]] = dmin_my / config.CORNER_DIST
        fleets[r, FI["from_planet_ref"]] = (row_of.get(f.from_planet_id, -1) + 1) / config.P_MAX

    # --- global -------------------------------------------------------------
    glob = np.zeros(contract.DG, dtype=np.float32)
    total_prod = sum(gs.owner_production.values()) or 1
    owned = [p for p in gs.planets if p.owner != -1 and p.id not in comet_set]
    my_inflight = sum(f.ships for f in gs.my_fleets)
    enemy_inflight = sum(f.ships for f in gs.enemy_fleets)
    glob[GI["turn_norm"]] = gs.turn / config.TOTAL_TURNS
    glob[GI["turns_remaining_norm"]] = max(0, config.TOTAL_TURNS - gs.turn) / config.TOTAL_TURNS
    glob[GI["is_four_player"]] = 1.0 if gs.is_four_player else 0.0
    glob[GI["prod_share"]] = gs.my_prod / total_prod
    glob[GI["ship_share"]] = gs.my_total / total_strength
    glob[GI["planet_share"]] = (len(gs.my_planets) / len(owned)) if owned else 0.0
    glob[GI["my_ships_log"]] = _ships_log(gs.my_total)
    glob[GI["my_inflight_log"]] = _ships_log(my_inflight)
    glob[GI["enemy_ships_log"]] = _ships_log(gs.enemy_total)
    glob[GI["enemy_inflight_log"]] = _ships_log(enemy_inflight)
    glob[GI["my_count_norm"]] = len(gs.my_planets) / config.P_MAX
    glob[GI["enemy_count_norm"]] = len(gs.enemy_planets) / config.P_MAX
    glob[GI["neutral_count_norm"]] = len(gs.neutral_planets) / config.P_MAX
    glob[GI["angular_velocity_norm"]] = (gs.angular_velocity - config.ANGVEL_MIN) / config.ANGVEL_MIN
    glob[GI["num_active_comets_norm"]] = len(gs.comet_groups) / 8.0
    next_comet = next((s for s in config.COMET_SPAWN_STEPS if s > gs.turn), None)
    glob[GI["turns_to_next_comet_norm"]] = (
        min(next_comet - gs.turn, 50) / 50.0 if next_comet is not None else 1.0
    )
    glob[GI["strongest_enemy_share"]] = gs.strongest_enemy_strength / total_strength
    glob[GI["weakest_enemy_share"]] = gs.weakest_enemy_strength / total_strength

    return ObsTensors(planets, planet_mask, fleets, fleet_mask, glob, edges, planet_ids)
