from __future__ import annotations

import os
import sys

# Make the sibling ``orbit_lite`` package importable wherever this file runs:
# loaded in place, dropped at a submission-archive root, or exec'd by
# kaggle_environments with no ``__file__`` (fall back to the working dir).
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
from torch import Tensor

from orbit_lite.geometry import fleet_speed
from orbit_lite.intercept_aim import intercept_angle
from orbit_lite.movement import MovementConfig, PlanetMovement
from orbit_lite.movement_step import (
    apply_private_planned_launches,
    concat_launch_entries,
    disambiguate_duplicate_launches,
    ensure_planet_movement,
    infer_planned_launches_from_entries,
)
from orbit_lite.obs import parse_obs
from orbit_lite.distance_cache import build_distance_cache
from orbit_lite.planner_core import (
    _candidate_indices,
    _empty_entries,
    _greedy_select,
    _stable_argmax,
    _plan_regroup,
    build_target_shortlist,
    capture_floor,
    empty_action_row,
    entries_to_sparse_payload,
    exposure_pressure,
    largest_initial_player_count,
    make_launch_set,
    reachable_mask,
    reinforcement_timing_factor,
    safe_drain,
    score_candidates,
)
from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves
from orbit_lite.objective import fresh_state, select_front


# Score handicap applied to policy-mode staging candidates (see plan_lite_waves).
STAGE_SCORE_HANDICAP = 6.0


class ProducerLiteConfig:
    """Behaviour knobs.  """

    __slots__ = (
        "horizon",
        "max_sources_per_lane",
        "max_offensive_targets",
        "max_defensive_targets",
        "max_waves_per_turn",
        "roi_threshold",
        "min_ships_to_launch",
        "exposure_weight",
        "objective_weight",
        "tail_value_weight",
        "weak_rival_boost",
        "denial_strength_tilt",
        "enable_regroup",
        "max_regroup_time",
        "regroup_pressure_delta_min",
        "max_regroup_sources_per_lane",
        "max_regroup_targets_per_source",
        "regroup_pressure_norm",
        "regroup_time_penalty_weight",
    )

    def __init__(
        self,
        *,
        horizon: int = 18,
        max_sources_per_lane: int = 12,
        max_offensive_targets: int = 12,
        max_defensive_targets: int = 4,
        max_waves_per_turn: int = 6,
        roi_threshold: float = 1.5,
        min_ships_to_launch: float = 4.0,
        exposure_weight: float = 0.1,
        objective_weight: float = 0.4,
        tail_value_weight: float = 2.0,
        weak_rival_boost: float = 0.2,
        denial_strength_tilt: float = 0.2,
        enable_regroup: bool = True,
        max_regroup_time: float = 7.0,
        regroup_pressure_delta_min: float = 0.25,
        max_regroup_sources_per_lane: int = 6,
        max_regroup_targets_per_source: int = 7,
        regroup_pressure_norm: str = "none",
        regroup_time_penalty_weight: float = 1e-3,
    ) -> None:
        self.horizon = horizon
        self.max_sources_per_lane = max_sources_per_lane
        self.max_offensive_targets = max_offensive_targets
        self.max_defensive_targets = max_defensive_targets
        self.max_waves_per_turn = max_waves_per_turn
        self.roi_threshold = roi_threshold
        self.min_ships_to_launch = min_ships_to_launch
        self.exposure_weight = exposure_weight
        self.objective_weight = objective_weight
        self.tail_value_weight = tail_value_weight
        self.weak_rival_boost = weak_rival_boost
        self.denial_strength_tilt = denial_strength_tilt
        self.enable_regroup = enable_regroup
        self.max_regroup_time = max_regroup_time
        self.regroup_pressure_delta_min = regroup_pressure_delta_min
        self.max_regroup_sources_per_lane = max_regroup_sources_per_lane
        self.max_regroup_targets_per_source = max_regroup_targets_per_source
        self.regroup_pressure_norm = regroup_pressure_norm
        self.regroup_time_penalty_weight = regroup_time_penalty_weight

    def replace(self, **overrides) -> "ProducerLiteConfig":
        values = {name: getattr(self, name) for name in self.__slots__}
        values.update(overrides)
        return type(self)(**values)


def _movement_config(config: ProducerLiteConfig, *, player_count: int) -> MovementConfig:
    """MovementConfig: fleet tracking on, horizon = config.horizon."""
    return MovementConfig(
        movement_horizon=int(config.horizon),
        drift_epsilon=1e-3,
        track_fleets=True,
        player_count=int(player_count),
        max_tracked_fleets=128,
    )


def cheap_enemy_pressure(obs, cache, *, horizon: float, player_id: int,
                         friendly: bool = False) -> Tensor:
    """Cheap reachable-enemy-mass proxy per planet — ``[P]``.

    Consumed only as the **regroup gradient** (rank owned planets by how stressed
    they are, move ships up the gradient). For each planet ``t``, sums a
    distance-decayed share of every enemy source's **current** garrison that could
    straight-line reach ``t`` within ``horizon`` turns, using the step-0 centre
    distance ``cross_dist[0]``. The decay ``(1 - d/(speed·H))₊`` weights nearer
    enemies more, giving a graded frontline signal in ship-mass units.

    Approximations: ignores target orbital drift over the horizon, production
    accrued in flight, the per-owner split, and in-flight enemy fleets. Pure
    arithmetic on cached tensors
    """
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    if P == 0:
        return torch.zeros(P, dtype=dtype, device=device)
    d0 = cache.cross_dist[0].to(dtype)                                   # [src, tgt] current centre dist
    ships = obs.ships.to(dtype)
    speeds = fleet_speed(ships.clamp(min=1e-6))                          # [P]
    reach_dist = (speeds.view(P, 1) * float(horizon)).clamp(min=1e-6)    # [src, 1]
    # ``friendly=True`` flips the mass mask to OWN garrisons: same decayed
    # reachability sum, but measuring my support weight instead of the threat.
    if friendly:
        mass = obs.alive & (obs.owner_abs == int(player_id))             # [P]
    else:
        mass = obs.alive & (obs.owner_abs >= 0) & (obs.owner_abs != int(player_id))
    eye = torch.eye(P, device=device, dtype=torch.bool)
    valid = mass.view(P, 1) & obs.alive.view(1, P) & ~eye               # [src, tgt]
    decay = (1.0 - d0 / reach_dist).clamp(min=0.0)                       # nearer enemy -> heavier
    contrib = torch.where(valid, ships.view(P, 1) * decay, torch.zeros_like(decay))
    return contrib.sum(dim=0)                                            # [P] summed over sources


def plan_lite_waves(
    *,
    movement: PlanetMovement,
    obs,
    obs_tensors: dict,
    cache,
    garrison_status,
    prod: Tensor,
    alive_by_step: Tensor,
    config: ProducerLiteConfig,
    player_count: int,
    memory=None,
    score_adjust=None,
    select_fn=None,
    stage_targets: int = 0,
):
    """Single-size, single-source attack planner + regroup.

    Builds exactly one candidate per ``(source, target)`` shortlist pair — fleet
    size = the source's max garrison launch (``safe_drain``) — scores them with the
    exact competitive flow diff, and greedily fires the best wave per target up to
    ``max_waves_per_turn``. Returns the combined ``LaunchEntries`` (attack waves ++
    regroup).
    """
    P = obs.P
    device = obs.device
    dtype = obs.ships.dtype
    pid = int(obs.player_id)

    H_axis = int(garrison_status.ships.shape[-1])
    H = max(H_axis - 1, 0)
    K_eta = max(1, min(int(config.horizon), H))
    W = max(1, int(config.max_waves_per_turn))

    source_mask = obs.owned & obs.alive & (obs.ships >= float(config.min_ships_to_launch))
    if not bool(source_mask.any()):
        return _empty_entries(device, dtype)

    S_cap = max(1, min(int(config.max_sources_per_lane), P))
    source_idx, source_exists = _candidate_indices(obs.ships, source_mask, S_cap)
    target_idx, target_exists = build_target_shortlist(
        obs, obs_tensors, garrison_status, cache,
        config=config, K_eta=K_eta, H=H, prod=prod, source_mask=source_mask,
    )

    # Staging widening (policy mode only, ``stage_targets > 0``): competition
    # replay forensics — 73% of winners' launches are own->own logistics, and
    # the flow score can't value them, so the normal shortlist never offers
    # them. Append the top owned planets by reachable enemy pressure as extra
    # (reinforcement) targets; the learned re-ranker decides if/when to use
    # them. The plain script path (stage_targets=0) is untouched.
    n_targets_pre_stage = int(target_idx.shape[0])
    if stage_targets > 0:
        own_mask = obs.owned & obs.alive
        if bool(own_mask.any()):
            press = cheap_enemy_pressure(obs, cache, horizon=float(K_eta), player_id=pid)
            ranked = torch.where(own_mask, press.to(dtype),
                                 torch.full_like(press.to(dtype), float("-inf")))
            k_stage = min(int(stage_targets), int(own_mask.sum()))
            stage_idx = torch.argsort(ranked, descending=True, stable=True)[:k_stage]
            dup = (stage_idx.view(-1, 1) == target_idx.view(1, -1)).any(dim=1)
            stage_idx = stage_idx[~dup]
            if stage_idx.numel() > 0:
                target_idx = torch.cat([target_idx, stage_idx])
                target_exists = torch.cat(
                    [target_exists,
                     torch.ones(stage_idx.numel(), dtype=torch.bool, device=device)])

    if not bool(target_exists.any()):
        return _empty_entries(device, dtype)
    S = int(source_idx.shape[0])
    T = int(target_idx.shape[0])
    target_is_mine = obs.owned[target_idx.clamp(0, P - 1)]                       # [T]

    source_ships = obs.ships[source_idx.clamp(0, P - 1)].to(dtype)                # [S]
    H_eff = torch.full((), float(H), dtype=dtype, device=device)
    drain = safe_drain(
        garrison_status, source_idx=source_idx, source_ships=source_ships,
        H_eff=H_eff, player_id=pid,
    )                                                                            # [S]

    # Uniform reach cap = K_eta (= horizon).
    eta_cap = torch.full((T,), float(K_eta), dtype=dtype, device=device)          # [T]

    floor = capture_floor(
        garrison_status, target_idx=target_idx, k_max=K_eta,
        capture_overhead=1.0, player_id=pid,
    )                                                                            # [T, K]
    K = int(floor.shape[-1])

    # --- single fleet size = the max garrison launch (safe_drain) ---------------
    # Engine needs integer ship counts; floor (never exceed what's available).
    sizes = drain.view(S, 1).expand(S, T).floor()                                # [S, T]

    # Strict-superset reachability precheck (always on): defers the body screen to
    # candidates that can physically reach the target in time.
    active = reachable_mask(
        movement, source_idx=source_idx, target_idx=target_idx,
        fleet_sizes=sizes.unsqueeze(-1), eta_cap=eta_cap,
    ).squeeze(-1)                                                                # [S, T]
    aim = intercept_angle(
        movement,
        source_idx.unsqueeze(1),                                                 # [S, 1]
        target_idx.unsqueeze(0),                                                 # [1, T]
        sizes,                                                                    # [S, T]
        active=active,
    )
    angle = aim["angle"]                                                         # [S, T]
    eta = aim["eta"]
    viable = aim["viable"] & (eta <= eta_cap.view(1, T))

    # Capture-floor gate at each fleet's arrival turn (defenders grow with k). The
    # single size must clear the defender it lands on (size >= floor_at_arr). Owned
    # targets have floor 1 (reinforcement), so any positive send clears.
    if K > 0:
        k_arr = (eta.clamp(min=1.0, max=float(K)).ceil().long() - 1).clamp(0, K - 1)  # [S,T]
        floor_at_arr = floor.unsqueeze(0).expand(S, T, K).gather(-1, k_arr.unsqueeze(-1)).squeeze(-1)
    else:
        floor_at_arr = torch.ones(S, T, dtype=dtype, device=device)
    clears_floor = sizes >= floor_at_arr                                         # [S, T]

    src_neq_tgt = source_idx.view(S, 1) != target_idx.view(1, T)
    valid = (
        viable & clears_floor & (sizes >= 1.0) & src_neq_tgt
        & source_exists.view(S, 1) & target_exists.view(1, T)
    )                                                                            # [S, T]

    # --- pack one candidate per (source, target); contributor axis L = 1 --------
    L = 1
    C = S * T
    cand_src = source_idx.view(S, 1).expand(S, T).reshape(C, L)
    cand_tgt_slot = target_idx.view(1, T).expand(S, T).reshape(C)
    cand_tgt_short = torch.arange(T, device=device).view(1, T).expand(S, T).reshape(C)
    cand_send = torch.where(valid, sizes, torch.zeros_like(sizes)).reshape(C, L)
    cand_angle = angle.reshape(C, L)
    cand_eta = torch.where(valid, eta, torch.ones_like(eta)).reshape(C, L)
    cand_active = valid.reshape(C, L)
    cand_valid = valid.reshape(C)
    cand_is_def = target_is_mine[cand_tgt_short]                                  # [C]

    launches = make_launch_set(
        source_slots=cand_src,
        target_slots=cand_tgt_slot.unsqueeze(-1).expand(C, L),
        ships=cand_send,
        eta=cand_eta,
        valid=cand_active & cand_valid.unsqueeze(-1),
        player_id=pid,
    )

    # FFA opponent model (player_count > 2 only): per-rival strength = garrison
    # + 10*production. Drives (a) the strength-tilted denial mean — denying the
    # leader counts slightly more than denying the dying (a tie-break, not a
    # focus) — and (b) the weakest-rival carve-up boost below.
    opp_weights = None
    weakest_owner = None
    A = int(player_count)
    if A > 2:
        strength = torch.zeros(A, dtype=dtype, device=device)
        for a in range(A):
            mask = obs.alive & (obs.owner_abs == a)
            strength[a] = ((obs.ships.to(dtype) * mask).sum()
                           + 10.0 * (obs.prod.to(dtype) * mask).sum())
        live = strength > 0
        live[pid] = False
        n_live = int(live.sum())
        lam = min(1.0, max(0.0, float(config.denial_strength_tilt)))
        if n_live > 0 and lam > 0.0:
            share = torch.where(live, strength, torch.zeros_like(strength))
            share = share / share.sum().clamp(min=1e-6)
            uniform = live.to(dtype) / n_live
            opp_weights = (1.0 - lam) * uniform + lam * share
        if n_live > 0 and float(config.weak_rival_boost) > 0.0:
            masked = torch.where(live, strength,
                                 torch.full_like(strength, float("inf")))
            weakest_owner = int(_stable_argmax(-masked).item())

    score = score_candidates(
        garrison_status, prod=prod, alive_by_step=alive_by_step,
        player_count=int(player_count), launches=launches, player_id=pid,
        tail_turns=float(config.tail_value_weight), opp_weights=opp_weights,
    )                                                                            # [C]
    score = torch.where(cand_valid, score, torch.full_like(score, float("-inf")))

    # Staging score handicap: staging candidates must be invisible to SAMPLED
    # decoding at zero residual, just as they are to argmax (their raw flow
    # scores sit near zero — within softmax range of real choices, which
    # wrecks exploration). The learned residual lifts specific staging moves
    # past the handicap when the hold-ability features justify it.
    if stage_targets > 0 and T > n_targets_pre_stage:
        is_stage = cand_tgt_short >= n_targets_pre_stage
        score = torch.where(is_stage & torch.isfinite(score),
                            score - STAGE_SCORE_HANDICAP, score)

    # Weakest-rival carve-up boost: every winner in the studied 4p replays mass-
    # captured a collapsing player's planets; boost positive-score captures of the
    # weakest live rival. Multiplicative on the flow score, whose horizon/eta decay
    # already prices distance — so a far weakest rival doesn't cause overextension.
    if weakest_owner is not None:
        tgt_owner = obs.owner_abs[cand_tgt_slot.clamp(0, P - 1)]
        is_weak_tgt = (tgt_owner == weakest_owner) & ~cand_is_def
        score = score + torch.where(is_weak_tgt & (score > 0.0),
                                    score * float(config.weak_rival_boost),
                                    torch.zeros_like(score))

    # Exposure pressure feeds two reverse-ported signals -- the offense penalty below and
    # the objective's sustain term -- so compute it once if either is active.
    need_exposure = float(config.exposure_weight) > 0.0 or float(config.objective_weight) > 0.0
    exposure = exposure_pressure(movement, obs, horizon=K_eta) if need_exposure else None  # [P]

    # Offense-side exposure penalty (reverse-port of main_agent.compute_exposure_pressure):
    # discount captures of targets that orbitally-closing enemy planets -- not yet
    # launched, so invisible to the do-nothing flow sim -- can collapse on. Defensive
    # flips (own planets) are exempt; -inf invalid cells stay -inf under subtraction.
    if float(config.exposure_weight) > 0.0:
        exp_at_tgt = exposure[cand_tgt_slot.clamp(0, P - 1)]                       # [C]
        penalty = torch.where(cand_is_def, torch.zeros_like(exp_at_tgt),
                              float(config.exposure_weight) * exp_at_tgt)
        score = score - penalty

    # Committed-front objective (reverse-port of main_agent.objective): boost positive-flow
    # captures inside the persistent front's wedge so fire concentrates on one side across
    # turns (hysteresis lives in select_front). Best per-target flow drives front selection;
    # defensive flips are exempt. score*(1+w) on wedge captures == OBJECTIVE_SCORE_MULT.
    if float(config.objective_weight) > 0.0 and memory is not None:
        best_short = score.view(S, T).amax(dim=0)                                 # [T] best flow/target
        best_short = torch.where(torch.isfinite(best_short), best_short,
                                 torch.zeros_like(best_short))
        ptf = torch.zeros(P, dtype=dtype, device=device).scatter_reduce(
            0, target_idx.clamp(0, P - 1), best_short, reduce="amax", include_self=True)
        planet_ids = obs_tensors["planets"][..., 0].long()
        front, wedge_mask_P = select_front(
            obs, cache, per_target_flow=ptf, exposure=exposure,
            planet_ids=planet_ids, state=memory.objective_state)
        if front is not None:
            cand_wedge = wedge_mask_P[cand_tgt_slot.clamp(0, P - 1)] & ~cand_is_def
            boost = torch.where(cand_wedge & (score > 0.0),
                                score * float(config.objective_weight),
                                torch.zeros_like(score))
            score = score + boost

    # Optional residual re-scorer hook (prod_rl Phase 0): receives the planner's
    # own candidate tensors and returns a [C] residual added to the final score.
    # Invalid (-inf) cells are preserved so greedy masking is unaffected; the
    # default None leaves this code path identical to the base agent.
    if score_adjust is not None:
        # Reachable-mass pressure both ways (the regroup gradient, computed
        # here for the policy too): enemy side = recapture threat the
        # do-nothing flow projection is blind to; friendly side = my ability
        # to sustain a capture. Competition-loss forensics: every losing game
        # showed capture-churn (0/96 captures held) at exactly the targets
        # where this gap was unfavorable.
        enemy_press = cheap_enemy_pressure(obs, cache, horizon=float(K_eta), player_id=pid)
        friendly_press = cheap_enemy_pressure(obs, cache, horizon=float(K_eta),
                                              player_id=pid, friendly=True)
        residual = score_adjust(
            {
                "score": score,                                    # [C] final scripted score
                "source": cand_src.squeeze(-1),                    # [C] source planet slot
                "target": cand_tgt_slot,                           # [C] target planet slot
                "send": cand_send.squeeze(-1),                     # [C] fleet size
                "eta": cand_eta.squeeze(-1),                       # [C] arrival turns
                "floor_margin": (sizes - floor_at_arr).reshape(C), # [C] size − capture floor
                "is_defensive": cand_is_def,                       # [C] bool, own-planet target
                "valid": cand_valid,                               # [C] bool
                "exposure": exposure,                              # [P] or None
                # dynamics oracles (read-only; consumed by prod_rl featurizer):
                "garrison_status": garrison_status,                # do-nothing projections + arrivals_by_owner
                "enemy_pressure": enemy_press,                     # [P] reachable enemy mass
                "friendly_pressure": friendly_press,               # [P] reachable own mass
                "player_id": pid,
                "player_count": int(player_count),
                "horizon": K_eta,
            },
            obs,
        )
        score = torch.where(cand_valid, score + residual.to(score.dtype), score)

    wave_entries, leftover = _greedy_select(
        P=P, W=W, device=device, dtype=dtype, score=score,
        cand_src=cand_src, cand_send=cand_send, cand_angle=cand_angle, cand_eta=cand_eta,
        cand_active=cand_active, cand_tgt_slot=cand_tgt_slot, cand_tgt_short=cand_tgt_short,
        cand_is_def=cand_is_def, source_budget=obs.ships.to(dtype).clone(),
        target_exists=target_exists, roi_threshold=float(config.roi_threshold),
        select_fn=select_fn,
    )

    if not bool(config.enable_regroup):
        return wave_entries
    enemy_mass = cheap_enemy_pressure(obs, cache, horizon=float(K_eta), player_id=pid)  # [P]
    regroup_entries = _plan_regroup(
        movement=movement, obs=obs, obs_tensors=obs_tensors, garrison_status=garrison_status,
        leftover=leftover, original_ships=obs.ships.to(dtype), pressure=enemy_mass,
        config=config, H=H,
    )
    return concat_launch_entries([wave_entries, regroup_entries])


def run_turn(obs_tensors: dict, *, config: ProducerLiteConfig, player_count: int, memory,
             score_adjust=None, select_fn=None, stage_targets: int = 0) -> dict:
    """Full per-turn pipeline: build movement → plan single-size waves + regroup → emit.

    ``memory`` must expose a mutable ``movement`` attribute (the rolling cache).
    """
    device = obs_tensors["planets"].device
    obs = parse_obs(obs_tensors)
    P = obs.P
    if P == 0:
        return empty_action_row(device)

    movement = ensure_planet_movement(
        obs_tensors=obs_tensors,
        expected_cfg=_movement_config(config, player_count=int(player_count)),
        cached_movement=getattr(memory, "movement", None),
    )
    memory.movement = movement
    cache = build_distance_cache(movement, max_k=int(config.horizon))
    H = int(config.horizon)
    status = movement.garrison_status(max_horizon=H)
    alive_by_step = movement.alive_by_step[: H + 1]

    entries = plan_lite_waves(
        movement=movement, obs=obs, obs_tensors=obs_tensors, cache=cache,
        garrison_status=status, prod=movement.planet_prod,
        alive_by_step=alive_by_step, config=config, player_count=int(player_count),
        memory=memory, score_adjust=score_adjust, select_fn=select_fn,
        stage_targets=stage_targets,
    )
    entries = disambiguate_duplicate_launches(entries)
    launches = infer_planned_launches_from_entries(
        obs_tensors=obs_tensors, movement=movement, entries=entries, player_id=int(obs.player_id),
    )
    apply_private_planned_launches(
        movement=movement, launches=launches, owner_id=int(obs.player_id),
        obs_tensors=obs_tensors,
    )
    planet_ids = obs_tensors["planets"][..., 0].long()
    return entries_to_sparse_payload(entries, planet_ids=planet_ids)


# 4P FFA preset — only the knobs that differ from the 2P default. 
CONFIG_4P = ProducerLiteConfig().replace(
    horizon=13,
    max_sources_per_lane=6,
    max_defensive_targets=2,
    max_regroup_time=6.0,
    max_regroup_targets_per_source=8,
    weak_rival_boost=0.2,
    denial_strength_tilt=0.2,
)


def _config_for(player_count: int) -> ProducerLiteConfig:
    return CONFIG_4P if int(player_count) >= 4 else ProducerLiteConfig()


class ProducerLiteMemory:
    def __init__(self) -> None:
        self.movement = None
        self.cached_player_count: int | None = None
        self.last_sparse_action_row: dict | None = None
        self.objective_state: dict = fresh_state()

    def reset(self) -> None:
        self.movement = None
        self.cached_player_count = None
        self.last_sparse_action_row = None
        self.objective_state = fresh_state()


class ProducerLiteRuntime:
    def __init__(self, memory: ProducerLiteMemory | None = None, *, score_adjust=None,
                 select_fn=None, stage_targets: int = 0) -> None:
        self.memory = memory if memory is not None else ProducerLiteMemory()
        self.score_adjust = score_adjust
        self.select_fn = select_fn
        self.stage_targets = int(stage_targets)

    def reset(self) -> None:
        self.memory.reset()

    def tensor_action(self, obs_tensors: dict):
        mem = self.memory
        if bool((obs_tensors["step"] == 0).all()):
            mem.reset()
        if mem.cached_player_count is None:
            mem.cached_player_count = largest_initial_player_count(obs_tensors)
        config = _config_for(mem.cached_player_count)
        row = run_turn(
            obs_tensors, config=config,
            player_count=int(mem.cached_player_count), memory=mem,
            score_adjust=self.score_adjust, select_fn=self.select_fn,
            stage_targets=self.stage_targets,
        )
        mem.last_sparse_action_row = row
        return row


_RUNTIME = ProducerLiteRuntime()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def agent(obs):
    """Single-observation entry point for local play and Kaggle."""
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    player_id = int(player)
    obs_tensors = single_obs_to_tensor(obs, player_id=player_id)
    with torch.no_grad():
        sparse_row = _RUNTIME.tensor_action(obs_tensors)
    return sparse_action_row_to_moves(sparse_row, obs, player_id=player_id)
