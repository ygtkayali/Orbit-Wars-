"""Flow-spine planner (Phase A): one loop, one currency.

Replaces the stage/posture pipeline (`stages.plan_assignments`). Every decision
-- expansion, attack, defense -- is a candidate wave scored by the forward-sim
competitive flow delta (with terminal planet value), and a greedy selector fires
the best waves per turn above a fixed floor.

Per turn:
  1. Build the `FlowSim` do-nothing baseline (shared substrate).
  2. Targets = enemy ∪ neutral planets, plus own planets the projection shows
     flipping (defense is just another wave, floor 1).
  3. For each source (cap = `safe_drain`) x target, up to two sizes: the full
     safe-drain (concentration) and the capture-floor minimum (economy). Each
     candidate is scored once; scores are independent across fires because a
     fire consumes its own source and target and touches no other planet.
  4. Greedy: fire the best-scoring live wave while it clears `FLOW_FIRE_FLOOR`,
     one wave per source, one per target, up to `FLOW_MAX_WAVES`. Role mutex: a
     planet reinforced this turn can't also drain, and vice versa. Aim
     feasibility is checked lazily at selection time (aim is the expensive call).

No regroup, exposure, or objective layers yet (Phases B-D).
"""
import math

from ..analysis import compute_exposure_pressure
from ..constants import (
    FLOW_EXPOSURE_WEIGHT,
    FLOW_FIRE_FLOOR,
    FLOW_FLOOR_JITTER,
    FLOW_HOME_RESERVE_ETA,
    FLOW_HOME_RESERVE_FRACTION,
    FLOW_REACT_ETA_FREE,
    FLOW_REACT_ETA_SCALE,
    FLOW_REACT_FRACTION,
    FLOW_TAIL_EXPOSURE_K,
    FLOW_MAX_WAVES,
    FLOW_MIN_SEND,
    FLOW_REGROUP_DELTA_MIN,
    FLOW_REGROUP_MAX_ETA,
    FLOW_SIM_HORIZON_4P,
)
from ..constants import FLOW_OBJECTIVE_WEIGHT
from ..flow_sim import FlowSim
from ..geometry import aim_angle, distance, fleet_speed, intercept_travel_turns
from .front import select_front
from .types import Intent


def _travel(send, src, target_id, gs):
    return intercept_travel_turns(send, src.x, src.y, target_id,
                                  gs.planet_by_id, gs.orbiting_planet_ids,
                                  gs.angular_velocity)


def _reaction_margin(gs, target, our_eta):
    """Extra ships the floor must price in for the defender's reaction.

    Our launch is public the turn it fires; an opponent with exact projection
    reinforces the target before we land (measured: 35% of enemy-target waves
    died to this vs production_high). Margin = reaction-likelihood ramp
    (production_high's `reinforcement_timing_factor` shape) times a fraction of
    the largest single enemy garrison that can reach the target before us.
    """
    if FLOW_REACT_FRACTION <= 0.0:
        return 0.0
    ramp = min(1.0, max(0.0, (our_eta - FLOW_REACT_ETA_FREE) / FLOW_REACT_ETA_SCALE))
    if ramp <= 0.0:
        return 0.0
    biggest = 0.0
    for ep in gs.enemy_planets:
        if ep.id == target.id or ep.ships <= biggest:
            continue
        eta_e = intercept_travel_turns(max(1, int(ep.ships)), ep.x, ep.y, target.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids,
                                       gs.angular_velocity)
        if eta_e <= our_eta - 1:
            biggest = float(ep.ships)
    return ramp * FLOW_REACT_FRACTION * biggest


def _home_reserve(gs, src):
    """Standing garrison kept against a quick raid (raid insurance).

    `safe_drain` only protects the source against fleets already in flight, so
    frontier planets sat at ~0 garrison and were farmed in attrition phases
    (measured: 34 planet losses/game at avg 13 ships in competition logs).
    Reserve = fraction of the largest single enemy garrison that could reach
    this planet within the snipe window — the mirror of `_reaction_margin`.
    """
    if FLOW_HOME_RESERVE_FRACTION <= 0.0:
        return 0.0
    biggest = 0.0
    for ep in gs.enemy_planets:
        if ep.ships <= biggest:
            continue
        eta_e = intercept_travel_turns(max(1, int(ep.ships)), ep.x, ep.y, src.id,
                                       gs.planet_by_id, gs.orbiting_planet_ids,
                                       gs.angular_velocity)
        if eta_e <= FLOW_HOME_RESERVE_ETA:
            biggest = float(ep.ships)
    return FLOW_HOME_RESERVE_FRACTION * biggest


def _effective_drain(sim, gs, src):
    """Source send cap: projection-safe drain minus the standing home reserve."""
    return max(0.0, sim.safe_drain(src) - _home_reserve(gs, src))


def _candidates_for(sim, src, target, is_defense, drain, gs):
    """Yield (send, travel, floor) sizes for one (source, target) pair.

    Single size = the full safe-drain (production_high parity). A floor-size
    "economy" candidate used to be offered too, but surplus has zero value in a
    do-nothing projection, so it tied with — and beat, by candidate order — the
    full wave: ~46%% of capture waves landed with +1 ship and ~75%% of captures
    were retaken within 12 turns vs production_high. Concentration is the point:
    surplus survives as garrison on the new foothold.
    """
    send = int(drain)
    travel = _travel(send, src, target.id, gs)
    if is_defense:
        # Reinforcement: any positive send lands as garrison; the score decides
        # whether saving the planet pays.
        return [(send, travel, 1)]
    floor = sim.capture_floor(target, travel, jitter=FLOW_FLOOR_JITTER)
    floor += int(math.ceil(_reaction_margin(gs, target, travel)))
    if send < floor:
        return []
    return [(send, travel, floor)]


def _enemy_pressure(gs, horizon):
    """Distance-decayed reachable enemy ship mass per owned planet (the regroup
    gradient). For each enemy planet, every owned planet within its
    ``fleet_speed * horizon`` reach gets ``ships * (1 - d / reach)`` — nearer
    enemies weigh heavier. Pure arithmetic on current garrisons; in-flight
    fleets and orbital drift are ignored (this ranks planets, it doesn't score)."""
    pressure = {p.id: 0.0 for p in gs.my_planets}
    for enemy in gs.enemy_planets:
        reach = fleet_speed(max(1, int(enemy.ships))) * horizon
        if reach <= 0:
            continue
        for mine in gs.my_planets:
            decay = 1.0 - distance(enemy.x, enemy.y, mine.x, mine.y) / reach
            if decay > 0.0:
                pressure[mine.id] += enemy.ships * decay
    return pressure


def _regroup_pass(sim, gs, intents, reinforced, trace=None, pos_cache=None):
    """Move leftover ships up the enemy-pressure gradient.

    After wave selection, each source's remaining safe-drain surplus is pushed
    to the most-stressed owned planet that is materially more pressured than the
    source, reachable within `FLOW_REGROUP_MAX_ETA`, and still held at the
    fleet's arrival turn. This is the demand-pull the old funnel/relay passes
    aimed for, derived from the same projection as everything else.
    """
    sent = {}
    for intent in intents:
        sent[intent.from_planet_id] = sent.get(intent.from_planet_id, 0) + intent.num_ships

    pressure = _enemy_pressure(gs, sim.horizon)
    out = []
    for src in gs.my_planets:
        if src.id in reinforced:
            continue                      # don't drain a planet we just fed
        leftover = int(min(_effective_drain(sim, gs, src), src.ships) - sent.get(src.id, 0))
        if leftover < FLOW_MIN_SEND:
            continue
        best = None
        for dest in gs.my_planets:
            if dest.id == src.id:
                continue
            gap = pressure[dest.id] - pressure[src.id]
            if gap <= FLOW_REGROUP_DELTA_MIN:
                continue
            travel = _travel(leftover, src, dest.id, gs)
            if travel > FLOW_REGROUP_MAX_ETA:
                continue
            owners, _ = sim._traj[dest.id]
            if owners[min(travel, sim.horizon)] != gs.player:
                continue                  # falling planets get waves, not surplus
            key = gap - 1e-3 * travel
            if best is None or key > best[0]:
                best = (key, dest, travel, gap)
        if best is None:
            continue
        _, dest, travel, gap = best
        if aim_angle(src.x, src.y, src.radius, dest.id,
                     gs.planet_by_id, gs.orbiting_planet_ids,
                     gs.angular_velocity, leftover,
                     gs.comet_groups, gs.comet_planet_ids, gs.turn,
                     pos_cache=pos_cache) is None:
            continue
        out.append(Intent(src.id, dest.id, leftover, "reinforce",
                          eta=gs.turn + travel))
        if trace is not None:
            trace.append(
                f"  [regroup #{src.id}->{dest.id}]: PUSH {leftover}"
                f" (gap={gap:.0f}, travel={travel})"
            )
    return out


def plan_waves(gs, trace=None, pos_cache=None):
    is_4p = getattr(gs, "is_four_player", False)
    sim = FlowSim(gs, horizon=FLOW_SIM_HORIZON_4P if is_4p else None)
    # In FFA, exposure summed over every rival's planets buries all frontier
    # captures under the fire floor (the "stuck at 4 planets" competition
    # pathology); normalize to per-opponent pressure. No-op in 2p.
    n_opp = max(1, gs.num_players - 1)
    me = gs.player

    if trace is not None:
        trace.append(
            f"[plan] turn={gs.turn} flow-spine horizon={sim.horizon}"
            f" tail={sim.tail:.1f} my={len(gs.my_planets)}p"
            f" enemy={len(gs.enemy_planets)}p neutral={len(gs.neutral_planets)}p"
        )

    targets = [(p, False) for p in gs.enemy_planets + gs.neutral_planets]
    for p in gs.my_planets:
        flip = sim.flip_turn(p)
        if flip is not None:
            targets.append((p, True))
            if trace is not None:
                trace.append(f"  [flip] #{p.id}: projected lost at t+{flip}")

    # Exposure: future-launch threat from orbitally-closing enemy planets — the
    # one risk the do-nothing projection is structurally blind to (an enemy need
    # not have launched; if its orbit carries it toward the target, the capture
    # is collapsible). Discounts captures only; defending own planets is exempt.
    exposure = {}

    def target_exposure(target):
        if target.id not in exposure:
            exposure[target.id] = compute_exposure_pressure(
                target, gs.enemy_planets, gs.planet_by_id,
                gs.orbiting_planet_ids, gs.angular_velocity, sim.horizon) / n_opp
        return exposure[target.id]

    candidates = []   # [score, src, target, send, travel, floor, is_defense]
    for src in gs.my_planets:
        drain = _effective_drain(sim, gs, src)
        if trace is not None:
            trace.append(f"  [drain] #{src.id}: drain={drain:.0f} ships={src.ships:.0f}"
                         f" reserve={_home_reserve(gs, src):.0f}")
        if drain < FLOW_MIN_SEND:
            continue
        for target, is_defense in targets:
            if target.id == src.id:
                continue
            for send, travel, floor in _candidates_for(sim, src, target,
                                                       is_defense, drain, gs):
                if send < max(1, FLOW_MIN_SEND) or send < floor:
                    continue
                if is_defense:
                    score = sim.score_launch(src, target, send, travel)
                else:
                    tail_scale = 1.0 / (1.0 + FLOW_TAIL_EXPOSURE_K
                                        * target_exposure(target))
                    score = sim.score_launch(src, target, send, travel,
                                             target_tail_scale=tail_scale)
                    score -= FLOW_EXPOSURE_WEIGHT * target_exposure(target)
                candidates.append([score, src, target, send, travel, floor, is_defense])

    # Committed-front objective: boost positive-score captures inside the
    # persistent front's wedge so fire concentrates on one side across turns.
    # Front value is driven by the candidates' own (exposure-penalized) flow.
    per_target_flow = {}
    for score, _, target, _, _, _, is_defense in candidates:
        if not is_defense:
            per_target_flow[target.id] = max(per_target_flow.get(target.id, 0.0), score)
    objective = select_front(gs, per_target_flow, target_exposure, trace)
    if objective is not None:
        wedge_ids = objective["wedge_ids"]
        for c in candidates:
            if not c[6] and c[0] > 0.0 and c[2].id in wedge_ids:
                c[0] *= 1.0 + FLOW_OBJECTIVE_WEIGHT

    intents = []
    used_as_source = set()
    taken_target = set()
    reinforced = set()
    waves = 0
    while waves < FLOW_MAX_WAVES:
        best = None
        floored = None
        for c in candidates:
            score, src, target = c[0], c[1], c[2]
            is_defense = c[6]
            if (src.id in used_as_source or src.id in reinforced
                    or target.id in taken_target
                    or (is_defense and target.id in used_as_source)):
                continue
            if score < FLOW_FIRE_FLOOR:
                if floored is None or score > floored[0]:
                    floored = c
                continue
            if best is None or score > best[0]:
                best = c
        if best is None:
            if trace is not None and floored is not None:
                trace.append(
                    f"  [hold]: best remaining sim={floored[0]:.1f}"
                    f" < floor {FLOW_FIRE_FLOOR}"
                    f" (#{floored[1].id}->{floored[2].id}); sources hold"
                )
            break

        score, src, target, send, travel, floor, is_defense = best
        # Aim feasibility, deferred to selection (the expensive geometry call).
        if aim_angle(src.x, src.y, src.radius, target.id,
                     gs.planet_by_id, gs.orbiting_planet_ids,
                     gs.angular_velocity, send,
                     gs.comet_groups, gs.comet_planet_ids, gs.turn,
                     pos_cache=pos_cache) is None:
            if trace is not None:
                trace.append(f"  [#{src.id}->{target.id}]: SKIP aim_angle failed"
                             f" (send={send})")
            candidates.remove(best)
            continue

        if is_defense:
            priority = "reinforce"
        elif target.owner == -1:
            priority = "expand"
        else:
            priority = "attack"
        intents.append(Intent(src.id, target.id, send, priority,
                              min_capture=0 if is_defense else int(floor),
                              eta=gs.turn + travel))
        used_as_source.add(src.id)
        taken_target.add(target.id)
        if is_defense:
            reinforced.add(target.id)
        waves += 1
        if trace is not None:
            exp_note = "" if is_defense else f" exp={target_exposure(target):.1f},"
            trace.append(
                f"  [#{src.id}->{target.id}]: FIRE {send}"
                f" (sim={score:.1f},{exp_note} need={floor}, travel={travel},"
                f" target_owner={'mine' if is_defense else ('neutral' if target.owner == -1 else 'enemy')},"
                f" target_ships={target.ships:.0f}, target_prod={target.production})"
            )

    intents.extend(_regroup_pass(sim, gs, intents, reinforced, trace, pos_cache))
    return intents
