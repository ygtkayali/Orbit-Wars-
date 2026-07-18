"""Sparse forward-simulation flow spine (Phase A of the flow-planner rewrite).

Projects each planet's (owner, ships) forward over a fixed horizon under a
"do-nothing" assumption -- only fleets already in flight, production accrual, and
combat resolution. The per-planet trajectory is the shared substrate the planner
reads for everything:

  - ``score_launch``  -- competitive net-ship flow of a candidate wave
    (``Δnet_me - Σ_opp Δnet_opp``) plus a terminal planet-value tail,
  - ``safe_drain``    -- max ships a source can shed while staying held,
  - ``capture_floor`` -- defenders a wave must clear at its arrival turn,
  - ``flip_turn``     -- earliest turn an owned planet is projected to fall.

Built entirely from in-house tools: it reuses ``analysis._inbound_fleet_waves``
(orbital-aware fleet ETAs). No new dependencies.

Fidelity mirrors the rest of main_agent's model:
  - neutral garrisons are static (no production accrual until captured),
  - owned planets grow by their production each turn (production lands before
    same-turn arrivals, matching ``capture_need``'s ships + prod*travel),
  - combat resolves wave-by-wave in ETA order: a same-owner wave reinforces; an
    enemy wave subtracts and flips ownership (remainder garrisons) when it wins.
"""
import math
from collections import defaultdict

from .analysis import _inbound_fleet_waves
from .constants import FLOW_SIM_HORIZON, FLOW_TAIL_TURNS

NEUTRAL = -1


def waves_by_owner(planet_id, fleets, planet_by_id,
                   orbiting_planet_ids=None, angular_velocity=0.0):
    """Inbound fleet waves toward `planet_id`, bucketed by owner.

    Returns ``{owner: [(eta, ships), ...]}`` (ETAs in turns from now, orbital-aware
    via the shared `_inbound_fleet_waves` helper)."""
    out = {}
    for fleet, eta, ships in _inbound_fleet_waves(
            planet_id, fleets, planet_by_id, orbiting_planet_ids, angular_velocity):
        out.setdefault(fleet.owner, []).append((eta, ships))
    return out


def project_planet(owner0, ships0, production, waves, horizon, extra_arrivals=None):
    """Forward-project one planet over ``1..horizon`` turns.

    `waves` is ``{owner: [(eta, ships), ...]}`` (need not be sorted); `extra_arrivals`
    is an optional list of ``(eta, owner, ships)`` injected on top (used for the
    candidate launch's credit at its target).

    Returns ``(produced, lost, owners, ships)``:
      - `produced` / `lost` are ``{owner: ships}`` over the horizon. `lost` charges
        ``min(attacker, defender)`` to BOTH sides of each clash, so throwing ships
        into combat costs net flow while surplus that survives as garrison does not.
      - `owners` / `ships` are the per-turn trajectory, index = turn ``0..horizon``
        (state AFTER that turn's production + arrivals).
    """
    arrivals = defaultdict(list)
    for w_owner, lst in waves.items():
        for eta, w_ships in lst:
            t = max(1, int(math.ceil(eta)))
            if t <= horizon:
                arrivals[t].append((w_owner, w_ships))
    if extra_arrivals:
        for eta, w_owner, w_ships in extra_arrivals:
            t = max(1, int(math.ceil(eta)))
            if t <= horizon:
                arrivals[t].append((w_owner, w_ships))

    owner = owner0
    garrison = float(ships0)
    owners = [owner]
    ships = [garrison]
    produced = defaultdict(float)
    lost = defaultdict(float)

    for t in range(1, horizon + 1):
        if owner != NEUTRAL:
            garrison += production
            produced[owner] += production
        for w_owner, w_ships in arrivals.get(t, ()):
            if w_owner == owner:
                garrison += w_ships                  # reinforcement
            else:
                clash = min(garrison, float(w_ships))
                lost[owner] += clash                 # defender's losses
                lost[w_owner] += clash               # attacker's losses
                garrison -= w_ships
                if garrison < 0:                     # attacker wins, remainder holds
                    owner = w_owner
                    garrison = -garrison
        owners.append(owner)
        ships.append(garrison)

    return produced, lost, owners, ships


class FlowSim:
    """Per-turn flow substrate. Build once per turn (the do-nothing baseline is
    precomputed); query per candidate.

    `score_launch` is sparse: it only re-projects the two planets a launch touches
    (source debit, target credit) and diffs them against the baseline, so untouched
    planets cancel out.
    """

    def __init__(self, gs, horizon=None):
        self.gs = gs
        self.horizon = int(horizon if horizon is not None else FLOW_SIM_HORIZON)
        self.me = gs.player
        self.opponents = [o for o in gs.active_players if o != self.me]
        # Terminal planet-value credit, capped so end-of-game captures aren't
        # over-valued past the final turn.
        self.tail = max(0.0, min(float(FLOW_TAIL_TURNS),
                                 float(gs.turns_remaining - self.horizon)))

        self._waves = {}
        self._base = {}   # planet_id -> (produced, lost, final_owner)
        self._traj = {}   # planet_id -> (owners[0..H], ships[0..H])
        for p in gs.planets:
            if p.id in gs.comet_planet_ids:
                continue
            w = waves_by_owner(p.id, gs.fleets, gs.planet_by_id,
                               gs.orbiting_planet_ids, gs.angular_velocity)
            self._waves[p.id] = w
            produced, lost, owners, ships = project_planet(
                p.owner, p.ships, p.production, w, self.horizon)
            self._base[p.id] = (produced, lost, owners[-1])
            self._traj[p.id] = (owners, ships)

    # -- planner queries on the do-nothing baseline ---------------------------

    def safe_drain(self, planet):
        """Max ships `planet` can shed now while every projected held turn keeps a
        non-negative garrison. A doomed source (never held within the horizon) has
        nothing to protect and may drain everything."""
        owners, ships = self._traj[planet.id]
        held = [ships[t] for t in range(1, self.horizon + 1)
                if owners[t] == self.me]
        if not held:
            return max(0.0, float(planet.ships))
        return max(0.0, min(min(held), float(planet.ships)))

    def capture_floor(self, target, arrival_turn, jitter=0):
        """Ships a wave landing at `arrival_turn` must carry: 1 to reinforce a
        planet projected mine at arrival, else projected defenders + 1.

        ``jitter`` widens the floor to the worst case over arrival ±jitter turns
        (turns projected mine are skipped in the max): robustness to the ETA
        estimate being a turn off, which is what decides contested races."""
        owners, ships = self._traj[target.id]
        k0 = max(1, min(int(arrival_turn), self.horizon))
        if owners[k0] == self.me:
            return 1
        floor = 0.0
        for k in range(max(1, k0 - int(jitter)),
                       min(self.horizon, k0 + int(jitter)) + 1):
            if owners[k] != self.me:
                floor = max(floor, ships[k])
        return int(math.ceil(floor)) + 1

    def flip_turn(self, planet):
        """Earliest projected turn an owned planet stops being mine, or None."""
        owners, _ = self._traj[planet.id]
        for t in range(1, self.horizon + 1):
            if owners[t] != self.me:
                return t
        return None

    # -- candidate scoring -----------------------------------------------------

    def _competitive(self, delta_net):
        # Mean over opponents, not sum: identical in 2p, but in FFA an even
        # ship-trade must COST (x - x/3), not cancel — summing made mutual
        # annihilation free and denial of one rival worth a full self-gain
        # (the 9-waves-into-a-prod-1-planet churn in competition 4p games).
        n_opp = max(1, len(self.opponents))
        return delta_net[self.me] - sum(delta_net[o] for o in self.opponents) / n_opp

    def score_launch(self, src, target, ships, eta, target_tail_scale=1.0):
        """Competitive flow delta of sending `ships` from `src` to `target`,
        arriving in `eta` turns: ``Δnet_me - Σ_opp Δnet_opp``, including the
        terminal planet-value tail (post-horizon production for whoever holds
        each touched planet at the horizon end). ``target_tail_scale`` (0..1)
        discounts the *target's* tail credit — the caller's keepability signal
        (exposure-scaled lifetime value); the source tail stays unscaled."""
        delta_net = defaultdict(float)

        # Source debit (ships leave now): re-project with reduced starting garrison.
        np_s, nl_s, no_s, _ = project_planet(
            src.owner, src.ships - ships, src.production,
            self._waves[src.id], self.horizon)
        # Target credit (my fleet arrives at eta).
        np_t, nl_t, no_t, _ = project_planet(
            target.owner, target.ships, target.production,
            self._waves[target.id], self.horizon,
            extra_arrivals=[(eta, self.me, ships)])

        for pid, planet, (np_, nl_, final_owner) in (
                (src.id, src, (np_s, nl_s, no_s[-1])),
                (target.id, target, (np_t, nl_t, no_t[-1]))):
            bp, bl, base_final = self._base[pid]
            for o in set(np_) | set(bp):
                delta_net[o] += np_.get(o, 0.0) - bp.get(o, 0.0)
            for o in set(nl_) | set(bl):
                delta_net[o] -= nl_.get(o, 0.0) - bl.get(o, 0.0)
            if self.tail > 0.0 and final_owner != base_final:
                scale = target_tail_scale if pid == target.id else 1.0
                credit = planet.production * self.tail * scale
                if final_owner != NEUTRAL:
                    delta_net[final_owner] += credit
                if base_final != NEUTRAL:
                    delta_net[base_final] -= credit

        return self._competitive(delta_net)
