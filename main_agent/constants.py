import json
import os

from kaggle_environments.envs.orbit_wars.orbit_wars import CENTER

# Game constants. These are rules/geometry values, not tuning candidates.
SUN_X = CENTER
SUN_Y = CENTER
SUN_RADIUS = 10.0
MAX_FLEET_SPEED = 6.0
TOTAL_TURNS = 500
LAUNCH_CLEARANCE = 0.1
AIM_ITERATIONS = 10
AIM_TURN_WINDOW = 6
MAX_INBOUND_ETA = 80     # ignore in-flight fleets further out than this (turns)

# Exposure sensing (analysis.compute_exposure_pressure).
EXPOSURE_HORIZON = 15    # turns of orbital projection when looking for closing enemies
EXPOSURE_WEIGHT  = 0.3   # per-enemy weight inside the exposure sum (FLOW_EXPOSURE_WEIGHT scales the total)

# Flow planner (the whole strategy lives in these).
FLOW_FIRE_FLOOR           = 1.5   # hold instead of firing when the best live wave's competitive-flow score is below this. Suppresses fragmenting low-value waves that strand safe-drain overkill forward
FLOW_SIM_HORIZON          = 18    # do-nothing forward-projection horizon (turns) for the flow spine; production_high-proven value (15 with no tail zeroed all distant captures = the 25%-era stall)
FLOW_SIM_HORIZON_4P       = 13    # shorter projection in 4p FFA (production_high CONFIG_4P value): with three live opponents the do-nothing assumption decays fast, so long projections are mostly noise
FLOW_TAIL_TURNS           = 2.0   # terminal planet-value credit: the owner holding a planet at the horizon end earns production * tail extra. Restores lifetime value the truncated projection is blind to
FLOW_TAIL_EXPOSURE_K      = 0.0   # scales the TARGET's tail by 1/(1+K*exposure): lifetime value only counts if the planet is keepable. 0 = off (flat tail). Flat tail=4/6 regressed mid-game; coupling rescues big tails but hasn't beaten tail=2 yet
FLOW_MAX_WAVES            = 8     # max waves fired per turn by the greedy selector
FLOW_MIN_SEND             = 4     # sources with drain below this hold (no dribble launches)
FLOW_FLOOR_JITTER         = 1     # capture floor = worst case over arrival turn ±this many turns. Robustness to our ETA estimate being a turn off — the measured cause of lost neutral races vs production_high. 0 = exact-arrival floor
FLOW_REACT_ETA_FREE       = 4.0   # below this flight time the defender can't react to our launch (no margin)
FLOW_REACT_ETA_SCALE      = 8.0   # reaction likelihood ramps 0->1 over this many turns past ETA_FREE
FLOW_REACT_FRACTION       = 0.5   # capture floor += ramp(eta) * this fraction of the largest enemy garrison that can reach the target before our arrival — prices in post-launch reinforcement. 0 = off
FLOW_HOME_RESERVE_FRACTION = 0.4  # drain cap: keep this fraction of the largest enemy garrison that can reach the source within FLOW_HOME_RESERVE_ETA as a standing garrison (raid insurance). 0 = off
FLOW_HOME_RESERVE_ETA      = 8    # snipe window: enemy garrisons reachable within this many turns count toward the home reserve
FLOW_EXPOSURE_WEIGHT      = 0.25  # capture-score discount per unit of exposure at the target (future launches from orbitally-closing enemy planets, invisible to the do-nothing sim)
FLOW_OBJECTIVE_WEIGHT     = 0.3   # committed-front boost: positive-score captures inside the front's wedge score *(1+w) so fire concentrates on one side across turns (hysteresis in planning/front.py)
FLOW_REGROUP_MAX_ETA      = 7     # regroup hops must land within this many turns
FLOW_REGROUP_DELTA_MIN    = 0.25  # destination enemy-pressure must exceed the source's by this margin before leftover ships move up the gradient

TUNING_BATCHES = {
    "flow_planner": (
        "FLOW_FIRE_FLOOR",
        "FLOW_SIM_HORIZON",
        "FLOW_SIM_HORIZON_4P",
        "FLOW_TAIL_TURNS",
        "FLOW_TAIL_EXPOSURE_K",
        "FLOW_MAX_WAVES",
        "FLOW_MIN_SEND",
        "FLOW_FLOOR_JITTER",
        "FLOW_REACT_ETA_FREE",
        "FLOW_REACT_ETA_SCALE",
        "FLOW_REACT_FRACTION",
        "FLOW_HOME_RESERVE_FRACTION",
        "FLOW_HOME_RESERVE_ETA",
        "FLOW_EXPOSURE_WEIGHT",
        "FLOW_OBJECTIVE_WEIGHT",
        "FLOW_REGROUP_MAX_ETA",
        "FLOW_REGROUP_DELTA_MIN",
    ),
    "sensing": (
        "EXPOSURE_HORIZON",
        "EXPOSURE_WEIGHT",
        "MAX_INBOUND_ETA",
    ),
}

TUNABLE_CONSTANTS = tuple(
    name
    for batch in TUNING_BATCHES.values()
    for name in batch
)


def _apply_env_overrides():
    # ORBIT_WARS_CONSTANT_OVERRIDES is shared by bundled snapshot agents too.
    # MAIN_AGENT_CONSTANT_OVERRIDES lets the current main_agent be A/B tested
    # without leaking constants into a baseline opponent in the same process.
    merged = {}
    for var in ("ORBIT_WARS_CONSTANT_OVERRIDES", "MAIN_AGENT_CONSTANT_OVERRIDES"):
        raw = os.environ.get(var)
        if not raw:
            continue
        overrides = json.loads(raw)
        if not isinstance(overrides, dict):
            raise ValueError(f"{var} must be a JSON object")
        merged.update(overrides)
    if not merged:
        return
    unknown = sorted(set(merged) - set(TUNABLE_CONSTANTS))
    if unknown:
        raise ValueError(f"Unknown constant override(s): {', '.join(unknown)}")
    globals().update(merged)


_apply_env_overrides()
