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

# Target value and stage timing.
PROD_VALUE_EXP       = 1.2
EARLY_PROD_VALUE_EXP = 1.4
EARLY_END   = 100
MID_END     = 350
OPENING_SAFE_END      = 8
OPENING_END           = 40
MAX_INBOUND_ETA       = 80
HOLD_HALFLIFE         = 35.0
HOLD_HALFLIFE_EARLY   = 20.0

# Capture buffering.
STATIC_BUFFER_MULT_EARLY      = 2.0  # extra ships sent to static high-prod planets in early
STATIC_BUFFER_PROD_THRESHOLD  = 3    # minimum production to qualify for static buffer
ORBITAL_BUFFER_MULT_EARLY = 2.5   # ships multiplier for orbiting targets in early game
ORBITAL_BUFFER_MULT_MID   = 2.2
ORBITAL_BUFFER_MULT_LATE  = 2.0
ORBITAL_BUFFER_AV_REF     = 0.025  # reference angular velocity for scaling (rad/turn)

# Local cooperative capture groups.
LOCAL_STRIKE_GROUP_SIZE = 5
LOCAL_STRIKE_CANDIDATES = 7
COOP_MIN_PRODUCTION = 3
COOP_MAX_ETA = 15
COOP_MIN_MEMBER_SEND = 10
COOP_BUFFER_MULT     = 1.3
COOP_SYNC_TOL        = 0  # early stage only: max turns a coop's member arrivals may span. Distant sources are loaded heavier (bigger fleets fly faster) to land within this window, else the coop is dropped. Mid/late use the staggered-capture model instead. (A/B: =2 helps vs weak old_top but is neutral-to-negative vs held-out new_agent at n=50 — not shipped. Set via MAIN_AGENT_CONSTANT_OVERRIDES to enable situationally.)
COOP_SYNC_ALL_STAGES = 0  # 0 = synchronized strikes only in early stage (legacy); 1 = prefer synchronized strikes in ALL stages with a staggered fallback (never drops a feasible capture). Requires COOP_SYNC_TOL > 0.
LOCAL_STRIKE_FINISH_PLANETS = 4
LOCAL_STRIKE_BIG_TARGET = 120

# Two-player posture and defense.
FINISH_ADVANTAGE_SCORE = 0.68
PRESS_ADVANTAGE_SCORE  = 0.55
DEFEND_ADVANTAGE_SCORE = 0.42
FINISH_PROD_SHARE      = 0.58
FINISH_SHIP_SHARE      = 0.52
FINISH_AVAILABLE_RATIO = 0.75
DEFENSIVE_THREAT_COUNT = 2
DEFENSIVE_HARD_THREAT_COUNT = 3
DEFENSIVE_ENEMY_FLEET_RATIO  = 1.25
FUTURE_THREAT_HORIZON = 10
EXPOSURE_HORIZON        = 15
FUNNEL_SEND_FRAC        = 0.6
OFFENSIVE_FUNNEL_SEND_FRAC = 0.35
FUNNEL_MIN_SEND         = 9
FUNNEL_MAX_ETA          = 20
INBOUND_THREAT_WEIGHT   = 0.05
EXPOSURE_WEIGHT         = 0.3
CLOSING_THREAT_WEIGHT   = 0.35
TARGET_SECURITY_SLOPE   = 0.6
TARGET_SECURITY_MIN     = 0.4
OBJECTIVE_SCORE_MULT    = 1.2   # score/ROI boost for targets on the current front objective
READINESS_ETA           = 12    # enemy strike reachable within this many turns counts toward combat readiness
READINESS_FRACTION      = 0.5   # keep/prep this fraction of the reachable enemy strike as a stationed garrison
DANGER_ZONE_RADIUS      = 10
CRITICAL_FIRE_BUFFER            = 2
CRITICAL_ATTACK_MIN_PROD        = 3
MIN_SHIPS_REINFORCE             = 10
NEUTRAL_BUFFER_DIST_CAP         = 30.0
NEUTRAL_BUFFER_MIN_MULT         = 1.3

# Target selection and score modifiers.
TARGET_CHECK_LIMIT        = 2
COUNTER_ATTACK_RADIUS     = 24  # fleet within this distance of an enemy planet likely just launched
COUNTER_ATTACK_FACTOR     = 1.3  # score multiplier for recently-depleted enemy planets
SMOTHER_COST_DISCOUNT     = 0.5  # garrison-cost multiplier (<1) for enemy planets within DANGER_ZONE_RADIUS of my territory — smother cheap backline footholds
ATTACK_ROI_FLOOR          = 8.0  # mid/late solo: hold ships instead of firing when the best remaining target_roi is below this. PLACEHOLDER — calibrate with the constant tuner using the roi= values now logged on fire/hold (ROI shrinks late-game, so a fixed floor is phase-fragile)
FOOTHOLD_EXPOSURE_MULT    = 0.5  # carry ships after capture when nearby enemy planets can collapse on the new foothold
FOOTHOLD_DANGER_MULT      = 0.15 # current enemy garrison inside the foothold danger zone contributes a smaller retention reserve
FOOTHOLD_SECURITY_MULT    = 1.0  # low-security targets scale retention reserve upward
FOOTHOLD_RETENTION_CAP    = 40   # keep prospective retention conservative; later support can reinforce successful captures

# Four-player / battle royale posture and score modifiers.
BR_POSTURE_MIN_TURN = 80
BR_FINISH_WEAKEST_RATIO = 1.25
BR_PRESS_WEAKEST_RATIO = 1.05
WEAKEST_ENEMY_SCORE_MULT_4P = 1.20
BR_ENEMY_BATTLE_MAX_ETA = 35
BR_ENEMY_BATTLE_WEAK_SHIPS = 25
BR_ENEMY_BATTLE_SCORE_MULT = 1.25
BR_OPENING_NEUTRAL_TURN_LIMIT = 80
BR_ROTATING_NEUTRAL_LONG_TRAVEL = 12
BR_ROTATING_NEUTRAL_SEND_FRAC = 0.55
BR_ROTATING_NEUTRAL_SECURITY = 0.55
BR_ROTATING_NEUTRAL_SCORE_MULT = 0.70

# Security map and source-role bias.
SECURITY_HALFLIFE          = 30.0
EXPOSED_SECURITY_THRESHOLD = 0.60
ROLE_BIAS_CLOSE_RADIUS = 55.0
ROLE_BIAS_FRONT_DEFENDER_CLOSE_MAX = 6.0
ROLE_BIAS_FRONT_DEFENDER_CLOSE_FRAC = 0.06
ROLE_BIAS_SUPPORT_CLOSE_RADIUS = 60.0
ROLE_BIAS_SUPPORT_CLOSE_MAX = 6.0
ROLE_BIAS_SUPPORT_CLOSE_FRAC = 0.06
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_RADIUS = 28.0
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_MAX = 3.0
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_FRAC = 0.035
ROLE_BIAS_EXPANDER_NEUTRAL_RADIUS = 65.0
ROLE_BIAS_EXPANDER_NEUTRAL_MAX = 5.0
ROLE_BIAS_EXPANDER_NEUTRAL_FRAC = 0.05
ROLE_BIAS_EXPANDER_PROD_BONUS = 0.25

TUNING_BATCHES = {
    "value_timing": (
        "PROD_VALUE_EXP",
        "EARLY_PROD_VALUE_EXP",
        "EARLY_END",
        "MID_END",
        "OPENING_SAFE_END",
        "OPENING_END",
        "MAX_INBOUND_ETA",
        "HOLD_HALFLIFE",
        "HOLD_HALFLIFE_EARLY",
    ),
    "capture_buffering": (
        "STATIC_BUFFER_MULT_EARLY",
        "STATIC_BUFFER_PROD_THRESHOLD",
        "ORBITAL_BUFFER_MULT_EARLY",
        "ORBITAL_BUFFER_MULT_MID",
        "ORBITAL_BUFFER_MULT_LATE",
        "ORBITAL_BUFFER_AV_REF",
    ),
    "local_strike_coop": (
        "LOCAL_STRIKE_GROUP_SIZE",
        "LOCAL_STRIKE_CANDIDATES",
        "LOCAL_STRIKE_FINISH_PLANETS",
        "LOCAL_STRIKE_BIG_TARGET",
        "COOP_MIN_PRODUCTION",
        "COOP_MAX_ETA",
        "COOP_MIN_MEMBER_SEND",
        "COOP_BUFFER_MULT",
        "COOP_SYNC_TOL",
        "COOP_SYNC_ALL_STAGES",
    ),
    "posture_defense": (
        "FINISH_ADVANTAGE_SCORE",
        "PRESS_ADVANTAGE_SCORE",
        "DEFEND_ADVANTAGE_SCORE",
        "FINISH_PROD_SHARE",
        "FINISH_SHIP_SHARE",
        "FINISH_AVAILABLE_RATIO",
        "DEFENSIVE_THREAT_COUNT",
        "DEFENSIVE_HARD_THREAT_COUNT",
        "DEFENSIVE_ENEMY_FLEET_RATIO",
    ),
    "defense_projection": (
        "FUTURE_THREAT_HORIZON",
        "EXPOSURE_HORIZON",
        "INBOUND_THREAT_WEIGHT",
        "EXPOSURE_WEIGHT",
        "CLOSING_THREAT_WEIGHT",
        "CRITICAL_FIRE_BUFFER",
        "CRITICAL_ATTACK_MIN_PROD",
        "MIN_SHIPS_REINFORCE",
        "TARGET_SECURITY_SLOPE",
        "TARGET_SECURITY_MIN",
        "OBJECTIVE_SCORE_MULT",
    ),
    "reinforcement_funnel": (
        "FUNNEL_SEND_FRAC",
        "OFFENSIVE_FUNNEL_SEND_FRAC",
        "FUNNEL_MIN_SEND",
        "FUNNEL_MAX_ETA",
    ),
    "neutral_buffering": (
        "NEUTRAL_BUFFER_DIST_CAP",
        "NEUTRAL_BUFFER_MIN_MULT",
    ),
    "target_selection": (
        "TARGET_CHECK_LIMIT",
        "COUNTER_ATTACK_RADIUS",
        "COUNTER_ATTACK_FACTOR",
        "SMOTHER_COST_DISCOUNT",
        "ATTACK_ROI_FLOOR",
        "FOOTHOLD_EXPOSURE_MULT",
        "FOOTHOLD_DANGER_MULT",
        "FOOTHOLD_SECURITY_MULT",
        "FOOTHOLD_RETENTION_CAP",
    ),
    "battle_royale": (
        "BR_POSTURE_MIN_TURN",
        "BR_FINISH_WEAKEST_RATIO",
        "BR_PRESS_WEAKEST_RATIO",
        "WEAKEST_ENEMY_SCORE_MULT_4P",
        "BR_ENEMY_BATTLE_MAX_ETA",
        "BR_ENEMY_BATTLE_WEAK_SHIPS",
        "BR_ENEMY_BATTLE_SCORE_MULT",
        "BR_OPENING_NEUTRAL_TURN_LIMIT",
        "BR_ROTATING_NEUTRAL_LONG_TRAVEL",
        "BR_ROTATING_NEUTRAL_SEND_FRAC",
        "BR_ROTATING_NEUTRAL_SECURITY",
        "BR_ROTATING_NEUTRAL_SCORE_MULT",
    ),
    "security_role_bias": (
        "SECURITY_HALFLIFE",
        "EXPOSED_SECURITY_THRESHOLD",
        "ROLE_BIAS_CLOSE_RADIUS",
        "ROLE_BIAS_FRONT_DEFENDER_CLOSE_MAX",
        "ROLE_BIAS_FRONT_DEFENDER_CLOSE_FRAC",
        "ROLE_BIAS_SUPPORT_CLOSE_RADIUS",
        "ROLE_BIAS_SUPPORT_CLOSE_MAX",
        "ROLE_BIAS_SUPPORT_CLOSE_FRAC",
        "ROLE_BIAS_LOCAL_DEFENDER_CLOSE_RADIUS",
        "ROLE_BIAS_LOCAL_DEFENDER_CLOSE_MAX",
        "ROLE_BIAS_LOCAL_DEFENDER_CLOSE_FRAC",
        "ROLE_BIAS_EXPANDER_NEUTRAL_RADIUS",
        "ROLE_BIAS_EXPANDER_NEUTRAL_MAX",
        "ROLE_BIAS_EXPANDER_NEUTRAL_FRAC",
        "ROLE_BIAS_EXPANDER_PROD_BONUS",
    ),
}

TUNABLE_CONSTANTS = tuple(
    name
    for batch in TUNING_BATCHES.values()
    for name in batch
)


def _apply_env_overrides():
    # ORBIT_WARS_CONSTANT_OVERRIDES is the shared var (also read by bundled
    # snapshot agents like old_top_agent.py). MAIN_AGENT_CONSTANT_OVERRIDES is
    # read ONLY here, so it can tune this agent in an A/B without leaking the
    # override into a baseline opponent that shares the process env. The
    # main-only var wins on key conflicts.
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
