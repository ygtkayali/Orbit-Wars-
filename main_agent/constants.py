from kaggle_environments.envs.orbit_wars.orbit_wars import CENTER

SUN_X = CENTER
SUN_Y = CENTER
SUN_RADIUS = 10.0
MAX_FLEET_SPEED = 6.0
TOTAL_TURNS = 500
LAUNCH_CLEARANCE = 0.1
AIM_ITERATIONS = 10
AIM_TURN_WINDOW = 6
PROD_VALUE_EXP       = 1.2
EARLY_PROD_VALUE_EXP = 1.4
RETENTION_EARLY = 0
RETENTION_MID   = 20
RETENTION_LATE  = 30
EARLY_END   = 100
MID_END     = 350
OPENING_SAFE_END      = 8    # turns where enemy cannot plausibly threaten home
OPENING_END           = 40
MAX_INBOUND_ETA       = 80
RETENTION_PROD_FACTOR_SAFE    = 0.0  # turns 0–OPENING_SAFE_END: zero production floor
RETENTION_PROD_FACTOR_OPENING = 1.7  # turns OPENING_SAFE_END–OPENING_END: reduced floor
RETENTION_PROD_FACTOR         = 2    # turns OPENING_END+: normal floor
HOLD_HALFLIFE         = 35.0
HOLD_HALFLIFE_EARLY   = 20.0
STATIC_BUFFER_MULT_EARLY      = 2.0  # extra ships sent to static high-prod planets in early
STATIC_BUFFER_PROD_THRESHOLD  = 3    # minimum production to qualify for static buffer
LOCAL_STRIKE_GROUP_SIZE = 5
LOCAL_STRIKE_CANDIDATES = 7
LOCAL_STRIKE_FINISH_PLANETS = 4
LOCAL_STRIKE_BIG_TARGET = 120
FINISH_ADVANTAGE_SCORE = 0.68
PRESS_ADVANTAGE_SCORE  = 0.55
DEFEND_ADVANTAGE_SCORE = 0.42
FINISH_PROD_SHARE      = 0.58
FINISH_SHIP_SHARE      = 0.52
FINISH_AVAILABLE_RATIO = 0.75
BR_POSTURE_MIN_TURN = 80
BR_FINISH_WEAKEST_RATIO = 1.25
BR_PRESS_WEAKEST_RATIO = 1.05
DEFENSIVE_THREAT_COUNT = 2
DEFENSIVE_HARD_THREAT_COUNT = 3
DEFENSIVE_ENEMY_FLEET_RATIO  = 1.25
TARGET_CHECK_LIMIT        = 3
COUNTER_ATTACK_RADIUS     = 20.0  # fleet within this distance of an enemy planet likely just launched
COUNTER_ATTACK_FACTOR     = 1.3   # score multiplier for recently-depleted enemy planets
WEAKEST_ENEMY_SCORE_MULT_4P = 1.20
BR_ENEMY_BATTLE_MAX_ETA = 35
BR_ENEMY_BATTLE_WEAK_SHIPS = 25
BR_ENEMY_BATTLE_SCORE_MULT = 1.25
BR_OPENING_NEUTRAL_TURN_LIMIT = 80
BR_ROTATING_NEUTRAL_LONG_TRAVEL = 12
BR_ROTATING_NEUTRAL_SEND_FRAC = 0.55
BR_ROTATING_NEUTRAL_SECURITY = 0.55
BR_ROTATING_NEUTRAL_SCORE_MULT = 0.70
ORBITAL_BUFFER_MULT_EARLY = 2.5   # ships multiplier for orbiting targets in early game
ORBITAL_BUFFER_MULT_MID   = 2.2
ORBITAL_BUFFER_MULT_LATE  = 1.8
ORBITAL_BUFFER_AV_REF     = 0.025  # reference angular velocity for scaling (rad/turn)
SECURITY_HALFLIFE          = 30.0
EXPOSED_SECURITY_THRESHOLD = 0.60
ROLE_BIAS_CLOSE_RADIUS = 55.0
ROLE_BIAS_FRONT_DEFENDER_CLOSE_MAX = 6.0
ROLE_BIAS_FRONT_DEFENDER_CLOSE_FRAC = 0.06
ROLE_BIAS_SUPPORT_CLOSE_RADIUS = 30.0
ROLE_BIAS_SUPPORT_CLOSE_MAX = 1.0
ROLE_BIAS_SUPPORT_CLOSE_FRAC = 0.01
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_RADIUS = 28.0
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_MAX = 3.0
ROLE_BIAS_LOCAL_DEFENDER_CLOSE_FRAC = 0.035
ROLE_BIAS_EXPANDER_NEUTRAL_RADIUS = 65.0
ROLE_BIAS_EXPANDER_NEUTRAL_MAX = 5.0
ROLE_BIAS_EXPANDER_NEUTRAL_FRAC = 0.05
ROLE_BIAS_EXPANDER_PROD_BONUS = 0.25
# Territorial-security multiplier on early target score. When enabled, early
# gross value is scaled by (1 - W) + W * security_at_target so scarce opening
# ships prefer locally supportable positions. Mid/late scoring stays raw because
# those phases need broader strategic context than this local score provides.
ENABLE_TERRITORIAL_SCORING = False
TERRITORIAL_WEIGHT = 0.1
# ROI second-pass rerank: after scoring, reorder top TARGET_CHECK_LIMIT
# candidates by per-ship return. Mid/late only. Neutral ROI = prod*useful_turns
# / cost; enemy ROI doubles the numerator to account for the enemy losing that
# production too ("ship change").
ENABLE_ROI_RERANK = True
