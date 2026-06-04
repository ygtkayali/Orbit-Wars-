"""Frozen Phase-0 hyperparameters and structural constants.

These are the dimensions/limits the observation, action, and reward contracts
are built against. Treat them as a versioned contract: changing a tensor
dimension here is a contract change (bump CONTRACT_VERSION).
"""

# --- contract version -------------------------------------------------------
CONTRACT_VERSION = "0.1.0"

# --- board / engine facts (mirrors kaggle orbit_wars constants) -------------
BOARD_SIZE = 100.0
CENTER = 50.0
SUN_RADIUS = 10.0
CORNER_DIST = 70.71067811865476           # hypot(50, 50): max planet-to-center
TOTAL_TURNS = 500                          # episodeSteps
MAX_FLEET_SPEED = 6.0
SHIPS_LOG_REF = 1000.0                     # engine fleet-speed reference
PROD_MIN, PROD_MAX = 1, 5                  # production is an integer 1..5
ANGVEL_MIN, ANGVEL_MAX = 0.025, 0.05       # angular_velocity sampling range
COMET_SPAWN_STEPS = (50, 150, 250, 350, 450)

# --- entity-set sizing (dynamic map -> pad+mask, no fixed slots) ------------
# 20-40 base planets (5-10 groups of 4) + comet headroom (groups of 4 live at
# a time around spawn steps). 56 gives comfortable margin.
P_MAX = 56
F_MAX = 128
S_MAX = 56                                 # max of my source planets (<= P_MAX)

# --- action space -----------------------------------------------------------
K_MAX_LAUNCHES = 8                         # cap launches/turn (heuristic max 7)
AMOUNT_BUCKETS = (
    "capture_need",        # exact arrival-time capture threshold (+1)
    "capture_need_buffer", # capture_need * AMOUNT_BUFFER_MULT
    "frac_25",             # 25% of available
    "frac_50",             # 50% of available
    "frac_75",             # 75% of available
    "all_but_reserve",     # available - reserve
)
N_AMOUNT_BUCKETS = len(AMOUNT_BUCKETS)
AMOUNT_BUFFER_MULT = 1.3
# Reserve floor kept on a source when resolving "all_but_reserve". 0 => policy
# learns the reserve (roadmap: prefer raw ships + committed, learn reserve).
SOURCE_RESERVE = 0

# --- reward / discounting ---------------------------------------------------
GAMMA = 0.997
GAE_LAMBDA = 0.95
TERMINAL_WIN = 1.0
TERMINAL_LOSS = -1.0
TERMINAL_DRAW = 0.0

# --- curriculum horizons ----------------------------------------------------
HORIZONS = (10, 40, 100, 200, 500)

# --- seed bands (train/eval isolation; ~1e9 space) --------------------------
TRAIN_SEED_MAX = 800_000_000               # train seeds < 8e8
EVAL_SEED_MIN = 900_000_000                # eval seeds >= 9e8
EVAL_QUICK_COUNT = 200
EVAL_HEADLINE_COUNT = 1000
