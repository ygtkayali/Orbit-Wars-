"""Engine + feature-computation constants for the self-contained rl/ ports.

Mirrors the subset of main_agent/constants.py that the ported feature/physics
modules (state, geometry, analysis, tactical, sources) reference, so those
copies' `from .constants import *` resolves here. Shared engine facts are
re-exported from config (single source of truth); the feature-horizon params are
the frozen *semantics* of the descriptive features (NOT the heuristic's Tier-4
scoring weights, which are deliberately excluded from rl/).

Values are identical to main_agent/constants.py — verified by
tests/test_port_equivalence.py.
"""
from .config import CENTER, MAX_FLEET_SPEED, SUN_RADIUS, TOTAL_TURNS  # noqa: F401  re-exported for `import *`

# Sun position (engine: board-centered).
SUN_X = CENTER
SUN_Y = CENTER

# Geometry / aim-angle search.
LAUNCH_CLEARANCE = 0.1
AIM_ITERATIONS = 10
AIM_TURN_WINDOW = 6

# Feature-computation horizons / params (descriptive-feature semantics).
PROD_VALUE_EXP = 1.2
FUTURE_THREAT_HORIZON = 10
EXPOSURE_HORIZON = 15
EXPOSURE_WEIGHT = 0.3
DANGER_ZONE_RADIUS = 10
MAX_INBOUND_ETA = 80
READINESS_ETA = 12
READINESS_FRACTION = 0.5
SECURITY_HALFLIFE = 30.0

# 4-player enemy-battle feature gates (TacticalView._enemy_battle_opportunities).
BR_ENEMY_BATTLE_MAX_ETA = 35
BR_ENEMY_BATTLE_WEAK_SHIPS = 25
