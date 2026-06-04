"""Security field (`_security_at`) ported from main_agent for the self-contained
TacticalView. Ally-vs-enemy distance-weighted share at a point, in [0,1]; drives
`security` / `target_security`. Byte-identical to main_agent.sources._security_at
(verified by tests/test_port_equivalence.py).
"""
import math

from .constants import SECURITY_HALFLIFE
from .geometry import distance


def _security_at(x, y, gs):
    ally_w = sum(
        (p.production + 0.05 * p.ships) * math.exp(-distance(p.x, p.y, x, y) / SECURITY_HALFLIFE)
        for p in gs.my_planets
    )
    enemy_w = sum(
        (p.production + 0.05 * p.ships) * math.exp(-distance(p.x, p.y, x, y) / SECURITY_HALFLIFE)
        for p in gs.enemy_planets
    )
    enemy_w += sum(
        0.05 * f.ships * math.exp(-distance(f.x, f.y, x, y) / SECURITY_HALFLIFE)
        for f in gs.enemy_fleets
    )
    total = ally_w + enemy_w
    return ally_w / total if total > 1e-9 else 0.5
