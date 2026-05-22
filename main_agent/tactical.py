"""Single sensed-state snapshot computed once per turn.

Replaces the pattern where `inbound_friendly_ships`, `inbound_enemy_ships`,
`threat_info`, `_required_garrison`, and `_security_at` were called repeatedly
from many sites with the same arguments. Built once in `agent.py`; all
planner/scoring callsites read from this object instead of re-invoking
the analysis layer.
"""
from dataclasses import dataclass

from .analysis import (
    _required_garrison,
    inbound_enemy_ships,
    inbound_friendly_ships,
    threat_info,
)
from .sources import _security_at


@dataclass
class TacticalView:
    inbound_friendly:  dict   # planet_id -> ships count
    inbound_enemy:     dict   # planet_id -> ships count
    threat:            dict   # planet_id -> (level, eta), my_planets only
    required_garrison: dict   # planet_id -> float, my_planets only
    security:          dict   # planet_id -> ally share in [0,1], my_planets only
    target_security:   dict   # planet_id -> ally share in [0,1], ALL planets

    @classmethod
    def from_gamestate(cls, gs):
        pids = [p.id for p in gs.planets]
        inbound_friendly = {
            pid: inbound_friendly_ships(pid, gs.my_fleets, gs.planet_by_id,
                                        gs.orbiting_planet_ids, gs.angular_velocity)
            for pid in pids
        }
        inbound_enemy = {
            pid: inbound_enemy_ships(pid, gs.enemy_fleets, gs.planet_by_id,
                                     gs.orbiting_planet_ids, gs.angular_velocity)
            for pid in pids
        }
        threat = {
            p.id: threat_info(p, gs.enemy_fleets, gs.planet_by_id,
                              gs.orbiting_planet_ids, gs.angular_velocity)
            for p in gs.my_planets
        }
        required_garrison = {
            p.id: _required_garrison(p, gs.enemy_fleets, gs.planet_by_id,
                                     gs.orbiting_planet_ids, gs.angular_velocity)
            for p in gs.my_planets
        }
        security = {p.id: _security_at(p.x, p.y, gs) for p in gs.my_planets}
        target_security = {p.id: _security_at(p.x, p.y, gs) for p in gs.planets}
        return cls(inbound_friendly, inbound_enemy, threat, required_garrison,
                   security, target_security)
