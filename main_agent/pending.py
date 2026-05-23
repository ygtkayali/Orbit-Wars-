"""Tracks ships our agent has committed to targets but not yet seen captured.

Replaces the module-level `_target_ledger` dict that was mutated implicitly by
execution and read by the planner. PendingFleets is created once in agent.py
and threaded explicitly through planner and executor.
"""
from dataclasses import dataclass, field


@dataclass
class PendingFleets:
    by_target: dict = field(default_factory=dict)   # tid -> (ships, eta_turn)

    def refresh(self, gs, view):
        """Drop entries for targets we've captured or whose fleets have
        arrived (ETA passed and no more inbound)."""
        for tid in list(self.by_target):
            planet = gs.planet_by_id.get(tid)
            if planet is None or planet.owner == gs.player:
                del self.by_target[tid]
                continue
            _, eta_turn = self.by_target[tid]
            if gs.turn >= eta_turn and view.inbound_friendly[tid] == 0:
                del self.by_target[tid]

    def record(self, target_id, ships, eta_turn):
        existing_ships, existing_eta = self.by_target.get(target_id, (0, 0))
        self.by_target[target_id] = (existing_ships + ships, max(existing_eta, eta_turn))

    def get(self, target_id):
        entry = self.by_target.get(target_id)
        return entry[0] if entry else 0
