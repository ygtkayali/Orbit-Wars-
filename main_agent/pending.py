"""Tracks ships our agent has committed to targets but not yet seen captured.

Replaces the module-level `_target_ledger` dict that was mutated implicitly by
execution and read by the planner. PendingFleets is created once in agent.py
and threaded explicitly through planner and executor.
"""
from dataclasses import dataclass, field


@dataclass
class PendingFleets:
    by_target: dict = field(default_factory=dict)

    def refresh(self, gs, view):
        """Drop entries for targets we've captured or that no longer have
        inbound friendly fleets — they've either arrived or been lost."""
        for tid in list(self.by_target):
            planet = gs.planet_by_id.get(tid)
            if planet is None or planet.owner == gs.player:
                del self.by_target[tid]
                continue
            if view.inbound_friendly[tid] == 0:
                del self.by_target[tid]

    def record(self, target_id, ships):
        self.by_target[target_id] = self.by_target.get(target_id, 0) + ships

    def get(self, target_id):
        return self.by_target.get(target_id, 0)
