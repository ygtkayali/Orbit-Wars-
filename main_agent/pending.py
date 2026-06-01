"""Tracks ships our agent has committed to targets but not yet seen captured.

Replaces the module-level `_target_ledger` dict that was mutated implicitly by
execution and read by the planner. PendingFleets is created once in agent.py
and threaded explicitly through planner and executor.
"""
from dataclasses import dataclass, field


@dataclass
class PendingFleets:
    by_target: dict = field(default_factory=dict)   # tid -> (ships, eta_turn)
    capture_targets: set = field(default_factory=set)
    recent_captures: dict = field(default_factory=dict)  # tid -> capture turn

    def refresh(self, gs, view):
        """Drop entries for targets we've captured or whose fleets have
        arrived (ETA passed and no more inbound)."""
        for tid in list(self.by_target):
            planet = gs.planet_by_id.get(tid)
            if planet is None or planet.owner == gs.player:
                if planet is not None and tid in self.capture_targets:
                    self.recent_captures[tid] = gs.turn
                del self.by_target[tid]
                self.capture_targets.discard(tid)
                continue
            _, eta_turn = self.by_target[tid]
            if gs.turn >= eta_turn and view.inbound_friendly[tid] == 0:
                del self.by_target[tid]
                self.capture_targets.discard(tid)

    def record(self, target_id, ships, eta_turn, capture_attempt=False):
        existing_ships, existing_eta = self.by_target.get(target_id, (0, 0))
        self.by_target[target_id] = (existing_ships + ships, max(existing_eta, eta_turn))
        if capture_attempt:
            self.capture_targets.add(target_id)

    def get(self, target_id):
        entry = self.by_target.get(target_id)
        return entry[0] if entry else 0

    def recent_footholds(self, gs, window):
        """Return owned planets captured by our recent attack/expand intents."""
        for tid, captured_turn in list(self.recent_captures.items()):
            planet = gs.planet_by_id.get(tid)
            if (
                planet is None
                or planet.owner != gs.player
                or captured_turn > gs.turn
                or gs.turn - captured_turn >= window
            ):
                del self.recent_captures[tid]
        return {
            tid: captured_turn
            for tid, captured_turn in self.recent_captures.items()
        }
