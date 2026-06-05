from dataclasses import dataclass, field


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    priority:         str          # "expand" | "attack" | "reinforce"
    group_id:         int = None   # set for coop members; shared across the group
    min_capture:      int = 0      # planner's arrival-time threshold for solo;
                                   # exec drops if send < this. Coop members keep 0
                                   # and use legacy target.ships check instead.
    eta:              int = 0      # absolute game turn when this fleet arrives


@dataclass
class AssignmentContext:
    """Mutable state threaded through one assignment pass.

    Replaces the previous bag of 5 implicit kwargs (committed, targeted,
    friendly_inbound, enemy_inbound, planned_support).
    """
    committed:        dict                                       # planning view: += needed
    targeted:         set
    friendly_inbound: dict
    enemy_inbound:    dict
    planned_support:  dict = field(default_factory=dict)
    intents:          list = field(default_factory=list)
    exec_committed:   dict = field(default_factory=dict)          # exec view: += actual send (= buffered)

    @classmethod
    def fresh(cls, gs, view, target_pool, pending, committed=None, targeted=None):
        """Build a context for a new assignment pass.

        Reads inbound counts from `view` (the per-turn TacticalView snapshot).
        Friendly inbound is max(view, pending) so we don't double-commit ships
        already in flight from prior turns.
        """
        if committed is None:
            committed = {p.id: 0 for p in gs.my_planets}
        if targeted is None:
            targeted = set()
        target_ids = [t.id for t in target_pool]
        friendly_inbound = {tid: max(view.inbound_friendly[tid], pending.get(tid))
                            for tid in target_ids}
        enemy_inbound = {tid: view.inbound_enemy[tid] for tid in target_ids}
        return cls(
            committed=committed,
            targeted=targeted,
            friendly_inbound=friendly_inbound,
            enemy_inbound=enemy_inbound,
        )
