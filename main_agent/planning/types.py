from dataclasses import dataclass, field

from ..analysis import inbound_enemy_ships, inbound_friendly_ships


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    priority:         str          # "expand" | "attack" | "reinforce"
    group_id:         int = None   # set for coop members; shared across the group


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
    def fresh(cls, gs, target_pool, pending, committed=None, targeted=None):
        """Build a context for a new assignment pass.

        `pending` is the PendingFleets registry: ships we've launched in prior
        turns that haven't arrived yet. Friendly inbound is the max of live
        fleet count and pending count so we don't double-commit.
        """
        if committed is None:
            committed = {p.id: 0 for p in gs.my_planets}
        if targeted is None:
            targeted = set()
        target_ids = [t.id for t in target_pool]
        friendly_inbound = {
            tid: max(
                inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id,
                                       gs.orbiting_planet_ids, gs.angular_velocity),
                pending.get(tid),
            )
            for tid in target_ids
        }
        enemy_inbound = {
            tid: inbound_enemy_ships(tid, gs.enemy_fleets, gs.planet_by_id,
                                     gs.orbiting_planet_ids, gs.angular_velocity)
            for tid in target_ids
        }
        return cls(
            committed=committed,
            targeted=targeted,
            friendly_inbound=friendly_inbound,
            enemy_inbound=enemy_inbound,
        )
