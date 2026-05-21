_target_ledger: dict[int, int] = {}

from .analysis import inbound_friendly_ships


def _refresh_target_ledger(gs):
    for tid in list(_target_ledger):
        planet = gs.planet_by_id.get(tid)
        if planet is None or planet.owner == gs.player:
            del _target_ledger[tid]
            continue
        if inbound_friendly_ships(tid, gs.my_fleets, gs.planet_by_id,
                                  gs.orbiting_planet_ids, gs.angular_velocity) == 0:
            del _target_ledger[tid]
