from collections import deque
from dataclasses import dataclass


MEMORY_TURNS = 5
MIN_LAUNCH_DROP = 8

_enemy_history: dict[int, deque] = {}
_enemy_memory: dict[int, "EnemyPlanetMemory"] = {}


@dataclass
class EnemyPlanetMemory:
    planet_id: int
    recent_launch_ships: int
    last_launch_turn: int | None
    turns_since_launch: int | None
    launch_confidence: float
    depleted: bool


def reset_enemy_memory() -> None:
    _enemy_history.clear()
    _enemy_memory.clear()


def _blank_memory(planet) -> EnemyPlanetMemory:
    return EnemyPlanetMemory(
        planet_id=planet.id,
        recent_launch_ships=0,
        last_launch_turn=None,
        turns_since_launch=None,
        launch_confidence=0.0,
        depleted=planet.ships < max(MIN_LAUNCH_DROP, planet.production * 2),
    )


def update_enemy_memory(gs) -> None:
    """Track recent enemy planet ship drops as likely launch events.

    Fleet proximity is ambiguous in Orbit Wars; planet garrison deltas are the
    cleaner signal. This layer only exposes assessment facts and does not choose
    tactics.
    """
    if gs.turn == 0:
        reset_enemy_memory()

    current_enemy_ids = {p.id for p in gs.enemy_planets}
    for pid in list(_enemy_history):
        if pid not in current_enemy_ids:
            del _enemy_history[pid]
            _enemy_memory.pop(pid, None)

    for planet in gs.enemy_planets:
        history = _enemy_history.setdefault(planet.id, deque(maxlen=MEMORY_TURNS + 1))
        memory = _enemy_memory.get(planet.id, _blank_memory(planet))

        if history:
            prev_turn, prev_owner, prev_ships, prev_prod = history[-1]
            elapsed = max(1, gs.turn - prev_turn)
            same_enemy_owner = prev_owner == planet.owner
            expected_ships = prev_ships + prev_prod * elapsed
            drop = max(0, int(expected_ships - planet.ships))
            launch_threshold = max(MIN_LAUNCH_DROP, planet.production * 3)

            if same_enemy_owner and drop >= launch_threshold:
                confidence = min(1.0, drop / max(1.0, launch_threshold * 2.0))
                memory = EnemyPlanetMemory(
                    planet_id=planet.id,
                    recent_launch_ships=drop,
                    last_launch_turn=gs.turn,
                    turns_since_launch=0,
                    launch_confidence=confidence,
                    depleted=planet.ships < max(MIN_LAUNCH_DROP, planet.production * 2),
                )
            elif memory.last_launch_turn is not None:
                turns_since = gs.turn - memory.last_launch_turn
                if turns_since <= MEMORY_TURNS:
                    memory = EnemyPlanetMemory(
                        planet_id=planet.id,
                        recent_launch_ships=memory.recent_launch_ships,
                        last_launch_turn=memory.last_launch_turn,
                        turns_since_launch=turns_since,
                        launch_confidence=max(0.0, memory.launch_confidence * (1.0 - turns_since / (MEMORY_TURNS + 1))),
                        depleted=planet.ships < max(MIN_LAUNCH_DROP, planet.production * 2),
                    )
                else:
                    memory = _blank_memory(planet)
            else:
                memory = _blank_memory(planet)

        _enemy_memory[planet.id] = memory
        history.append((gs.turn, planet.owner, planet.ships, planet.production))


def enemy_memory_for(planet_id: int) -> EnemyPlanetMemory | None:
    return _enemy_memory.get(planet_id)
