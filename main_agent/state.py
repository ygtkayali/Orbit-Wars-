import math
from collections import defaultdict

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet, ROTATION_RADIUS_LIMIT

from .constants import *


def _weakest_enemy(enemy_planets, owner_strength, owner_production):
    enemy_owners = {p.owner for p in enemy_planets}
    if not enemy_owners:
        return None
    return min(
        enemy_owners,
        key=lambda owner: (
            owner_strength.get(owner, 0)
            + owner_production.get(owner, 0) * 15
        ),
    )


def _strongest_enemy(owner_strength, player):
    enemy_owners = [owner for owner in owner_strength if owner != player]
    if not enemy_owners:
        return None
    return max(enemy_owners, key=lambda owner: owner_strength.get(owner, 0))


class GameState:
    def __init__(self, obs):
        get = obs.get if isinstance(obs, dict) else lambda f, d=None: getattr(obs, f, d)

        self.player           = get("player", 0)
        self.turn             = get("step", 0)
        self.angular_velocity = get("angular_velocity", 0.0)
        self.comet_planet_ids = set(get("comet_planet_ids", []))
        self.comet_groups     = get("comets", []) or []

        self.initial_planets      = [Planet(*p) for p in get("initial_planets", [])]
        self.initial_planet_by_id = {p.id: p for p in self.initial_planets}

        self.planets      = [Planet(*p) for p in get("planets", [])]
        self.fleets       = [Fleet(*f)  for f in get("fleets",  [])]
        self.planet_by_id = {p.id: p for p in self.planets}

        self.orbiting_planet_ids = {
            p.id for p in self.initial_planets
            if math.hypot(p.x - SUN_X, p.y - SUN_Y) + p.radius < ROTATION_RADIUS_LIMIT
        }

        self.my_planets      = [p for p in self.planets if p.owner == self.player           and p.id not in self.comet_planet_ids]
        self.enemy_planets   = [p for p in self.planets if p.owner not in (self.player, -1) and p.id not in self.comet_planet_ids]
        self.neutral_planets = [p for p in self.planets if p.owner == -1                    and p.id not in self.comet_planet_ids]
        self.comets          = [p for p in self.planets if p.id in self.comet_planet_ids]

        self.my_fleets    = [f for f in self.fleets if f.owner == self.player]
        self.enemy_fleets = [f for f in self.fleets if f.owner != self.player]

        self.owner_strength = defaultdict(int)
        self.owner_production = defaultdict(int)
        for planet in self.planets:
            if planet.owner == -1 or planet.id in self.comet_planet_ids:
                continue
            self.owner_strength[planet.owner] += int(planet.ships)
            self.owner_production[planet.owner] += int(planet.production)
        for fleet in self.fleets:
            if fleet.owner == -1:
                continue
            self.owner_strength[fleet.owner] += int(fleet.ships)

        self.active_players = set(self.owner_strength)
        self.num_players = len(self.active_players)
        self.is_four_player = self.num_players >= 4

        self.my_total = self.owner_strength.get(self.player, 0)
        self.my_prod = self.owner_production.get(self.player, 0)
        self.enemy_total = sum(
            strength for owner, strength in self.owner_strength.items()
            if owner != self.player
        )
        self.enemy_prod = sum(
            production for owner, production in self.owner_production.items()
            if owner != self.player
        )

        self.weakest_enemy = _weakest_enemy(
            self.enemy_planets, self.owner_strength, self.owner_production
        )
        self.weakest_enemy_strength = (
            self.owner_strength.get(self.weakest_enemy, 0)
            if self.weakest_enemy is not None else 0
        )
        self.strongest_enemy = _strongest_enemy(self.owner_strength, self.player)
        self.strongest_enemy_strength = (
            self.owner_strength.get(self.strongest_enemy, 0)
            if self.strongest_enemy is not None else 0
        )

        self.turns_remaining = TOTAL_TURNS - self.turn
