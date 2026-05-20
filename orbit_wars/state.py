import math

from kaggle_environments.envs.orbit_wars.orbit_wars import Fleet, Planet, ROTATION_RADIUS_LIMIT

from .constants import SUN_X, SUN_Y, TOTAL_TURNS


class GameState:
    def __init__(self, obs):
        get = obs.get if isinstance(obs, dict) else lambda f, d=None: getattr(obs, f, d)

        self.player           = get("player", 0)
        self.turn             = get("step", 0)
        self.angular_velocity = get("angular_velocity", 0.0)
        self.comet_planet_ids = set(get("comet_planet_ids", []))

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

        self.turns_remaining = TOTAL_TURNS - self.turn
