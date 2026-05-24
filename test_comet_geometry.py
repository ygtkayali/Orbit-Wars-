import math
import unittest

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

from main_agent.geometry import (
    aim_angle,
    comet_remaining_life,
    first_hit_turn,
    predict_comet_position,
)


class CometGeometryTest(unittest.TestCase):
    def setUp(self):
        self.source = Planet(1, 0, 20.0, 70.0, 2.0, 100, 1)
        self.target = Planet(2, -1, 80.0, 70.0, 5.0, 10, 1)
        self.comet = Planet(99, -1, 50.0, 70.0, 1.0, 4, 1)
        self.planet_by_id = {
            self.source.id: self.source,
            self.target.id: self.target,
            self.comet.id: self.comet,
        }

    def test_predicts_comet_position_and_life_from_path_index(self):
        groups = [{
            "planet_ids": [99],
            "paths": [[(48.0, 70.0), (50.0, 70.0), (52.0, 70.0)]],
            "path_index": 1,
        }]

        self.assertEqual(predict_comet_position(99, groups, 1), (52.0, 70.0))
        self.assertEqual(comet_remaining_life(99, groups), 2)
        self.assertIsNone(predict_comet_position(99, groups, 2))

    def test_comet_path_blocks_direct_route(self):
        groups = [{
            "planet_ids": [99],
            "paths": [[(50.0, 70.0)] * 20],
            "path_index": 0,
        }]

        hit = first_hit_turn(
            self.source.x, self.source.y, self.source.radius, self.target.id,
            self.planet_by_id, set(), 0.0, 50, 0.0, 20,
            groups, {99},
        )

        self.assertIsNone(hit)

    def test_expired_comet_path_does_not_block_route(self):
        groups = [{
            "planet_ids": [99],
            "paths": [[(50.0, 70.0)]],
            "path_index": 1,
        }]

        hit = first_hit_turn(
            self.source.x, self.source.y, self.source.radius, self.target.id,
            self.planet_by_id, set(), 0.0, 50, 0.0, 20,
            groups, {99},
        )

        self.assertIsNotNone(hit)

    def test_aim_offsets_around_comet_when_target_can_still_be_hit(self):
        groups = [{
            "planet_ids": [99],
            "paths": [[(50.0, 70.0)] * 20],
            "path_index": 0,
        }]

        angle = aim_angle(
            self.source.x, self.source.y, self.source.radius, self.target.id,
            self.planet_by_id, set(), 0.0, 50, groups, {99},
        )

        self.assertIsNotNone(angle)
        self.assertGreater(abs(angle), 0.0)
        self.assertLess(abs(angle), math.pi / 12)


if __name__ == "__main__":
    unittest.main()
