import unittest

import torch

from guidance import GuidanceConfig, WallCost
from guidance.corridor import corridor_walls


class CorridorTest(unittest.TestCase):
    def test_corridor_confines_disk_and_allows_forward_motion(self):
        cost = WallCost(corridor_walls(), robot_radius=0.3)
        # Default SocialNav start and goal lie in the hall, along its length.
        self.assertGreater(cost.swept_clearance([0, -4], [0, 4]), 0)
        self.assertLess(cost.swept_clearance([0, 0], [2, 0]), 0)
        self.assertLess(cost.swept_clearance([0, 0], [-2, 0]), 0)
        self.assertLess(cost.swept_clearance([0, 4], [0, 7]), 0)
        # Wall-to-wall width 2 m minus diameter 0.6 m: center x in (-0.7, 0.7).
        self.assertGreater(cost.swept_clearance([0.69, 0], [0.69, 1]), 0)
        self.assertLess(cost.swept_clearance([0.71, 0], [0.71, 1]), 0)

    def test_guidance_reduces_sideways_velocity_without_blocking_forward(self):
        cost = WallCost(
            corridor_walls(1.2), config=GuidanceConfig(strength=5, steps=20)
        )
        original = torch.tensor([[1.0, 1.0]])
        refined = cost.refine(original, [[0, 0]], [0], -1, 1)
        self.assertLess(abs(refined[0, 0].item()), 0.3)
        torch.testing.assert_close(refined[:, 1], original[:, 1])

    def test_dimensions_and_optional_open_ends(self):
        with self.assertRaises(ValueError):
            corridor_walls(width=0)
        with self.assertRaises(ValueError):
            corridor_walls(length=float("inf"))
        cost = WallCost(corridor_walls(open_ends=True))
        self.assertGreater(cost.swept_clearance([0, 4], [0, 7]), 0)


if __name__ == "__main__":
    unittest.main()
