import math
import unittest

import numpy as np

from guidance.tracking_metrics import aggregate_tracking, measure_tracking


class TrackingMetricsTest(unittest.TestCase):
    def measure(self, times, robot, target, **kwargs):
        params = dict(robot_radius=0.3, target_radius=0.3, desired_distance=1.0)
        params.update(kwargs)
        return measure_tracking(times, robot, target, **params)

    def test_perfect_following_has_zero_errors_and_safe_distance(self):
        result, trace = self.measure([0, 1], [[0, 0], [1, 0]], [[1, 0], [2, 0]])
        self.assertAlmostEqual(result["mean_center_distance_m"], 1)
        self.assertAlmostEqual(result["mean_surface_clearance_m"], 0.4)
        self.assertEqual(result["distance_mae_m"], 0)
        self.assertEqual(result["distance_rmse_m"], 0)
        self.assertEqual(result["following_position_rmse_m"], 0)
        self.assertEqual(result["safe_tracking_ratio"], 1)
        self.assertEqual(result["unsafe_proximity_ratio"], 0)
        self.assertFalse(result["target_contact"])
        self.assertEqual(trace["time_s"], [0, 1])

    def test_nonuniform_timestamps_are_time_weighted_not_sample_weighted(self):
        result, _ = self.measure(
            [0, 1, 4], [[0, 0]] * 3, [[1, 0], [2, 0], [2, 0]], tolerance=0.25
        )
        self.assertAlmostEqual(result["mean_center_distance_m"], 1.875)
        self.assertAlmostEqual(result["distance_mae_m"], 0.875)
        self.assertAlmostEqual(result["distance_rmse_m"], math.sqrt(5 / 6))
        self.assertAlmostEqual(result["within_distance_band_ratio"], 0.0625)
        self.assertAlmostEqual(result["too_far_ratio"], 0.9375)

    def test_interval_contact_is_detected_even_when_endpoints_are_safe(self):
        result, _ = self.measure([0, 1], [[0, 0]] * 2, [[-1, 0], [1, 0]])
        self.assertAlmostEqual(result["mean_center_distance_m"], 0.5)
        self.assertAlmostEqual(result["distance_mae_m"], 0.5)
        self.assertAlmostEqual(result["distance_rmse_m"], math.sqrt(1 / 3))
        self.assertEqual(result["min_center_distance_m"], 0)
        self.assertAlmostEqual(result["min_surface_clearance_m"], -0.6)
        self.assertAlmostEqual(result["overlap_time_ratio"], 0.6)
        self.assertAlmostEqual(result["unsafe_proximity_ratio"], 0.8)
        self.assertTrue(result["target_contact"])

    def test_distance_and_following_position_distinguish_sideways_tracking(self):
        result, _ = self.measure([0, 1], [[0, 1], [1, 1]], [[1, 0], [2, 0]])
        self.assertAlmostEqual(result["distance_rmse_m"], math.sqrt(2) - 1)
        self.assertAlmostEqual(result["following_position_rmse_m"], 1)

    def test_stationary_boundary_is_included_in_band_but_not_unsafe(self):
        result, _ = self.measure(
            [0, 1], [[0, 0]] * 2, [[1, 0]] * 2, tolerance=0, safe_clearance=0.4
        )
        self.assertEqual(result["within_distance_band_ratio"], 1)
        self.assertEqual(result["unsafe_proximity_ratio"], 0)
        self.assertEqual(result["safe_tracking_ratio"], 1)

    def test_respawn_jumps_are_excluded_and_coverage_is_reported(self):
        result, trace = self.measure(
            [0, 1, 2, 3],
            [[0, 0]] * 4,
            [[1, 0], [1, 0], [100, 0], [100, 0]],
            target_radius=[0.3, 0.3, 0.5, 0.5],
            valid_intervals=[True, False, True],
        )
        self.assertAlmostEqual(result["mean_center_distance_m"], 50.5)
        self.assertAlmostEqual(result["mean_surface_clearance_m"], 49.8)
        self.assertEqual(result["observed_time_s"], 2)
        self.assertEqual(result["elapsed_time_s"], 3)
        self.assertEqual(result["observation_coverage"], 2 / 3)
        self.assertEqual(trace["valid_intervals"], [True, False, True])

    def test_episode_mean_and_time_pooling_use_different_explicit_weights(self):
        first, _ = self.measure([0, 1], [[0, 0]] * 2, [[1, 0]] * 2)
        second, _ = self.measure([0, 3], [[0, 0]] * 2, [[3, 0]] * 2)
        summary = aggregate_tracking([first, second])
        self.assertEqual(summary["episode_mean"]["mean_center_distance_m"], 2)
        self.assertEqual(summary["pooled_time"]["mean_center_distance_m"], 2.5)
        self.assertEqual(summary["episode_mean"]["distance_rmse_m"], 1)
        self.assertAlmostEqual(summary["pooled_time"]["distance_rmse_m"], math.sqrt(3))

    def test_geometric_integrals_match_numerical_reference(self):
        rng = np.random.default_rng(42)
        alpha = np.linspace(0, 1, 20001)
        for _ in range(5):
            target = rng.normal(size=(2, 2))
            result, _ = self.measure([0, 2], [[0, 0]] * 2, target)
            distances = np.linalg.norm(
                target[0] + alpha[:, None] * (target[1] - target[0]), axis=1
            )
            self.assertAlmostEqual(
                result["mean_center_distance_m"],
                np.trapezoid(distances, alpha),
                places=7,
            )
            self.assertAlmostEqual(
                result["distance_mae_m"],
                np.trapezoid(abs(distances - 1), alpha),
                places=7,
            )
            self.assertAlmostEqual(
                result["distance_rmse_m"],
                math.sqrt(np.trapezoid((distances - 1) ** 2, alpha)),
                places=7,
            )

    def test_metrics_are_invariant_to_subdividing_the_same_motion(self):
        coarse, _ = self.measure([0, 2], [[0, 0], [0.4, 0.2]], [[-1, 0.1], [1, 0.3]])
        alpha = np.linspace(0, 1, 11)
        robot = alpha[:, None] * np.array([0.4, 0.2])
        target = np.array([-1, 0.1]) + alpha[:, None] * np.array([2, 0.2])
        fine, _ = self.measure((alpha * 2).tolist(), robot, target)
        for key in (
            "mean_center_distance_m",
            "distance_mae_m",
            "distance_rmse_m",
            "min_surface_clearance_m",
            "within_distance_band_ratio",
            "safe_tracking_ratio",
            "overlap_time_ratio",
            "following_position_rmse_m",
        ):
            self.assertAlmostEqual(coarse[key], fine[key], places=8, msg=key)

    def test_invalid_observations_fail_instead_of_becoming_valid_metrics(self):
        for times in ([0, 0], [1, 0]):
            with self.assertRaises(ValueError):
                self.measure(times, [[0, 0]] * 2, [[1, 0]] * 2)
        with self.assertRaises(ValueError):
            self.measure([0, 1], [[0, 0]] * 2, [[1, 0]] * 2, robot_radius=-0.1)
        with self.assertRaises(ValueError):
            self.measure([0, 1], [[0, 0]] * 2, [[1, 0]] * 2, target_radius=[0.3, 0.5])


if __name__ == "__main__":
    unittest.main()
