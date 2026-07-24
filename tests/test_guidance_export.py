import importlib.util
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_alpamayo_guidance.py"
SPEC = importlib.util.spec_from_file_location("export_alpamayo_guidance", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class FitGuidanceTests(unittest.TestCase):
    def test_straight_path(self):
        x = np.linspace(0.5, 35.0, 64)
        points = np.column_stack((x, np.full_like(x, 0.4), np.zeros_like(x)))
        result = MODULE.fit_guidance(points, trajectory_spread_m=0.1, age_seconds=0.0)
        self.assertEqual(result["valid"], 1)
        self.assertAlmostEqual(result["cte_m"], 0.4, places=5)
        self.assertAlmostEqual(result["yaw_rad"], 0.0, places=5)
        self.assertAlmostEqual(result["curvature"], 0.0, places=5)

    def test_left_curve_has_positive_curvature(self):
        x = np.linspace(0.5, 30.0, 64)
        y = 0.002 * x * x
        points = np.column_stack((x, y, np.zeros_like(x)))
        result = MODULE.fit_guidance(points, trajectory_spread_m=0.2, age_seconds=0.5)
        self.assertEqual(result["valid"], 1)
        self.assertGreater(result["yaw_rad"], 0.0)
        self.assertGreater(result["curvature"], 0.0)

    def test_low_support_is_invalid(self):
        points = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        result = MODULE.fit_guidance(points, trajectory_spread_m=0.0, age_seconds=0.0)
        self.assertEqual(result["valid"], 0)

    def test_prediction_frame_advances_without_ground_truth(self):
        x = np.arange(1.0, 11.0)
        points = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
        current = MODULE.prediction_to_current_frame(
            points, age_seconds=0.2, prediction_dt_seconds=0.1
        )
        self.assertAlmostEqual(current[2, 0], 1.0, places=6)
        self.assertAlmostEqual(current[2, 1], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
