import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_fusion.py"
SPEC = importlib.util.spec_from_file_location("render_fusion", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class PlannerPathVisualizationTests(unittest.TestCase):
    def test_reconstruction_starts_at_planner_state(self):
        cte = 0.4
        yaw = 0.12
        path = MODULE.reconstruct_planner_path(cte, yaw, curvature=0.0)

        self.assertAlmostEqual(path[0, 0], 2.0)
        self.assertAlmostEqual(path[0, 1], cte)
        measured_slope = (path[1, 1] - path[0, 1]) / (path[1, 0] - path[0, 0])
        self.assertAlmostEqual(measured_slope, math.tan(yaw))

    def test_v3_reconstruction_uses_fixed_weight_cap(self):
        row = {
            "vp_cte_m": "1.0",
            "vp_yaw_rad": "0.2",
            "vp_curvature": "0.1",
            "alpamayo_valid": "1",
            "alpamayo_cte_m": "0.0",
            "alpamayo_yaw_rad": "0.0",
            "alpamayo_curvature": "0.0",
            "alpamayo_confidence": "0.9",
            "path_valid": "1",
            "path_inliers": "9",
        }

        state = MODULE.v3_fixed_fusion_state(row)

        np.testing.assert_allclose(state, [0.65, 0.13, 0.065], atol=1e-12)

    def test_v3_reconstruction_falls_back_to_alpamayo_without_vp_path(self):
        row = {
            "vp_cte_m": "1.0",
            "vp_yaw_rad": "0.2",
            "vp_curvature": "0.1",
            "alpamayo_valid": "1",
            "alpamayo_cte_m": "-0.3",
            "alpamayo_yaw_rad": "-0.1",
            "alpamayo_curvature": "-0.02",
            "alpamayo_confidence": "0.8",
            "path_valid": "0",
            "path_inliers": "0",
        }

        state = MODULE.v3_fixed_fusion_state(row)

        np.testing.assert_allclose(state, [-0.3, -0.1, -0.02], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
