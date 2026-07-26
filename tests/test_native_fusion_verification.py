import csv
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_native_fusion.py"
SPEC = importlib.util.spec_from_file_location("verify_native_fusion", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


FIELDS = [
    "frame_id",
    "alpamayo_valid",
    "alpamayo_confidence",
    "alpamayo_weight",
    "steering_rad",
    "acceleration_ms2",
    "cte_m",
    "vp_cte_m",
    "alpamayo_cte_m",
    "yaw_rad",
    "vp_yaw_rad",
    "alpamayo_yaw_rad",
    "curvature",
    "vp_curvature",
    "alpamayo_curvature",
]


class NativeFusionVerificationTests(unittest.TestCase):
    def write_csv(self, row, fields=FIELDS):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "telemetry.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow(row)
        return path

    def valid_row(self):
        weight = 0.25
        row = {
            "frame_id": 2,
            "alpamayo_valid": 1,
            "alpamayo_confidence": 0.8,
            "alpamayo_weight": weight,
            "steering_rad": 0.1,
            "acceleration_ms2": -0.2,
        }
        for fused, visionpilot, alpamayo, _ in MODULE.COMPONENTS:
            row[visionpilot] = 0.8
            row[alpamayo] = 0.0
            row[fused] = (1.0 - weight) * row[visionpilot]
        return row

    def test_accepts_proven_weighted_fusion(self):
        report = MODULE.verify(self.write_csv(self.valid_row()), tolerance=1e-6)
        self.assertTrue(report["verified"])
        self.assertEqual(report["positive_weight_rows"], 1)
        self.assertEqual(report["changed_planner_input_rows"], 1)

    def test_rejects_output_that_was_not_fused(self):
        row = self.valid_row()
        row["cte_m"] = row["vp_cte_m"]
        with self.assertRaisesRegex(RuntimeError, "equation failed"):
            MODULE.verify(self.write_csv(row), tolerance=1e-6)

    def test_rejects_zero_weight(self):
        row = self.valid_row()
        row["alpamayo_weight"] = 0.0
        for fused, visionpilot, _, _ in MODULE.COMPONENTS:
            row[fused] = row[visionpilot]
        with self.assertRaisesRegex(RuntimeError, "positive weight"):
            MODULE.verify(self.write_csv(row), tolerance=1e-6)

    def test_neural_weight_forward_contract(self):
        row = {
            "path_inliers": "15",
            "path_valid": "1",
            "alpamayo_timestamp_us": "2000000",
            "alpamayo_t0_us": "1500000",
            "vp_cte_m": "0.2",
            "vp_yaw_rad": "0.1",
            "vp_curvature": "0.01",
            "alpamayo_cte_m": "0.3",
            "alpamayo_yaw_rad": "0.2",
            "alpamayo_curvature": "0.02",
            "alpamayo_confidence": "0.8",
            "alpamayo_trajectory_spread_m": "1.0",
            "ego_speed_ms": "8.0",
        }
        model = {
            "feature_mean": [0.0] * 12,
            "feature_std": [1.0] * 12,
            "hidden_weight": [[0.0] * 12],
            "hidden_bias": [0.0],
            "output_weight": [[0.0], [0.0], [0.0]],
            "output_bias": [0.0, math.log(3.0), -math.log(3.0)],
            "max_alpamayo_weight": 0.8,
        }

        weights = MODULE.neural_weights(row, model)

        self.assertAlmostEqual(weights[0], 0.4)
        self.assertAlmostEqual(weights[1], 0.6)
        self.assertAlmostEqual(weights[2], 0.2)

    def test_neural_verifier_accepts_invalid_path_safety_fallback(self):
        neural_fields = FIELDS + [
            "alpamayo_cte_weight",
            "alpamayo_yaw_weight",
            "alpamayo_curvature_weight",
            "fusion_mode",
            "path_valid",
            "path_inliers",
            "alpamayo_timestamp_us",
            "alpamayo_t0_us",
            "alpamayo_trajectory_spread_m",
            "ego_speed_ms",
        ]
        row = self.valid_row()
        row.update(
            {
                "alpamayo_weight": 1.0,
                "alpamayo_cte_weight": 1.0,
                "alpamayo_yaw_weight": 1.0,
                "alpamayo_curvature_weight": 1.0,
                "fusion_mode": "neural",
                "path_valid": 0,
                "path_inliers": 0,
                "alpamayo_timestamp_us": 2_000_000,
                "alpamayo_t0_us": 1_500_000,
                "alpamayo_trajectory_spread_m": 1.0,
                "ego_speed_ms": 8.0,
            }
        )
        for fused, _, alpamayo, _ in MODULE.COMPONENTS:
            row[fused] = row[alpamayo]

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        model_path = Path(temporary.name) / "model.json"
        model_path.write_text(
            json.dumps(
                {
                    "format": "alpamayo-visionpilot-neural-gate-v1",
                    "feature_mean": [0.0] * 12,
                    "feature_std": [1.0] * 12,
                    "hidden_weight": [[0.0] * 12],
                    "hidden_bias": [0.0],
                    "output_weight": [[0.0], [0.0], [0.0]],
                    "output_bias": [0.0, 0.0, 0.0],
                    "max_alpamayo_weight": 0.8,
                }
            ),
            encoding="utf-8",
        )

        report = MODULE.verify(
            self.write_csv(row, neural_fields), tolerance=1e-6, neural_model_path=model_path
        )

        self.assertTrue(report["verified"])
        self.assertEqual(report["fusion_mode"], "neural")


if __name__ == "__main__":
    unittest.main()
