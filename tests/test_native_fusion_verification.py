import csv
import importlib.util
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
    def write_csv(self, row):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "telemetry.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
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
        for fused, visionpilot, alpamayo in MODULE.COMPONENTS:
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
        for fused, visionpilot, _ in MODULE.COMPONENTS:
            row[fused] = row[visionpilot]
        with self.assertRaisesRegex(RuntimeError, "positive weight"):
            MODULE.verify(self.write_csv(row), tolerance=1e-6)


if __name__ == "__main__":
    unittest.main()
