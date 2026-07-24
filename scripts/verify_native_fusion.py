#!/usr/bin/env python3
"""Fail unless VisionPilot telemetry proves native Alpamayo planning fusion occurred."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


COMPONENTS = (
    ("cte_m", "vp_cte_m", "alpamayo_cte_m"),
    ("yaw_rad", "vp_yaw_rad", "alpamayo_yaw_rad"),
    ("curvature", "vp_curvature", "alpamayo_curvature"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=2e-5)
    return parser.parse_args()


def verify(csv_path: Path, tolerance: float) -> dict:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("Native-fusion telemetry contains no inference rows")

    required = {
        "frame_id",
        "alpamayo_valid",
        "alpamayo_confidence",
        "alpamayo_weight",
        "steering_rad",
        "acceleration_ms2",
    }
    for fused, visionpilot, alpamayo in COMPONENTS:
        required.update((fused, visionpilot, alpamayo))
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise RuntimeError(f"Native-fusion telemetry is missing fields: {', '.join(missing)}")

    valid_rows = 0
    positive_weight_rows = 0
    changed_input_rows = 0
    weights: list[float] = []
    confidences: list[float] = []
    max_residual = {fused: 0.0 for fused, _, _ in COMPONENTS}

    for row_number, row in enumerate(rows, start=2):
        values = {field: float(row[field]) for field in required if field != "alpamayo_valid"}
        if not all(math.isfinite(value) for value in values.values()):
            raise RuntimeError(f"Non-finite native-fusion value at CSV line {row_number}")
        if row["alpamayo_valid"] != "1":
            continue

        valid_rows += 1
        weight = values["alpamayo_weight"]
        if not 0.0 <= weight <= 1.0:
            raise RuntimeError(f"Invalid Alpamayo weight {weight} at CSV line {row_number}")
        weights.append(weight)
        confidences.append(values["alpamayo_confidence"])
        if weight > tolerance:
            positive_weight_rows += 1

        row_changed = False
        for fused, visionpilot, alpamayo in COMPONENTS:
            expected = (1.0 - weight) * values[visionpilot] + weight * values[alpamayo]
            residual = abs(values[fused] - expected)
            max_residual[fused] = max(max_residual[fused], residual)
            if residual > tolerance:
                raise RuntimeError(
                    f"Native-fusion equation failed for {fused} at CSV line {row_number}: "
                    f"actual={values[fused]:.9g}, expected={expected:.9g}, residual={residual:.3g}"
                )
            row_changed |= abs(values[fused] - values[visionpilot]) > tolerance
        changed_input_rows += int(row_changed)

    if valid_rows == 0:
        raise RuntimeError("No frame contains valid Alpamayo guidance")
    if positive_weight_rows != valid_rows:
        raise RuntimeError(
            f"Only {positive_weight_rows}/{valid_rows} valid guidance rows have positive weight"
        )
    if changed_input_rows == 0:
        raise RuntimeError("Alpamayo guidance did not change any VisionPilot planner input")

    return {
        "verified": True,
        "fusion_boundary": "VisionPilot C++ planner input",
        "equation": "fused=(1-alpamayo_weight)*visionpilot+alpamayo_weight*alpamayo",
        "telemetry_rows": len(rows),
        "valid_alpamayo_rows": valid_rows,
        "positive_weight_rows": positive_weight_rows,
        "changed_planner_input_rows": changed_input_rows,
        "alpamayo_weight": {"min": min(weights), "max": max(weights)},
        "alpamayo_confidence": {"min": min(confidences), "max": max(confidences)},
        "maximum_equation_residual": max_residual,
        "tolerance": tolerance,
        "planner_outputs_checked_finite": ["steering_rad", "acceleration_ms2"],
    }


def main() -> int:
    args = parse_args()
    report = verify(args.csv.expanduser().resolve(), args.tolerance)
    output = args.report.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Native planning fusion verified: {output}")
    print(
        f"Rows: {report['telemetry_rows']}, positive weights: "
        f"{report['positive_weight_rows']}, changed planner inputs: "
        f"{report['changed_planner_input_rows']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
