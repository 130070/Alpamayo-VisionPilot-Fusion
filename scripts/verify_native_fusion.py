#!/usr/bin/env python3
"""Fail unless VisionPilot telemetry proves native Alpamayo planning fusion occurred."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


COMPONENTS = (
    ("cte_m", "vp_cte_m", "alpamayo_cte_m", "alpamayo_cte_weight"),
    ("yaw_rad", "vp_yaw_rad", "alpamayo_yaw_rad", "alpamayo_yaw_weight"),
    ("curvature", "vp_curvature", "alpamayo_curvature", "alpamayo_curvature_weight"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=2e-5)
    parser.add_argument("--neural-model", type=Path)
    return parser.parse_args()


def load_neural_model(path: Path | None) -> dict | None:
    if path is None:
        return None
    model = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    if model.get("format") != "alpamayo-visionpilot-neural-gate-v1":
        raise RuntimeError("Unsupported neural fusion model format")
    return model


def neural_weights(row: dict[str, str], model: dict) -> list[float]:
    vision_confidence = (
        min(1.0, max(0.0, float(row["path_inliers"]) / 30.0))
        if row["path_valid"] == "1"
        else 0.0
    )
    age_seconds = max(
        0.0,
        (float(row["alpamayo_timestamp_us"]) - float(row["alpamayo_t0_us"])) / 1_000_000.0,
    )
    raw = [
        float(row["vp_cte_m"]),
        float(row["vp_yaw_rad"]),
        float(row["vp_curvature"]),
        float(row["alpamayo_cte_m"]),
        float(row["alpamayo_yaw_rad"]),
        float(row["alpamayo_curvature"]),
        float(row["alpamayo_confidence"]),
        math.log1p(max(0.0, float(row["alpamayo_trajectory_spread_m"]))),
        vision_confidence,
        float(row["ego_speed_ms"]),
        age_seconds,
        abs(float(row["vp_curvature"]) - float(row["alpamayo_curvature"])),
    ]
    normalized = [
        (value - mean) / std
        for value, mean, std in zip(raw, model["feature_mean"], model["feature_std"])
    ]
    hidden = [
        math.tanh(bias + sum(weight * value for weight, value in zip(weights, normalized)))
        for weights, bias in zip(model["hidden_weight"], model["hidden_bias"])
    ]
    maximum = float(model["max_alpamayo_weight"])
    return [
        maximum
        / (1.0 + math.exp(-max(-20.0, min(20.0, bias + sum(w * x for w, x in zip(weights, hidden))))))
        for weights, bias in zip(model["output_weight"], model["output_bias"])
    ]


def verify(csv_path: Path, tolerance: float, neural_model_path: Path | None = None) -> dict:
    neural_model = load_neural_model(neural_model_path)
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
    component_weights_available = all(weight in rows[0] for *_, weight in COMPONENTS)
    for fused, visionpilot, alpamayo, weight in COMPONENTS:
        required.update((fused, visionpilot, alpamayo))
        if component_weights_available:
            required.add(weight)
    if neural_model is not None:
        required.update(
            {
                "fusion_mode",
                "path_valid",
                "path_inliers",
                "alpamayo_timestamp_us",
                "alpamayo_t0_us",
                "alpamayo_trajectory_spread_m",
                "ego_speed_ms",
                "vp_cte_m",
                "vp_yaw_rad",
                "vp_curvature",
            }
        )
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise RuntimeError(f"Native-fusion telemetry is missing fields: {', '.join(missing)}")

    valid_rows = 0
    positive_weight_rows = 0
    changed_input_rows = 0
    weights: list[float] = []
    confidences: list[float] = []
    max_residual = {fused: 0.0 for fused, _, _, _ in COMPONENTS}
    max_neural_weight_residual = 0.0
    component_weight_values = {weight: [] for *_, weight in COMPONENTS}

    for row_number, row in enumerate(rows, start=2):
        values = {
            field: float(row[field])
            for field in required
            if field not in {"alpamayo_valid", "fusion_mode"}
        }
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

        if neural_model is not None:
            if row["fusion_mode"] != "neural":
                raise RuntimeError(f"Expected neural fusion at CSV line {row_number}")
            expected_neural_weights = (
                neural_weights(row, neural_model)
                if row["path_valid"] == "1"
                else [1.0, 1.0, 1.0]
            )
        else:
            expected_neural_weights = None

        row_changed = False
        for component_index, (fused, visionpilot, alpamayo, weight_field) in enumerate(COMPONENTS):
            component_weight = values[weight_field] if component_weights_available else weight
            component_weight_values[weight_field].append(component_weight)
            expected = (1.0 - component_weight) * values[visionpilot] + component_weight * values[alpamayo]
            residual = abs(values[fused] - expected)
            max_residual[fused] = max(max_residual[fused], residual)
            if residual > tolerance:
                raise RuntimeError(
                    f"Native-fusion equation failed for {fused} at CSV line {row_number}: "
                    f"actual={values[fused]:.9g}, expected={expected:.9g}, residual={residual:.3g}"
                )
            row_changed |= abs(values[fused] - values[visionpilot]) > tolerance
            if expected_neural_weights is not None:
                neural_residual = abs(component_weight - expected_neural_weights[component_index])
                max_neural_weight_residual = max(max_neural_weight_residual, neural_residual)
                if neural_residual > 5e-5:
                    raise RuntimeError(
                        f"C++ neural weight mismatch for {weight_field} at CSV line {row_number}: "
                        f"actual={component_weight:.9g}, expected={expected_neural_weights[component_index]:.9g}"
                    )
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
        "fusion_mode": "neural" if neural_model is not None else "confidence",
        "component_weight": {
            field: {"min": min(values), "max": max(values)}
            for field, values in component_weight_values.items()
            if values
        },
        "maximum_neural_weight_residual": max_neural_weight_residual,
        "tolerance": tolerance,
        "planner_outputs_checked_finite": ["steering_rad", "acceleration_ms2"],
    }


def main() -> int:
    args = parse_args()
    report = verify(args.csv.expanduser().resolve(), args.tolerance, args.neural_model)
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
