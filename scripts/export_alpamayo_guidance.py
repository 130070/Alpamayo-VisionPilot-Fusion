#!/usr/bin/env python3
"""Convert cached Alpamayo trajectories into frame-aligned native planner guidance."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch


CSV_FIELDS = [
    "source_frame_id",
    "timestamp_us",
    "alpamayo_t0_us",
    "valid",
    "cte_m",
    "yaw_rad",
    "curvature",
    "confidence",
    "trajectory_spread_m",
    "selected_sample_index",
    "path_points",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--shared-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def prediction_to_current_frame(
    points: np.ndarray, age_seconds: float, prediction_dt_seconds: float = 0.1
) -> np.ndarray:
    """Move a predicted t0 trajectory into its own estimated current ego frame.

    Alpamayo emits one point per 0.1 seconds and the first point is t0+0.1 s. Prepending the ego
    origin lets us interpolate the predicted pose at the source-frame time without reading dataset
    ground-truth egomotion. The remaining path is translated and rotated into that predicted pose.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3 or len(points) < 2:
        raise ValueError("Expected an Alpamayo trajectory shaped [N, 3]")
    path = np.vstack((np.zeros((1, points.shape[1]), dtype=np.float64), points))
    position = max(0.0, age_seconds) / prediction_dt_seconds
    lower = min(int(math.floor(position)), len(path) - 2)
    fraction = min(1.0, max(0.0, position - lower))
    origin = (1.0 - fraction) * path[lower] + fraction * path[lower + 1]

    before = path[max(0, lower - 1), :2]
    after = path[min(len(path) - 1, lower + 2), :2]
    tangent = after - before
    heading = math.atan2(float(tangent[1]), float(tangent[0]))
    cosine = math.cos(heading)
    sine = math.sin(heading)
    translated = points.copy()
    translated[:, :3] -= origin[:3]
    x = translated[:, 0].copy()
    y = translated[:, 1].copy()
    translated[:, 0] = cosine * x + sine * y
    translated[:, 1] = -sine * x + cosine * y
    return translated


def fit_guidance(points: np.ndarray, trajectory_spread_m: float, age_seconds: float) -> dict:
    points = np.asarray(points, dtype=np.float64)
    finite = np.isfinite(points[:, :2]).all(axis=1)
    forward = points[:, 0]
    mask = finite & (forward >= 2.0) & (forward <= 30.0) & (np.abs(points[:, 1]) <= 8.0)
    selected = points[mask, :2]
    if len(selected) < 5:
        return {
            "valid": 0,
            "cte_m": 0.0,
            "yaw_rad": 0.0,
            "curvature": 0.0,
            "confidence": 0.0,
            "path_points": int(len(selected)),
        }

    coefficients = np.polyfit(selected[:, 0], selected[:, 1], deg=2)
    a, b, c = (float(value) for value in coefficients)
    x_min = float(selected[:, 0].min())
    x_max = float(selected[:, 0].max())
    x_ref = x_min
    slope = 2.0 * a * x_ref + b
    cte_m = a * x_ref * x_ref + b * x_ref + c
    yaw_rad = math.atan(slope)

    curvature_x = np.linspace(max(3.0, x_min), min(25.0, x_max), 32)
    slopes = 2.0 * a * curvature_x + b
    curvatures = 2.0 * a / np.power(1.0 + slopes * slopes, 1.5)
    curvature = float(np.median(curvatures))

    support = min(1.0, len(selected) / 24.0)
    horizon = min(1.0, max(0.0, x_max - x_min) / 25.0)
    agreement = math.exp(-max(0.0, trajectory_spread_m) / 2.0)
    freshness = math.exp(-max(0.0, age_seconds) / 4.0)
    confidence = float(np.clip(support * horizon * agreement * freshness, 0.0, 1.0))
    valid = (
        abs(cte_m) <= 3.0
        and abs(yaw_rad) <= 0.6
        and abs(curvature) <= 0.2
        and confidence > 0.05
    )
    return {
        "valid": int(valid),
        "cte_m": cte_m if valid else 0.0,
        "yaw_rad": yaw_rad if valid else 0.0,
        "curvature": curvature if valid else 0.0,
        "confidence": confidence if valid else 0.0,
        "path_points": int(len(selected)),
    }


def main() -> int:
    args = parse_args()
    shared = json.loads(args.shared_metadata.read_text(encoding="utf-8"))
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    if cache.get("clip_id") != shared.get("clip_id"):
        raise RuntimeError(
            f"Alpamayo cache clip {cache.get('clip_id')} does not match shared input "
            f"clip {shared.get('clip_id')}"
        )
    results = sorted(cache.get("results", []), key=lambda item: int(item["t0_us"]))
    if not results:
        raise RuntimeError("Alpamayo cache contains no inference windows")

    timestamps = shared["requested_timestamps_us"]
    rows = []
    for source_frame_id, timestamp_us in enumerate(timestamps):
        active = max(
            (item for item in results if int(item["t0_us"]) <= int(timestamp_us)),
            key=lambda item: int(item["t0_us"]),
            default=results[0],
        )
        selected_index = int(active.get("selected_sample_index", 0))
        trajectory = active["pred_xyz"][0, 0, selected_index].numpy()
        spread = float(active.get("trajectory_spread_m", 0.0))
        age_seconds = (int(timestamp_us) - int(active["t0_us"])) / 1_000_000.0
        current_points = prediction_to_current_frame(trajectory, age_seconds)
        guidance = fit_guidance(current_points, spread, age_seconds)
        rows.append(
            {
                "source_frame_id": source_frame_id,
                "timestamp_us": int(timestamp_us),
                "alpamayo_t0_us": int(active["t0_us"]),
                "valid": guidance["valid"],
                "cte_m": f"{guidance['cte_m']:.8f}",
                "yaw_rad": f"{guidance['yaw_rad']:.8f}",
                "curvature": f"{guidance['curvature']:.8f}",
                "confidence": f"{guidance['confidence']:.8f}",
                "trajectory_spread_m": f"{spread:.8f}",
                "selected_sample_index": selected_index,
                "path_points": guidance["path_points"],
            }
        )

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    valid_rows = sum(int(row["valid"]) for row in rows)
    print(f"Native Alpamayo guidance: {output}")
    print(f"Frames: {len(rows)}, valid: {valid_rows}, invalid: {len(rows) - valid_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
