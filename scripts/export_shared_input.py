#!/usr/bin/env python3
"""Export one PhysicalAI-AV front-camera stream for both inference backends."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import mediapy as media
import numpy as np
import physical_ai_av
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpamayo-root", type=Path, required=True)
    parser.add_argument("--clip-id", default="030c760c-ae38-49aa-9ad8-f5650a545d26")
    parser.add_argument("--start-seconds", type=float, default=5.1)
    parser.add_argument("--duration-seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--lane-width", type=float, default=3.6)
    parser.add_argument("--near-distance", type=float, default=6.0)
    parser.add_argument("--far-distance", type=float, default=30.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_alpamayo_demo(alpamayo_root: Path):
    project_backend = Path(__file__).resolve().with_name("alpamayo_backend.py")
    demo_path = project_backend if project_backend.is_file() else alpamayo_root / "alpamayo_10s_sliding_demo.py"
    if not demo_path.is_file():
        raise FileNotFoundError(f"Alpamayo demo script not found: {demo_path}")
    spec = importlib.util.spec_from_file_location("alpamayo_fusion_demo", demo_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {demo_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def speed_at(egomotion, timestamp_us: int, half_window_us: int = 100_000) -> float:
    pose_a = egomotion(timestamp_us - half_window_us).pose
    pose_b = egomotion(timestamp_us + half_window_us).pose
    relative = pose_a.inv() * pose_b
    delta = relative.apply(np.zeros((1, 3), dtype=np.float64))[0]
    return float(np.linalg.norm(delta[:2]) / (2.0 * half_window_us / 1_000_000.0))


def write_h_yaml(path: Path, matrix: np.ndarray) -> None:
    values = [float(value) for value in matrix.reshape(-1)]
    rows = []
    for index in range(0, 9, 3):
        rows.append("          " + ", ".join(f"{value:.15e}" for value in values[index:index + 3]))
    data = ",\n".join(rows)
    path.write_text(
        "%YAML:1.0\n"
        "---\n"
        "# Generated from PhysicalAI-AV camera intrinsics and extrinsics.\n"
        "# Maps resized front-camera pixels to vehicle coordinates: x=forward, y=left.\n"
        "H: !!opencv-matrix\n"
        "  rows: 3\n"
        "  cols: 3\n"
        "  dt: d\n"
        "  data: [ " + data.lstrip() + " ]\n",
        encoding="utf-8",
    )


def four_point_homography(image_points: np.ndarray, road_points: np.ndarray) -> np.ndarray:
    """Solve the 8-DoF image-to-road homography with h33 fixed to one."""
    coefficients = []
    targets = []
    for (u, v), (x, y) in zip(image_points, road_points):
        coefficients.append([u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v])
        targets.append(x)
        coefficients.append([0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v])
        targets.append(y)
    solution = np.linalg.solve(
        np.asarray(coefficients, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
    )
    return np.append(solution, 1.0).reshape(3, 3)


def main() -> int:
    args = parse_args()
    alpamayo_root = args.alpamayo_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.fps <= 0 or args.duration_seconds <= 0:
        raise ValueError("FPS and duration must be positive")

    demo = load_alpamayo_demo(alpamayo_root)
    demo.CLIP_ID = args.clip_id
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    frame_count = int(round(args.duration_seconds * args.fps))
    start_us = int(round(args.start_seconds * 1_000_000))
    step_us = int(round(1_000_000 / args.fps))
    timestamps = start_us + np.arange(frame_count, dtype=np.int64) * step_us

    reader = avdi.get_clip_feature(
        args.clip_id,
        "camera_front_wide_120fov",
        maybe_stream=True,
    )
    decoded, actual_timestamps = reader.decode_images_from_timestamps(timestamps)
    reader.close()
    frames = np.stack(
        [
            np.asarray(
                Image.fromarray(frame).resize(
                    (args.width, args.height),
                    Image.Resampling.LANCZOS,
                )
            )
            for frame in decoded
        ]
    )
    video_path = output_dir / "input.mp4"
    media.write_video(str(video_path), frames, fps=args.fps)

    egomotion = avdi.get_clip_feature(
        args.clip_id,
        avdi.features.LABELS.EGOMOTION,
        maybe_stream=True,
    )
    speeds = [speed_at(egomotion, int(timestamp)) for timestamp in timestamps]
    speed_path = output_dir / "frame_speed.txt"
    # VisionPilot consumes speed only after its two-frame inference buffer is ready.
    # Its first inference result belongs to source frame 1, so start the speed file there.
    visionpilot_speeds = speeds[1:]
    speed_path.write_text(
        "".join(f"{speed:.6f}\n" for speed in visionpilot_speeds),
        encoding="utf-8",
    )

    context = demo.load_projection_context()
    half_width = args.lane_width / 2.0
    world_points = np.array(
        [
            [args.near_distance, +half_width, 0.0],
            [args.near_distance, -half_width, 0.0],
            [args.far_distance, +half_width, 0.0],
            [args.far_distance, -half_width, 0.0],
        ],
        dtype=np.float64,
    )
    image_points, valid = demo.project_vehicle_points(world_points, context)
    if not bool(np.all(valid)):
        raise RuntimeError(f"Calibration points are outside the resized image: {valid.tolist()}")
    road_points = world_points[:, :2].astype(np.float32)
    homography = four_point_homography(image_points, road_points)
    h_path = output_dir / "H.yaml"
    write_h_yaml(h_path, homography)

    preview = Image.fromarray(frames[0]).convert("RGB")
    draw = ImageDraw.Draw(preview)
    labels = ("near-left", "near-right", "far-left", "far-right")
    for label, point in zip(labels, image_points):
        x, y = int(round(point[0])), int(round(point[1]))
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 220, 0))
        draw.text((x + 10, y - 16), label, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    preview_path = output_dir / "calibration_preview.jpg"
    preview.save(preview_path, quality=94)

    metadata = {
        "clip_id": args.clip_id,
        "camera": "camera_front_wide_120fov",
        "start_seconds": args.start_seconds,
        "duration_seconds": args.duration_seconds,
        "fps": args.fps,
        "frame_count": frame_count,
        "resolution": [args.width, args.height],
        "requested_timestamps_us": [int(value) for value in timestamps],
        "decoded_timestamps_us": [int(value) for value in actual_timestamps],
        "speed_mps": speeds,
        "visionpilot_speed_source_frame_ids": list(range(1, frame_count)),
        "speed_summary_mps": {
            "min": min(speeds),
            "mean": float(np.mean(speeds)),
            "max": max(speeds),
        },
        "calibration": {
            "lane_width_m": args.lane_width,
            "near_distance_m": args.near_distance,
            "far_distance_m": args.far_distance,
            "vehicle_points_xyz": world_points.tolist(),
            "image_points_xy": image_points.tolist(),
            "homography_image_to_vehicle_xy": homography.tolist(),
        },
    }
    metadata_path = output_dir / "shared_input_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Shared input video: {video_path}")
    print(f"Frame speeds:       {speed_path}")
    print(f"VisionPilot H:      {h_path}")
    print(f"Calibration preview:{preview_path}")
    print(f"Speed mean:         {np.mean(speeds):.3f} m/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
