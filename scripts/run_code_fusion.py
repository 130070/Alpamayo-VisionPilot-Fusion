#!/usr/bin/env python3
"""Run native planning-level Alpamayo + VisionPilot fusion from one entry point."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fusion_core import FusionRunConfig, FusionRunner  # noqa: E402


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def parse_args() -> argparse.Namespace:
    home = Path.home()
    alpamayo_root = env_path("ALPAMAYO_ROOT", home / "alpamayo1.5")
    parser = argparse.ArgumentParser(
        description=(
            "Run native planning fusion: shared input and Alpamayo guidance export, VisionPilot "
            "calibration, native C++ planning fusion, and auditable trajectory rendering."
        )
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--alpamayo-root", type=Path, default=alpamayo_root)
    parser.add_argument("--visionpilot-root", type=Path, default=env_path("VISIONPILOT_ROOT", home / "vision_pilot"))
    parser.add_argument("--work-dir", type=Path, default=env_path("FUSION_WORK_DIR", PROJECT_ROOT / "outputs/work"))
    parser.add_argument("--output-dir", type=Path, default=env_path("FUSION_OUTPUT_DIR", PROJECT_ROOT / "outputs/final"))
    parser.add_argument(
        "--alpamayo-cache",
        type=Path,
        default=env_path(
            "ALPAMAYO_CACHE",
            alpamayo_root / "outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt",
        ),
    )
    parser.add_argument(
        "--clip-id",
        default=os.environ.get("FUSION_CLIP_ID", "030c760c-ae38-49aa-9ad8-f5650a545d26"),
    )
    parser.add_argument("--start-seconds", type=float, default=env_float("FUSION_START_SECONDS", 5.1))
    parser.add_argument("--near-distance", type=float, default=env_float("FUSION_NEAR_DISTANCE", 6.0))
    parser.add_argument("--far-distance", type=float, default=env_float("FUSION_FAR_DISTANCE", 30.0))
    parser.add_argument("--lane-width", type=float, default=env_float("FUSION_LANE_WIDTH", 3.6))
    parser.add_argument(
        "--lane-departure-threshold",
        type=float,
        default=env_float("FUSION_LANE_DEPARTURE_THRESHOLD", 1.8),
    )
    parser.add_argument(
        "--alpamayo-max-weight",
        type=float,
        default=env_float("FUSION_ALPAMAYO_MAX_WEIGHT", 0.35),
        help="Maximum Alpamayo contribution when VisionPilot has a valid lane path (0..1).",
    )
    fusion_mode = parser.add_mutually_exclusive_group()
    fusion_mode.add_argument(
        "--neural-fusion-model",
        type=Path,
        default=PROJECT_ROOT / "models/neural_fusion_v4.json",
        help="Learned gate JSON (default: models/neural_fusion_v4.json).",
    )
    fusion_mode.add_argument(
        "--no-neural-fusion",
        action="store_true",
        help="Disable the learned gate and reproduce the v3 confidence-fusion path.",
    )
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = FusionRunConfig(
        project_root=args.project_root.expanduser().resolve(),
        alpamayo_root=args.alpamayo_root.expanduser().resolve(),
        visionpilot_root=args.visionpilot_root.expanduser().resolve(),
        work_dir=args.work_dir.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        alpamayo_cache=args.alpamayo_cache.expanduser().resolve(),
        clip_id=args.clip_id,
        start_seconds=args.start_seconds,
        near_distance=args.near_distance,
        far_distance=args.far_distance,
        lane_width=args.lane_width,
        lane_departure_threshold=args.lane_departure_threshold,
        alpamayo_max_weight=args.alpamayo_max_weight,
        neural_fusion_model=(
            None
            if args.no_neural_fusion
            else args.neural_fusion_model.expanduser().resolve()
        ),
        hf_endpoint=args.hf_endpoint,
    )
    FusionRunner(config).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
