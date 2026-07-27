#!/usr/bin/env python3
"""Render Alpamayo and VisionPilot inference on one shared camera stream."""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
from pathlib import Path

import mediapy as media
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720
VIDEO_HEIGHT = 620
ALPAMAYO_BLUE = (30, 174, 255)
GROUND_TRUTH_RED = (255, 70, 55)
FUSED_GREEN = (55, 235, 135)
VISIONPILOT_ORANGE = (255, 165, 55)
V3_YELLOW = (255, 220, 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpamayo-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--shared-metadata", type=Path, required=True)
    parser.add_argument("--visionpilot-video", type=Path, required=True)
    parser.add_argument("--visionpilot-csv", type=Path, required=True)
    parser.add_argument(
        "--clean-video",
        type=Path,
        help=(
            "Optional clean shared-input video. When the derived CTE lane-departure state is none, "
            "the renderer restores VisionPilot's fixed lane-warning HUD area from this clean frame "
            "so stale internal warning graphics do not contradict the exported telemetry."
        ),
    )
    parser.add_argument("--calibration-report", type=Path)
    parser.add_argument(
        "--lane-departure-threshold",
        type=float,
        default=None,
        help=(
            "CTE threshold in meters for the derived lane-departure field. "
            "Defaults to half the exported lane width when available, otherwise "
            "the calibration report threshold, otherwise 1.8 m."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_alpamayo_demo(alpamayo_root: Path):
    project_backend = Path(__file__).resolve().with_name("alpamayo_backend.py")
    demo_path = project_backend if project_backend.is_file() else alpamayo_root / "alpamayo_10s_sliding_demo.py"
    spec = importlib.util.spec_from_file_location("alpamayo_fusion_demo", demo_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import Alpamayo demo helpers from {demo_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_video(path: Path) -> list[np.ndarray]:
    frames = np.asarray(media.read_video(str(path)))
    if frames.ndim != 4 or len(frames) == 0:
        raise RuntimeError(f"Video contains no decodable frames: {path}")
    return [frame for frame in frames]


def load_telemetry(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"VisionPilot telemetry is empty: {path}")
    return rows


def font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, text_font, width: int, lines: int) -> list[str]:
    words = text.split()
    output: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if draw.textbbox((0, 0), candidate, font=text_font)[2] <= width:
            current = candidate
        else:
            if current:
                output.append(current)
            current = word
            if len(output) == lines:
                break
    if current and len(output) < lines:
        output.append(current)
    if len(output) == lines and len(" ".join(output).split()) < len(words):
        output[-1] = output[-1].rstrip(".") + "..."
    return output


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start: int = 14) -> ImageFont.ImageFont:
    for size in range(start, 9, -1):
        candidate = font(size)
        if draw.textbbox((0, 0), text, font=candidate)[2] <= max_width:
            return candidate
    return font(9)


def selected_coc(result: dict) -> str:
    value = result["cot"]
    if isinstance(value, str) and value.startswith("["):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value
    if isinstance(value, (list, tuple)) and value:
        index = min(int(result.get("selected_sample_index", 0)), len(value) - 1)
        value = value[index]
    return str(value)


def project_result(demo, result: dict, timestamp_us: int, context: dict):
    all_pred_t0 = result["pred_xyz"][0, 0].numpy()
    selected_index = int(result.get("selected_sample_index", 0))
    pred_t0 = all_pred_t0[selected_index]
    gt_t0 = result["gt_xyz"][0, 0].numpy()
    left_t0, right_t0 = demo.trajectory_corridor(pred_t0)

    projected = []
    for points in (pred_t0, gt_t0, left_t0, right_t0):
        current = demo.transform_from_prediction_frame(
            points,
            int(result["t0_us"]),
            timestamp_us,
            context,
        )
        projected.append(demo.project_vehicle_points(current, context))
    candidates = []
    for index, points in enumerate(all_pred_t0):
        if index == selected_index:
            continue
        current = demo.transform_from_prediction_frame(
            points,
            int(result["t0_us"]),
            timestamp_us,
            context,
        )
        candidates.append(demo.project_vehicle_points(current, context))
    return projected, candidates


def scale_points(points: np.ndarray, width: int, height: int) -> np.ndarray:
    return points * np.array([width / 1280.0, height / 720.0], dtype=np.float64)


def reconstruct_planner_path(
    cte_m: float,
    yaw_rad: float,
    curvature: float,
    near_m: float = 2.0,
    far_m: float = 30.0,
    samples: int = 96,
) -> np.ndarray:
    """Approximate the planner's lateral state as a vehicle-frame road curve."""
    forward = np.linspace(near_m, far_m, samples, dtype=np.float64)
    delta = forward - near_m
    slope = np.tan(float(yaw_rad))
    quadratic = 0.5 * float(curvature) * np.power(1.0 + slope * slope, 1.5)
    lateral = float(cte_m) + slope * delta + quadratic * delta * delta
    return np.column_stack((forward, lateral, np.zeros_like(forward)))


def v3_fixed_fusion_state(row: dict[str, str]) -> tuple[float, float, float]:
    visionpilot = np.array(
        [
            telemetry_value(row, "vp_cte_m"),
            telemetry_value(row, "vp_yaw_rad"),
            telemetry_value(row, "vp_curvature"),
        ],
        dtype=np.float64,
    )
    if row.get("alpamayo_valid") != "1":
        return tuple(float(value) for value in visionpilot)
    alpamayo = np.array(
        [
            telemetry_value(row, "alpamayo_cte_m"),
            telemetry_value(row, "alpamayo_yaw_rad"),
            telemetry_value(row, "alpamayo_curvature"),
        ],
        dtype=np.float64,
    )
    if row.get("path_valid") != "1":
        return tuple(float(value) for value in alpamayo)
    path_confidence = np.clip(telemetry_value(row, "path_inliers") / 30.0, 0.0, 1.0)
    vision_confidence = max(0.15, float(path_confidence))
    alpamayo_confidence = max(0.0, telemetry_value(row, "alpamayo_confidence"))
    weight = min(
        0.35,
        alpamayo_confidence / max(1e-6, alpamayo_confidence + vision_confidence),
    )
    fused = (1.0 - weight) * visionpilot + weight * alpamayo
    return tuple(float(value) for value in fused)


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    points: np.ndarray,
    fill: tuple[int, int, int, int],
    width: int,
    dash_points: int = 4,
) -> None:
    for start in range(0, len(points) - 1, dash_points * 2):
        segment = points[start : min(len(points), start + dash_points + 1)]
        if len(segment) >= 2:
            draw.line([tuple(point) for point in segment], fill=fill, width=width)


def draw_planner_comparison(
    frame: np.ndarray,
    telemetry: dict[str, str] | None,
    demo,
    context: dict,
) -> np.ndarray:
    if telemetry is None:
        return frame
    height, width = frame.shape[:2]
    base = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    states = (
        (
            "visionpilot",
            (
                telemetry_value(telemetry, "vp_cte_m"),
                telemetry_value(telemetry, "vp_yaw_rad"),
                telemetry_value(telemetry, "vp_curvature"),
            ),
            VISIONPILOT_ORANGE,
        ),
        ("v3", v3_fixed_fusion_state(telemetry), V3_YELLOW),
        (
            "v4",
            (
                telemetry_value(telemetry, "cte_m"),
                telemetry_value(telemetry, "yaw_rad"),
                telemetry_value(telemetry, "curvature"),
            ),
            FUSED_GREEN,
        ),
    )
    for name, state, color in states:
        points = reconstruct_planner_path(*state)
        pixels, valid = demo.project_vehicle_points(points, context)
        line = scale_points(pixels, width, height)[valid].round().astype(int)
        if len(line) < 2:
            continue
        if name == "v4":
            draw.line([tuple(point) for point in line], fill=(*color, 255), width=9)
            draw.line([tuple(point) for point in line], fill=(245, 255, 248, 245), width=3)
        else:
            draw_dashed_line(draw, line, (*color, 245), width=5)
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


def draw_alpamayo_overlay(
    frame: np.ndarray,
    projected_bundle,
) -> np.ndarray:
    height, width = frame.shape[:2]
    projected, candidates = projected_bundle
    (pred_px, pred_valid), (gt_px, gt_valid), (left_px, left_valid), (right_px, right_valid) = projected
    pred_px = scale_points(pred_px, width, height)
    gt_px = scale_points(gt_px, width, height)
    left_px = scale_points(left_px, width, height)
    right_px = scale_points(right_px, width, height)

    base = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for candidate_px, candidate_valid in candidates:
        candidate_px = scale_points(candidate_px, width, height)
        candidate_line = candidate_px[candidate_valid].round().astype(int)
        if len(candidate_line) >= 2:
            draw.line(
                [tuple(point) for point in candidate_line],
                fill=(95, 205, 255, 130),
                width=3,
            )
    corridor_valid = pred_valid & left_valid & right_valid
    indices = np.flatnonzero(corridor_valid)
    if len(indices) >= 3:
        polygon_array = np.vstack([left_px[indices], right_px[indices[::-1]]]).round().astype(int)
        polygon = [tuple(point) for point in polygon_array]
        draw.polygon(polygon, fill=(*ALPAMAYO_BLUE, 65))
        draw.line([tuple(point) for point in left_px[indices].round().astype(int)], fill=(*ALPAMAYO_BLUE, 230), width=3)
        draw.line([tuple(point) for point in right_px[indices].round().astype(int)], fill=(*ALPAMAYO_BLUE, 230), width=3)

    pred_line = pred_px[pred_valid].round().astype(int)
    gt_line = gt_px[gt_valid].round().astype(int)
    if len(pred_line) >= 2:
        draw.line([tuple(point) for point in pred_line], fill=(*ALPAMAYO_BLUE, 255), width=7)
        for point in pred_line[::8]:
            x, y = int(point[0]), int(point[1])
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(245, 250, 255, 255))
    if len(gt_line) >= 2:
        draw.line([tuple(point) for point in gt_line], fill=(*GROUND_TRUTH_RED, 240), width=4)
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


def draw_header(frame: np.ndarray) -> np.ndarray:
    base = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((14, 14, 590, 174), radius=7, fill=(0, 0, 0, 190))
    draw.text((30, 24), "V4.1 PLANNER PATH COMPARISON", font=font(19), fill=(255, 255, 255, 255))
    legend = (
        (FUSED_GREEN, "v4.1 neural fused planner", 58, 8),
        (V3_YELLOW, "v3 fixed-gate planner", 84, 5),
        (VISIONPILOT_ORANGE, "VisionPilot pre-fusion estimate", 110, 5),
        (ALPAMAYO_BLUE, "Alpamayo future trajectory", 136, 5),
        (GROUND_TRUTH_RED, "Ground truth (evaluation only)", 162, 4),
    )
    for color, text, y, line_width in legend:
        draw.line((30, y, 72, y), fill=(*color, 255), width=line_width)
        draw.text((84, y - 10), text, font=font(14), fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


def draw_gate_panel(frame: np.ndarray, telemetry: dict[str, str] | None) -> np.ndarray:
    if telemetry is None:
        return frame
    base = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    left = base.width - 330
    draw.rounded_rectangle((left, 14, base.width - 14, 142), radius=7, fill=(0, 0, 0, 190))
    draw.text((left + 16, 24), "ALPAMAYO EXPERT WEIGHT", font=font(15), fill=(255, 255, 255, 255))
    weights = (
        ("CTE", telemetry_value(telemetry, "alpamayo_cte_weight", telemetry_value(telemetry, "alpamayo_weight"))),
        ("YAW", telemetry_value(telemetry, "alpamayo_yaw_weight", telemetry_value(telemetry, "alpamayo_weight"))),
        ("CURV", telemetry_value(telemetry, "alpamayo_curvature_weight", telemetry_value(telemetry, "alpamayo_weight"))),
    )
    for index, (label, value) in enumerate(weights):
        value = float(np.clip(value, 0.0, 1.0))
        y = 56 + index * 27
        draw.text((left + 16, y - 4), label, font=font(13), fill=(220, 226, 232, 255))
        bar_left = left + 70
        bar_right = base.width - 62
        draw.rectangle((bar_left, y, bar_right, y + 11), fill=(68, 75, 82, 230))
        draw.rectangle((bar_left, y, bar_left + int((bar_right - bar_left) * value), y + 11), fill=(*FUSED_GREEN, 255))
        draw.text((base.width - 54, y - 5), f"{value:.2f}", font=font(12), fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


def telemetry_value(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def lane_departure_state(row: dict[str, str] | None, threshold: float) -> str:
    if row is None or row.get("path_valid") != "1":
        return ""
    cte = telemetry_value(row, "cte_m", 0.0)
    if cte < -threshold:
        return "left"
    if cte > threshold:
        return "right"
    return "none"


def lane_departure_threshold(shared: dict, calibration: dict, override: float | None) -> float:
    if override is not None:
        return override
    try:
        lane_width = float(shared.get("calibration", {}).get("lane_width_m", 0.0))
        if lane_width > 0:
            return lane_width / 2.0
    except (TypeError, ValueError):
        pass
    return float(calibration.get("warning_threshold_m", 1.8))


def suppress_stale_lane_warning_hud(
    frame: np.ndarray, clean_frame: np.ndarray | None, departure: str
) -> np.ndarray:
    if clean_frame is None or departure != "none":
        return frame
    restored = frame.copy()
    height, width = restored.shape[:2]
    if clean_frame.shape[:2] != (height, width):
        clean_frame = np.asarray(
            Image.fromarray(clean_frame).resize((width, height), Image.Resampling.LANCZOS)
        )
    # VisionPilot paints lane-departure status as a full-height strip on the left.
    hud_width = min(width, 148)
    restored[:, :hud_width] = clean_frame[:, :hud_width]
    return restored


def build_canvas(
    frame: np.ndarray,
    result: dict,
    telemetry: dict[str, str] | None,
    relative_seconds: float,
    lane_warning_threshold_m: float,
) -> np.ndarray:
    visual = np.asarray(
        Image.fromarray(frame).resize((CANVAS_WIDTH, VIDEO_HEIGHT), Image.Resampling.LANCZOS)
    )
    visual = draw_header(visual)
    visual = draw_gate_panel(visual, telemetry)
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), (10, 13, 17))
    canvas.paste(Image.fromarray(visual), (0, 0))
    draw = ImageDraw.Draw(canvas)

    body = font(18)
    label = font(15)
    draw.rectangle((0, VIDEO_HEIGHT, CANVAS_WIDTH, CANVAS_HEIGHT), fill=(10, 13, 17))
    draw.text((22, VIDEO_HEIGHT + 10), "ALPAMAYO CHAIN-OF-CAUSATION", font=label, fill=(95, 202, 255))
    coc = selected_coc(result)
    for index, line in enumerate(wrap_text(draw, coc, body, 760, 2)):
        draw.text((22, VIDEO_HEIGHT + 34 + index * 23), line, font=body, fill=(245, 247, 250))

    if telemetry is None:
        metrics = [
            "VISIONPILOT  two-frame buffer warm-up",
            "PATHS  neural comparison begins on source frame 1",
            f"ALPAMAYO  selectedADE {float(result.get('selected_ade_m', result['min_ade_m'])):.3f} m",
        ]
    else:
        cipo = telemetry_value(telemetry, "cipo_distance_m", -1.0)
        cipo_text = f"{cipo:.1f} m" if telemetry.get("has_cipo") == "1" and cipo >= 0 else "none"
        speed = telemetry_value(telemetry, "ego_speed_ms")
        steering = telemetry_value(telemetry, "steering_rad")
        acceleration = telemetry_value(telemetry, "acceleration_ms2")
        latency = telemetry_value(telemetry, "parallel_wall_ms")
        cte = telemetry_value(telemetry, "cte_m")
        cte_weight = telemetry_value(
            telemetry, "alpamayo_cte_weight", telemetry_value(telemetry, "alpamayo_weight")
        )
        yaw_weight = telemetry_value(
            telemetry, "alpamayo_yaw_weight", telemetry_value(telemetry, "alpamayo_weight")
        )
        curvature_weight = telemetry_value(
            telemetry, "alpamayo_curvature_weight", telemetry_value(telemetry, "alpamayo_weight")
        )
        departure = lane_departure_state(telemetry, lane_warning_threshold_m)
        departure_text = departure.upper() if departure and departure != "none" else "none"
        v3_cte, _, _ = v3_fixed_fusion_state(telemetry)
        metrics = [
            f"VP  speed {speed:.2f} m/s | CIPO {cipo_text}",
            f"PATH CTE  v3 {v3_cte:+.2f} -> v4.1 {cte:+.2f} m",
            f"GATE Alpamayo c/y/k  {cte_weight:.2f}/{yaw_weight:.2f}/{curvature_weight:.2f}",
            f"CTRL  steer {steering:+.3f} rad | accel {acceleration:+.2f} m/s2",
            f"ALP  selectedADE {float(result.get('selected_ade_m', result['min_ade_m'])):.3f} m | "
            f"best-{int(result.get('num_traj_samples', 1))} {float(result['min_ade_m']):.3f} m | {latency:.1f} ms",
        ]
    metrics_left = 825
    metrics_width = CANVAS_WIDTH - metrics_left - 18
    metrics_step = 17 if len(metrics) > 3 else 26
    for index, line in enumerate(metrics):
        draw.text(
            (metrics_left, VIDEO_HEIGHT + 7 + index * metrics_step),
            line,
            font=fit_font(draw, line, metrics_width),
            fill=(225, 230, 236),
        )
    return np.asarray(canvas)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shared = json.loads(args.shared_metadata.read_text(encoding="utf-8"))
    demo = load_alpamayo_demo(args.alpamayo_root.expanduser().resolve())
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    if cache.get("clip_id") != shared["clip_id"]:
        raise RuntimeError(
            f"Alpamayo cache clip {cache.get('clip_id')} does not match shared input "
            f"clip {shared['clip_id']}"
        )
    demo.CLIP_ID = shared["clip_id"]
    results = sorted(cache["results"], key=lambda item: int(item["t0_us"]))
    if not results:
        raise RuntimeError("Alpamayo cache contains no inference windows")
    calibration = {}
    if args.calibration_report and args.calibration_report.is_file():
        calibration = json.loads(args.calibration_report.read_text(encoding="utf-8"))
    lane_warning_threshold_m = lane_departure_threshold(
        shared, calibration, args.lane_departure_threshold
    )

    vision_frames = load_video(args.visionpilot_video)
    clean_frames = load_video(args.clean_video) if args.clean_video else None
    if clean_frames is not None and len(clean_frames) != len(vision_frames):
        raise RuntimeError(
            f"Clean video and VisionPilot video must have the same frame count; "
            f"clean={len(clean_frames)}, visionpilot={len(vision_frames)}"
        )
    telemetry_rows = load_telemetry(args.visionpilot_csv)
    expected_fps = float(shared["fps"])
    if len(telemetry_rows) != len(vision_frames) - 1:
        raise RuntimeError(
            f"Expected one warm-up frame plus telemetry for every remaining frame; "
            f"video={len(vision_frames)}, telemetry={len(telemetry_rows)}"
        )

    context = demo.load_projection_context()
    start_us = int(round(float(shared["start_seconds"]) * 1_000_000))
    step_us = int(round(1_000_000 / expected_fps))
    fused_frames = []
    merged_rows = []

    for index, frame in enumerate(vision_frames):
        source_frame_id = index
        telemetry = None if index == 0 else telemetry_rows[index - 1]
        timestamp_us = start_us + source_frame_id * step_us
        active = max(
            (item for item in results if int(item["t0_us"]) <= timestamp_us),
            key=lambda item: int(item["t0_us"]),
            default=results[0],
        )
        departure = lane_departure_state(telemetry, lane_warning_threshold_m)
        clean_frame = clean_frames[index] if clean_frames is not None else None
        frame = suppress_stale_lane_warning_hud(frame, clean_frame, departure)
        projected = project_result(demo, active, timestamp_us, context)
        overlaid = draw_alpamayo_overlay(frame, projected)
        overlaid = draw_planner_comparison(overlaid, telemetry, demo, context)
        relative_seconds = source_frame_id / expected_fps
        fused_frames.append(
            build_canvas(overlaid, active, telemetry, relative_seconds, lane_warning_threshold_m)
        )
        merged_rows.append(
            {
                "output_frame": index,
                "source_frame_id": source_frame_id,
                "visionpilot_model_frame_id": telemetry.get("frame_id", "") if telemetry else "",
                "relative_seconds": f"{relative_seconds:.3f}",
                "alpamayo_t0_seconds": f"{int(active['t0_us']) / 1_000_000:.3f}",
                "alpamayo_minade_m": f"{float(active['min_ade_m']):.6f}",
                "alpamayo_selected_ade_m": f"{float(active.get('selected_ade_m', active['min_ade_m'])):.6f}",
                "alpamayo_num_samples": int(active.get("num_traj_samples", 1)),
                "alpamayo_selected_sample_index": int(active.get("selected_sample_index", 0)),
                "alpamayo_trajectory_spread_m": f"{float(active.get('trajectory_spread_m', 0.0)):.6f}",
                "alpamayo_coc": selected_coc(active),
                "visionpilot_speed_mps": telemetry.get("ego_speed_ms", "") if telemetry else "",
                "fused_planner_cte_m": telemetry.get("cte_m", "") if telemetry else "",
                "fused_planner_yaw_rad": telemetry.get("yaw_rad", "") if telemetry else "",
                "fused_planner_curvature": telemetry.get("curvature", "") if telemetry else "",
                "visionpilot_cte_m": telemetry.get("cte_m", "") if telemetry else "",
                "visionpilot_pre_fusion_cte_m": telemetry.get("vp_cte_m", "") if telemetry else "",
                "visionpilot_pre_fusion_yaw_rad": telemetry.get("vp_yaw_rad", "") if telemetry else "",
                "visionpilot_pre_fusion_curvature": telemetry.get("vp_curvature", "") if telemetry else "",
                "visionpilot_raw_cte_m": telemetry.get("raw_cte_m", "") if telemetry else "",
                "visionpilot_lane_departure_from_cte": departure,
                "visionpilot_path_valid": telemetry.get("path_valid", "") if telemetry else "",
                "visionpilot_path_inliers": telemetry.get("path_inliers", "") if telemetry else "",
                "visionpilot_path_points": telemetry.get("path_points", "") if telemetry else "",
                "visionpilot_cipo_distance_m": telemetry.get("cipo_distance_m", "") if telemetry else "",
                "visionpilot_steering_rad": telemetry.get("steering_rad", "") if telemetry else "",
                "visionpilot_acceleration_mps2": telemetry.get("acceleration_ms2", "") if telemetry else "",
                "visionpilot_latency_ms": telemetry.get("parallel_wall_ms", "") if telemetry else "",
                "native_fusion_alpamayo_valid": telemetry.get("alpamayo_valid", "") if telemetry else "",
                "native_fusion_alpamayo_weight": telemetry.get("alpamayo_weight", "") if telemetry else "",
                "native_fusion_alpamayo_cte_weight": telemetry.get("alpamayo_cte_weight", "") if telemetry else "",
                "native_fusion_alpamayo_yaw_weight": telemetry.get("alpamayo_yaw_weight", "") if telemetry else "",
                "native_fusion_alpamayo_curvature_weight": telemetry.get("alpamayo_curvature_weight", "") if telemetry else "",
                "native_fusion_mode": telemetry.get("fusion_mode", "") if telemetry else "",
                "native_fusion_alpamayo_cte_m": telemetry.get("alpamayo_cte_m", "") if telemetry else "",
                "native_fusion_alpamayo_yaw_rad": telemetry.get("alpamayo_yaw_rad", "") if telemetry else "",
                "native_fusion_alpamayo_curvature": telemetry.get("alpamayo_curvature", "") if telemetry else "",
                "native_fusion_alpamayo_confidence": telemetry.get("alpamayo_confidence", "") if telemetry else "",
            }
        )

    output_video = output_dir / "alpamayo_visionpilot_fusion.mp4"
    media.write_video(str(output_video), np.stack(fused_frames), fps=expected_fps)
    poster_index = min(len(fused_frames) - 1, max(0, int(round(expected_fps * 4))))
    poster_path = output_dir / "alpamayo_visionpilot_fusion_poster.jpg"
    Image.fromarray(fused_frames[poster_index]).save(poster_path, quality=95)

    merged_csv = output_dir / "fusion_telemetry.csv"
    with merged_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(merged_rows[0]))
        writer.writeheader()
        writer.writerows(merged_rows)

    metadata = {
        "title": "Alpamayo 1.5 + VisionPilot v4.1 planner-path neural fusion",
        "fusion_type": "frame-aligned learned mixture-of-experts gate inside the native C++ planner",
        "not_model_weight_fusion": True,
        "native_planning_fusion": True,
        "planner_inputs": "independently neural-gated CTE, yaw, and curvature from both backends",
        "visualization": {
            "v4_fused_planner_path": "green solid with white center",
            "v3_fixed_gate_reconstruction": "yellow dashed",
            "visionpilot_pre_fusion_reconstruction": "orange dashed",
            "alpamayo_trajectory": "blue with corridor",
            "ground_truth": "red, evaluation only",
            "path_reconstruction": "constant-curvature approximation from the exact planner CTE/yaw/curvature telemetry",
        },
        "clip_id": shared["clip_id"],
        "shared_camera": shared["camera"],
        "resolution": [CANVAS_WIDTH, CANVAS_HEIGHT],
        "fps": expected_fps,
        "frames": len(fused_frames),
        "duration_seconds": len(fused_frames) / expected_fps,
        "source_frame_ids": [int(row["source_frame_id"]) for row in merged_rows],
        "visionpilot_warmup_frames": 1,
        "visionpilot_stale_lane_warning_hud_suppression": bool(clean_frames is not None),
        "visionpilot_lane_departure_from_cte": {
            "warning_threshold_m": lane_warning_threshold_m,
            "field": "visionpilot_lane_departure_from_cte",
            "source": "derived from the native-fused planner cte_m in the CSV",
        },
        "visionpilot_cte_calibration": calibration,
        "alpamayo_windows": len(results),
        "alpamayo_num_samples_per_window": [int(result.get("num_traj_samples", 1)) for result in results],
        "alpamayo_selection": "medoid by pairwise trajectory distance; ground truth is not used for selection",
        "outputs": {
            "video": output_video.name,
            "poster": poster_path.name,
            "telemetry": merged_csv.name,
        },
    }
    metadata_path = output_dir / "fusion_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Fusion video:     {output_video}")
    print(f"Fusion poster:    {poster_path}")
    print(f"Merged telemetry: {merged_csv}")
    print(f"Frames: {len(fused_frames)}, FPS: {expected_fps}, duration: {metadata['duration_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
