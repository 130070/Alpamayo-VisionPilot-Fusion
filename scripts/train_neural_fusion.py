#!/usr/bin/env python3
"""Train a small mixture-of-experts gate over Alpamayo and VisionPilot predictions."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


FEATURE_NAMES = [
    "visionpilot_cte_m",
    "visionpilot_yaw_rad",
    "visionpilot_curvature",
    "alpamayo_cte_m",
    "alpamayo_yaw_rad",
    "alpamayo_curvature",
    "alpamayo_confidence",
    "log1p_trajectory_spread_m",
    "visionpilot_path_confidence",
    "ego_speed_mps",
    "prediction_age_s",
    "curvature_disagreement",
]
COMPONENTS = ("cte_m", "yaw_rad", "curvature")
COMPONENT_SCALES = np.array([1.0, 0.25, 0.05], dtype=np.float32)


@dataclass(frozen=True)
class SceneSpec:
    name: str
    cache: Path
    metadata: Path
    visionpilot_csv: Path


def parse_scene(value: str) -> SceneSpec:
    parts = value.split("=", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("scene must be NAME=CACHE,METADATA,VISIONPILOT_CSV")
    paths = parts[1].split(",")
    if len(paths) != 3:
        raise argparse.ArgumentTypeError("scene must contain exactly three comma-separated paths")
    return SceneSpec(parts[0], *(Path(path).expanduser().resolve() for path in paths))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", action="append", type=parse_scene, required=True)
    parser.add_argument("--holdout", help="Leave one complete scene out of training.")
    parser.add_argument(
        "--validation-window-index",
        type=int,
        help="Leave this Alpamayo prediction-window index out in every scene.",
    )
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--output-dataset", type=Path)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--max-alpamayo-weight", type=float, default=0.85)
    parser.add_argument("--epochs", type=int, default=2500)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def load_guidance_module():
    path = Path(__file__).resolve().with_name("export_alpamayo_guidance.py")
    spec = importlib.util.spec_from_file_location("export_alpamayo_guidance", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load guidance helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vp_value(row: dict[str, str], native_name: str, legacy_name: str) -> float:
    value = row.get(native_name, "") or row.get(legacy_name, "")
    return float(value)


def scene_records(scene: SceneSpec, guidance_module) -> list[dict]:
    for path in (scene.cache, scene.metadata, scene.visionpilot_csv):
        if not path.is_file():
            raise RuntimeError(f"Missing {scene.name} input: {path}")
    cache = torch.load(scene.cache, map_location="cpu", weights_only=False)
    metadata = json.loads(scene.metadata.read_text(encoding="utf-8"))
    if cache.get("clip_id") != metadata.get("clip_id"):
        raise RuntimeError(f"Clip mismatch for scene {scene.name}")
    results = sorted(cache["results"], key=lambda item: int(item["t0_us"]))
    window_indices = {int(item["t0_us"]): index for index, item in enumerate(results)}
    with scene.visionpilot_csv.open(newline="", encoding="utf-8") as handle:
        vision_rows = list(csv.DictReader(handle))
    timestamps = [int(value) for value in metadata["requested_timestamps_us"]]
    if len(vision_rows) != len(timestamps) - 1:
        raise RuntimeError(
            f"Expected one VisionPilot warm-up frame in {scene.name}; "
            f"timestamps={len(timestamps)}, rows={len(vision_rows)}"
        )

    records = []
    for source_frame_id, (timestamp_us, vp) in enumerate(zip(timestamps[1:], vision_rows), start=1):
        active = max(
            (item for item in results if int(item["t0_us"]) <= timestamp_us),
            key=lambda item: int(item["t0_us"]),
            default=results[0],
        )
        selected_index = int(active.get("selected_sample_index", 0))
        age_seconds = (timestamp_us - int(active["t0_us"])) / 1_000_000.0
        spread = float(active.get("trajectory_spread_m", 0.0))
        pred_points = active["pred_xyz"][0, 0, selected_index].numpy()
        gt_points = active["gt_xyz"][0, 0].numpy()
        pred = guidance_module.fit_guidance(
            guidance_module.prediction_to_current_frame(pred_points, age_seconds),
            spread,
            age_seconds,
        )
        target = guidance_module.fit_guidance(
            guidance_module.prediction_to_current_frame(gt_points, age_seconds),
            0.0,
            age_seconds,
        )
        if not pred["valid"] or not target["valid"]:
            continue

        vp_components = np.array(
            [
                vp_value(vp, "vp_cte_m", "cte_m"),
                vp_value(vp, "vp_yaw_rad", "yaw_rad"),
                vp_value(vp, "vp_curvature", "curvature"),
            ],
            dtype=np.float32,
        )
        alp_components = np.array([pred[name] for name in COMPONENTS], dtype=np.float32)
        gt_components = np.array([target[name] for name in COMPONENTS], dtype=np.float32)
        vp_confidence = (
            min(1.0, max(0.0, float(vp.get("path_inliers", 0))) / 30.0)
            if vp.get("path_valid") == "1"
            else 0.0
        )
        speed = float(vp.get("ego_speed_ms", 0.0) or 0.0)
        features = np.array(
            [
                *vp_components,
                *alp_components,
                pred["confidence"],
                math.log1p(max(0.0, spread)),
                vp_confidence,
                speed,
                max(0.0, age_seconds),
                abs(float(vp_components[2] - alp_components[2])),
            ],
            dtype=np.float32,
        )
        records.append(
            {
                "scene": scene.name,
                "source_frame_id": source_frame_id,
                "timestamp_us": timestamp_us,
                "prediction_window_index": window_indices[int(active["t0_us"])],
                "features": features,
                "visionpilot": vp_components,
                "alpamayo": alp_components,
                "target": gt_components,
            }
        )
    return records


class NeuralGate(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, max_weight: float) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.output = nn.Linear(hidden_size, len(COMPONENTS))
        self.max_weight = max_weight

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.hidden(features))
        return self.max_weight * torch.sigmoid(self.output(hidden))


def stack(records: list[dict], key: str) -> torch.Tensor:
    return torch.tensor(np.stack([record[key] for record in records]), dtype=torch.float32)


def metrics(records: list[dict], gates: np.ndarray) -> dict:
    vp = np.stack([record["visionpilot"] for record in records])
    alp = np.stack([record["alpamayo"] for record in records])
    target = np.stack([record["target"] for record in records])
    fixed = 0.35 * alp + 0.65 * vp
    learned = gates * alp + (1.0 - gates) * vp

    def errors(values: np.ndarray) -> dict:
        absolute = np.abs(values - target)
        normalized_rmse = float(np.sqrt(np.mean(np.square((values - target) / COMPONENT_SCALES))))
        return {
            "normalized_rmse": normalized_rmse,
            **{
                f"{component}_mae": float(np.mean(absolute[:, index]))
                for index, component in enumerate(COMPONENTS)
            },
        }

    return {
        "samples": len(records),
        "visionpilot_only": errors(vp),
        "alpamayo_only": errors(alp),
        "fixed_v3_weight_0_35": errors(fixed),
        "learned_v4": errors(learned),
        "learned_weight": {
            component: {
                "min": float(gates[:, index].min()),
                "mean": float(gates[:, index].mean()),
                "max": float(gates[:, index].max()),
            }
            for index, component in enumerate(COMPONENTS)
        },
    }


def main() -> int:
    args = parse_args()
    if (args.holdout is None) == (args.validation_window_index is None):
        raise RuntimeError("Select exactly one of --holdout or --validation-window-index")
    if args.holdout is not None and args.holdout not in {scene.name for scene in args.scene}:
        raise RuntimeError(f"Holdout scene is not present: {args.holdout}")
    if not 0.0 < args.max_alpamayo_weight <= 1.0:
        raise RuntimeError("--max-alpamayo-weight must be in (0, 1]")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    guidance_module = load_guidance_module()
    records = [record for scene in args.scene for record in scene_records(scene, guidance_module)]
    if args.holdout is not None:
        split_method = "leave-one-scene-out supervised mixture-of-experts gating"
        train = [record for record in records if record["scene"] != args.holdout]
        holdout = [record for record in records if record["scene"] == args.holdout]
        validation_label = args.holdout
    else:
        split_method = "grouped prediction-window holdout across all scenes"
        train = [
            record
            for record in records
            if record["prediction_window_index"] != args.validation_window_index
        ]
        holdout = [
            record
            for record in records
            if record["prediction_window_index"] == args.validation_window_index
        ]
        validation_label = f"prediction_window_{args.validation_window_index}"
    if not train or not holdout:
        raise RuntimeError("Training and holdout sets must both contain valid records")

    feature_train = stack(train, "features")
    mean = feature_train.mean(dim=0)
    std = feature_train.std(dim=0).clamp_min(1e-5)
    normalized_train = (feature_train - mean) / std
    vp_train = stack(train, "visionpilot")
    alp_train = stack(train, "alpamayo")
    target_train = stack(train, "target")
    denominator = alp_train - vp_train
    oracle = torch.where(
        denominator.abs() > 1e-5,
        (target_train - vp_train) / denominator,
        torch.zeros_like(denominator),
    ).clamp(0.0, args.max_alpamayo_weight)

    model = NeuralGate(len(FEATURE_NAMES), args.hidden_size, args.max_alpamayo_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        gate = model(normalized_train)
        fused = gate * alp_train + (1.0 - gate) * vp_train
        path_loss = torch.mean(torch.square((fused - target_train) / torch.tensor(COMPONENT_SCALES)))
        gate_loss = torch.mean(torch.square(gate - oracle))
        conservative = 0.002 * torch.mean(torch.square(gate))
        loss = path_loss + 0.15 * gate_loss + conservative
        loss.backward()
        optimizer.step()
        if epoch in (0, args.epochs - 1) or (epoch + 1) % 500 == 0:
            print(f"epoch={epoch + 1} loss={loss.item():.7f} path={path_loss.item():.7f}")

    model.eval()

    def infer(subset: list[dict]) -> np.ndarray:
        with torch.no_grad():
            normalized = (stack(subset, "features") - mean) / std
            return model(normalized).cpu().numpy()

    train_gates = infer(train)
    holdout_gates = infer(holdout)
    report = {
        "version": 1,
        "method": split_method,
        "ground_truth_used_during_runtime": False,
        "seed": args.seed,
        "training_scenes": sorted({record["scene"] for record in train}),
        "validation_group": validation_label,
        "train": metrics(train, train_gates),
        "holdout": metrics(holdout, holdout_gates),
    }

    learned_error = report["holdout"]["learned_v4"]["normalized_rmse"]
    fixed_error = report["holdout"]["fixed_v3_weight_0_35"]["normalized_rmse"]
    vp_error = report["holdout"]["visionpilot_only"]["normalized_rmse"]
    if learned_error >= min(fixed_error, vp_error):
        raise RuntimeError(
            "Learned fusion did not beat both the v3 fixed gate and VisionPilot on holdout: "
            f"learned={learned_error:.6f}, fixed={fixed_error:.6f}, vp={vp_error:.6f}"
        )

    model_json = {
        "format": "alpamayo-visionpilot-neural-gate-v1",
        "architecture": f"{len(FEATURE_NAMES)}-{args.hidden_size}-3 tanh-sigmoid",
        "feature_names": FEATURE_NAMES,
        "component_names": list(COMPONENTS),
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "hidden_weight": model.hidden.weight.detach().tolist(),
        "hidden_bias": model.hidden.bias.detach().tolist(),
        "output_weight": model.output.weight.detach().tolist(),
        "output_bias": model.output.bias.detach().tolist(),
        "max_alpamayo_weight": args.max_alpamayo_weight,
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "training_scenes": report["training_scenes"],
            "validation_group": validation_label,
            "holdout_metrics": report["holdout"],
        },
    }
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.output_model.write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.output_dataset:
        args.output_dataset.parent.mkdir(parents=True, exist_ok=True)
        fields = ["scene", "source_frame_id", "prediction_window_index", *FEATURE_NAMES]
        fields += [f"visionpilot_{name}" for name in COMPONENTS]
        fields += [f"alpamayo_{name}" for name in COMPONENTS]
        fields += [f"target_{name}" for name in COMPONENTS]
        with args.output_dataset.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in records:
                row = {
                    "scene": record["scene"],
                    "source_frame_id": record["source_frame_id"],
                    "prediction_window_index": record["prediction_window_index"],
                }
                row.update(dict(zip(FEATURE_NAMES, record["features"])))
                for prefix, key in (("visionpilot", "visionpilot"), ("alpamayo", "alpamayo"), ("target", "target")):
                    row.update({f"{prefix}_{name}": record[key][index] for index, name in enumerate(COMPONENTS)})
                writer.writerow(row)

    print(json.dumps(report["holdout"], indent=2))
    print(f"Neural fusion model: {args.output_model.resolve()}")
    print(f"Training report: {args.output_report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
