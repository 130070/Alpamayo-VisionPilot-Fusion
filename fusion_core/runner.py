#!/usr/bin/env python3
"""Unified runner for the Alpamayo + VisionPilot native planning-fusion pipeline.

The heavy model runtimes remain isolated because Alpamayo is a Python/PyTorch project while
VisionPilot is a C++/ONNX Runtime CUDA project. This module exports the cross-runtime guidance
contract and drives the patched VisionPilot planner from one typed execution graph.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FusionRunConfig:
    project_root: Path
    alpamayo_root: Path
    visionpilot_root: Path
    work_dir: Path
    output_dir: Path
    alpamayo_cache: Path
    clip_id: str
    start_seconds: float
    near_distance: float = 6.0
    far_distance: float = 30.0
    lane_width: float = 3.6
    lane_departure_threshold: float = 1.8
    alpamayo_max_weight: float = 0.35
    neural_fusion_model: Path | None = None
    hf_endpoint: str = "https://hf-mirror.com"

    @property
    def scripts_dir(self) -> Path:
        return self.project_root / "scripts"

    @property
    def alpamayo_python(self) -> Path:
        return self.alpamayo_root / "a1_5_venv/bin/python"

    @property
    def shared_dir(self) -> Path:
        return self.work_dir / "shared_input"

    @property
    def visionpilot_dir(self) -> Path:
        return self.work_dir / "visionpilot"

    @property
    def uncalibrated_prefix(self) -> Path:
        return self.visionpilot_dir / "uncalibrated"

    @property
    def calibrated_prefix(self) -> Path:
        return self.visionpilot_dir / "calibrated"

    @property
    def calibrated_config(self) -> Path:
        return self.visionpilot_dir / "vision_pilot_calibrated.conf"

    @property
    def calibration_report(self) -> Path:
        return self.visionpilot_dir / "cte_calibration_report.json"

    @property
    def alpamayo_guidance(self) -> Path:
        return self.shared_dir / "alpamayo_guidance.csv"

    @property
    def native_fusion_report(self) -> Path:
        return self.visionpilot_dir / "native_fusion_verification.json"


class FusionRunner:
    """Run both backends and join their estimates in VisionPilot's native C++ planner."""

    def __init__(self, config: FusionRunConfig) -> None:
        self.config = config

    def run(self) -> Path:
        self._validate()
        self.config.shared_dir.mkdir(parents=True, exist_ok=True)
        self.config.visionpilot_dir.mkdir(parents=True, exist_ok=True)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        self._export_shared_input()
        self._export_alpamayo_guidance()
        self._run_visionpilot_uncalibrated()
        self._calibrate_cte()
        self._run_visionpilot_calibrated()
        self._verify_native_fusion()
        self._render_fusion()

        final_report = self.config.output_dir / "cte_calibration_report.json"
        shutil.copy2(self.config.calibration_report, final_report)
        shutil.copy2(
            self.config.native_fusion_report,
            self.config.output_dir / self.config.native_fusion_report.name,
        )
        self._probe_final_video()
        return self.config.output_dir / "alpamayo_visionpilot_fusion.mp4"

    def _validate(self) -> None:
        for command in ("ffmpeg", "ffprobe", "docker"):
            if shutil.which(command) is None:
                raise RuntimeError(f"Required command is missing: {command}")
        if not self.config.alpamayo_python.is_file():
            raise RuntimeError(f"Alpamayo Python is missing: {self.config.alpamayo_python}")
        if not self.config.alpamayo_cache.is_file():
            raise RuntimeError(
                f"Alpamayo cache is missing: {self.config.alpamayo_cache}. "
                "Run scripts/alpamayo_backend.py or scripts/alpamayo_multiscene.py first."
            )
        base_config = self.config.visionpilot_root / "VisionPilot/config/vision_pilot.conf"
        if not base_config.is_file():
            raise RuntimeError(f"VisionPilot config is missing: {base_config}")
        if not 0.0 <= self.config.alpamayo_max_weight <= 1.0:
            raise RuntimeError("Alpamayo native-fusion max weight must be between 0 and 1")
        if self.config.neural_fusion_model is not None and not self.config.neural_fusion_model.is_file():
            raise RuntimeError(f"Neural fusion model is missing: {self.config.neural_fusion_model}")

    def _base_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["HF_ENDPOINT"] = self.config.hf_endpoint
        env["PYTHONUNBUFFERED"] = "1"
        env["VISIONPILOT_ROOT"] = str(self.config.visionpilot_root)
        return env

    def _run(self, label: str, command: list[str | Path], env: dict[str, str] | None = None) -> None:
        printable = " ".join(str(part) for part in command)
        print(f"\n[{label}] {printable}", flush=True)
        subprocess.run(
            [str(part) for part in command],
            cwd=self.config.project_root,
            env=env or self._base_env(),
            check=True,
        )

    def _export_shared_input(self) -> None:
        self._run(
            "1/7 export shared input",
            [
                self.config.alpamayo_python,
                self.config.scripts_dir / "export_shared_input.py",
                "--alpamayo-root",
                self.config.alpamayo_root,
                "--clip-id",
                self.config.clip_id,
                "--start-seconds",
                str(self.config.start_seconds),
                "--near-distance",
                str(self.config.near_distance),
                "--far-distance",
                str(self.config.far_distance),
                "--lane-width",
                str(self.config.lane_width),
                "--output-dir",
                self.config.shared_dir,
            ],
        )

    def _export_alpamayo_guidance(self) -> None:
        self._run(
            "2/7 export Alpamayo native guidance",
            [
                self.config.alpamayo_python,
                self.config.scripts_dir / "export_alpamayo_guidance.py",
                "--cache",
                self.config.alpamayo_cache,
                "--shared-metadata",
                self.config.shared_dir / "shared_input_metadata.json",
                "--output",
                self.config.alpamayo_guidance,
            ],
        )

    def _run_visionpilot_uncalibrated(self) -> None:
        self._run(
            "3/7 run VisionPilot calibration pass",
            [
                self.config.scripts_dir / "run_visionpilot_backend.sh",
                "--dataset",
                self.config.shared_dir,
                "--output-prefix",
                self.config.uncalibrated_prefix,
            ],
        )

    def _calibrate_cte(self) -> None:
        self._run(
            "4/7 calibrate VisionPilot CTE",
            [
                self.config.alpamayo_python,
                self.config.scripts_dir / "calibrate_visionpilot_cte.py",
                "--csv",
                Path(f"{self.config.uncalibrated_prefix}.csv"),
                "--base-config",
                self.config.visionpilot_root / "VisionPilot/config/vision_pilot.conf",
                "--output-config",
                self.config.calibrated_config,
                "--report",
                self.config.calibration_report,
                "--warning-threshold",
                str(self.config.lane_departure_threshold),
            ],
        )

    def _run_visionpilot_calibrated(self) -> None:
        command: list[str | Path] = [
            self.config.scripts_dir / "run_visionpilot_backend.sh",
            "--dataset",
            self.config.shared_dir,
            "--output-prefix",
            self.config.calibrated_prefix,
            "--config",
            self.config.calibrated_config,
            "--alpamayo-guidance",
            self.config.alpamayo_guidance,
            "--alpamayo-max-weight",
            str(self.config.alpamayo_max_weight),
        ]
        if self.config.neural_fusion_model is not None:
            command.extend(["--neural-fusion-model", self.config.neural_fusion_model])
        self._run(
            "5/7 run native planning fusion",
            command,
        )

    def _verify_native_fusion(self) -> None:
        self._run(
            "6/7 verify native fusion equations",
            [
                self.config.alpamayo_python,
                self.config.scripts_dir / "verify_native_fusion.py",
                "--csv",
                Path(f"{self.config.calibrated_prefix}.csv"),
                "--report",
                self.config.native_fusion_report,
                *(
                    ["--neural-model", self.config.neural_fusion_model]
                    if self.config.neural_fusion_model is not None
                    else []
                ),
            ],
        )

    def _render_fusion(self) -> None:
        self._run(
            "7/7 render fused output",
            [
                self.config.alpamayo_python,
                self.config.scripts_dir / "render_fusion.py",
                "--alpamayo-root",
                self.config.alpamayo_root,
                "--cache",
                self.config.alpamayo_cache,
                "--shared-metadata",
                self.config.shared_dir / "shared_input_metadata.json",
                "--visionpilot-video",
                Path(f"{self.config.calibrated_prefix}.mp4"),
                "--visionpilot-csv",
                Path(f"{self.config.calibrated_prefix}.csv"),
                "--clean-video",
                self.config.shared_dir / "input.mp4",
                "--calibration-report",
                self.config.calibration_report,
                "--lane-departure-threshold",
                str(self.config.lane_departure_threshold),
                "--output-dir",
                self.config.output_dir,
            ],
        )

    def _probe_final_video(self) -> None:
        video = self.config.output_dir / "alpamayo_visionpilot_fusion.mp4"
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,r_frame_rate,nb_frames,duration",
                "-of",
                "json",
                str(video),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print(json.dumps(json.loads(result.stdout), indent=2), flush=True)
        print(f"Fusion complete: {video}", flush=True)
