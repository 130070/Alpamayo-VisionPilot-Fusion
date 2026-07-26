#!/usr/bin/env python3
"""Validate the complete shared-input Alpamayo + VisionPilot fusion environment."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


VISIONPILOT_COMMIT = "e8cc95f4ff148aa020ece297141d6ab0a85fa243"
WEIGHTS = (
    "autodrive_fp32.onnx",
    "autodrive_int8.onnx",
    "autosteer_fp32.onnx",
    "autosteer_int8.onnx",
    "autospeed_fp32.onnx",
    "autospeed_int8.onnx",
)


class Report:
    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def emit(self, status: str, label: str, detail: str) -> None:
        print(f"[{status:<4}] {label}: {detail}")
        if status == "FAIL":
            self.failures += 1
        elif status == "WARN":
            self.warnings += 1

    def passed(self, label: str, detail: str) -> None:
        self.emit("PASS", label, detail)

    def failed(self, label: str, detail: str) -> None:
        self.emit("FAIL", label, detail)

    def warning(self, label: str, detail: str) -> None:
        self.emit("WARN", label, detail)


def command(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def require_path(report: Report, label: str, path: Path, executable: bool = False) -> None:
    ok = path.is_file() and path.stat().st_size > 0
    if executable:
        ok = ok and bool(path.stat().st_mode & 0o111)
    if ok:
        report.passed(label, str(path))
    else:
        report.failed(label, f"missing or unusable: {path}")


def docker_command() -> list[str] | None:
    direct = command(["docker", "info"], timeout=20)
    if direct and direct.returncode == 0:
        return ["docker"]
    sudo = command(["sudo", "-n", "docker", "info"], timeout=20)
    if sudo and sudo.returncode == 0:
        return ["sudo", "-n", "docker"]
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.home() / "Alpamayo-VisionPilot-Fusion")
    parser.add_argument("--alpamayo-root", type=Path, default=Path.home() / "alpamayo1.5")
    parser.add_argument("--visionpilot-root", type=Path, default=Path.home() / "vision_pilot")
    args = parser.parse_args()

    project = args.project_root.expanduser().resolve()
    alpamayo = args.alpamayo_root.expanduser().resolve()
    visionpilot = args.visionpilot_root.expanduser().resolve()
    report = Report()

    print("Alpamayo + VisionPilot shared-input fusion check")
    print("=" * 55)
    for name in ("git", "nvidia-smi", "ffmpeg", "ffprobe", "docker"):
        if shutil.which(name):
            report.passed("Host command", name)
        else:
            report.failed("Host command", name)

    gpu = command([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ])
    if gpu and gpu.returncode == 0 and gpu.stdout.strip():
        report.passed("NVIDIA GPU", gpu.stdout.strip().splitlines()[0])
    else:
        report.failed("NVIDIA GPU", "nvidia-smi query failed")

    required_project_files = (
        "scripts/alpamayo_backend.py",
        "scripts/export_shared_input.py",
        "scripts/export_alpamayo_guidance.py",
        "scripts/verify_native_fusion.py",
        "scripts/run_code_fusion.py",
        "scripts/run_visionpilot_backend.sh",
        "scripts/render_fusion.py",
        "scripts/run_fusion.sh",
        "scripts/run_neural_multiscene_v4.sh",
        "scripts/train_neural_fusion.py",
        "fusion_core/__init__.py",
        "fusion_core/runner.py",
        "docker/visionpilot-cuda12.Dockerfile",
        "native/visionpilot/visionpilot-native-fusion.patch",
        "native/visionpilot/visionpilot-native-fusion-v3.patch",
        "models/neural_fusion_v4.json",
    )
    for relative in required_project_files:
        require_path(report, "Project file", project / relative)

    require_path(report, "Alpamayo Python", alpamayo / "a1_5_venv/bin/python", executable=True)
    require_path(
        report,
        "Alpamayo cache",
        alpamayo / "outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt",
    )

    head = command(["git", "-C", str(visionpilot), "rev-parse", "HEAD"])
    if head and head.returncode == 0 and head.stdout.strip() == VISIONPILOT_COMMIT:
        report.passed("VisionPilot commit", VISIONPILOT_COMMIT)
    else:
        actual = head.stdout.strip() if head else "unavailable"
        report.failed("VisionPilot commit", f"expected {VISIONPILOT_COMMIT}, got {actual}")

    weights_root = visionpilot / "VisionPilot/modules/models/weights"
    missing_weights = [name for name in WEIGHTS if not (weights_root / name).is_file()]
    if missing_weights:
        report.failed("VisionPilot weights", ", ".join(missing_weights))
    else:
        report.passed("VisionPilot weights", "all six FP32/INT8 ONNX files")

    native_source = visionpilot / "VisionPilot/app/alpamayo_guidance_fusion.cpp"
    if native_source.is_file():
        report.passed("Native fusion source", str(native_source))
    else:
        report.failed(
            "Native fusion source",
            "run scripts/setup_visionpilot_a100.sh to apply the v4 patch",
        )

    docker = docker_command()
    if docker is None:
        report.failed("Docker access", "docker and passwordless sudo docker both failed")
    else:
        report.passed("Docker access", " ".join(docker))
        image = command(
            docker
            + [
                "image",
                "inspect",
                "visionpilot:gpu",
                "--format",
                "{{index .Config.Labels \"org.opencontainers.image.version\"}}",
            ],
            timeout=30,
        )
        if image and image.returncode == 0:
            version = image.stdout.strip()
            if version.startswith("v4-neural-fusion-"):
                report.passed("VisionPilot image", f"visionpilot:gpu ({version})")
            else:
                report.failed("VisionPilot image", f"neural-fusion v4 image required, got {version}")
        else:
            report.failed("VisionPilot image", "visionpilot:gpu is missing")
        container_gpu = command(
            docker
            + [
                "run",
                "--rm",
                "--gpus",
                "all",
                "--entrypoint",
                "nvidia-smi",
                "visionpilot:gpu",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=60,
        )
        if container_gpu and container_gpu.returncode == 0:
            report.passed("Container GPU", container_gpu.stdout.strip())
        else:
            report.failed("Container GPU", "GPU is not available inside visionpilot:gpu")

    filters = command(["ffmpeg", "-hide_banner", "-filters"])
    filter_text = (filters.stdout + filters.stderr) if filters else ""
    for name in ("drawtext", "scale"):
        if name in filter_text:
            report.passed("FFmpeg filter", name)
        else:
            report.failed("FFmpeg filter", name)

    final_video = project / "outputs/final/alpamayo_visionpilot_fusion.mp4"
    if final_video.is_file():
        probe = command([
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(final_video),
        ])
        if probe and probe.returncode == 0:
            stream = json.loads(probe.stdout)["streams"][0]
            report.passed("Fusion video", json.dumps(stream, separators=(",", ":")))
        else:
            report.failed("Fusion video", "ffprobe failed")
    else:
        report.warning("Fusion video", "not generated yet; run scripts/run_fusion.sh")

    print("=" * 55)
    print(f"Summary: {report.failures} failure(s), {report.warnings} warning(s)")
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
