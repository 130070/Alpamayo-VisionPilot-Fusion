# Alpamayo + VisionPilot Shared-Input Fusion v1.1

This project runs NVIDIA Alpamayo 1.5 and Autoware Foundation VisionPilot on the same
PhysicalAI-AV front-camera frames, aligns both backends to one vehicle coordinate system and one
timeline, and renders their outputs into a single video.

[![Alpamayo and VisionPilot functional fusion](assets/images/alpamayo_visionpilot_fusion_poster.jpg)](assets/videos/alpamayo_visionpilot_fusion.mp4)

[Download the verified fusion video](assets/videos/alpamayo_visionpilot_fusion.mp4) | [Merged frame telemetry](assets/telemetry/fusion_telemetry.csv) | [Exact reproduction guide](docs/REPRODUCTION.md)

## What Is Fused

Every frame in the video comes from one `camera_front_wide_120fov` stream in the NVIDIA
PhysicalAI Autonomous Vehicles dataset. It is not a side-by-side edit of unrelated demos.

| System | Output used in the common frame |
|---|---|
| Alpamayo 1.5 | Four predicted future ego trajectories, online medoid selection, derived driving corridor, ground-truth trajectory for evaluation, Chain-of-Causation text, selected ADE, and best-of-4 minADE |
| VisionPilot | AutoDrive path, AutoSteer lane geometry and calibrated lane-departure state, AutoSpeed detections, CIPO vehicle/distance, steering, acceleration, and inference latency |
| Fusion layer | Shared video extraction, real ego-speed sampling, camera-derived homography, frame-ID synchronization, coordinate projection, overlay composition, and merged CSV telemetry |

This is **functional inference fusion**, not neural-weight fusion. The two pretrained backends stay
in their supported runtimes, but they consume the same camera frames and their outputs are combined
in the same geometric and temporal reference frame.

## Verified Result

| Property | Value |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB |
| Host driver | `535.183.01` |
| Shared source | PhysicalAI-AV clip `030c760c-ae38-49aa-9ad8-f5650a545d26` |
| Shared camera | `camera_front_wide_120fov` |
| Segment | `5.1 s` to `15.1 s` |
| Final video | H.264, `1280x720`, `5 FPS`, `10.0 s`, `50` frames |
| VisionPilot provider | ONNX Runtime CUDA (`provider=cuda`) |
| Alpamayo attention | PyTorch SDPA |
| Alpamayo samples | `4` per window; selected by medoid without ground truth |
| VisionPilot CTE calibration | Two-pass median zero-point calibration (`-0.798801 m` for this clip) |
| Left-lane warning rate | `69.4%` before calibration, `0.0%` after calibration |
| Mean measured ego speed | `7.371 m/s` |

## Versions

- `v1.0.0` preserves the original one-sample fusion result and video.
- `v1.1.0` adds four-sample Alpamayo inference with ground-truth-free medoid selection and an
  automatic two-pass VisionPilot CTE calibration. The calibration fixes the persistent false
  `Left Lane Departure` overlay on the verified clip.

## How The Pipeline Works

```mermaid
flowchart LR
    A["PhysicalAI-AV clip"] --> B["Front-wide frames"]
    A --> C["Ego-motion poses"]
    A --> D["Camera calibration"]
    B --> E["Alpamayo 1.5"]
    B --> F["VisionPilot CUDA"]
    C --> G["Per-frame speed"]
    D --> H["Image-to-road homography"]
    G --> F
    H --> F
    E --> I["4 trajectories + medoid + CoC"]
    F --> M["Raw CTE calibration pass"]
    M --> N["Median CTE zero-point"]
    N --> J["Calibrated path + objects + controls"]
    I --> K["Frame-ID and geometry alignment"]
    J --> K
    K --> L["One fusion MP4 + merged CSV"]
```

The homography is generated from the dataset camera model. Four vehicle-frame road points at
`6 m` and `30 m` are projected into the resized front camera, then solved as an image-to-road
transform. No OpenLane calibration file and no manually guessed image points are reused.

## Quick Start On An Existing A100 Installation

This command path assumes the official Alpamayo checkout already has a completed sliding-window
cache and `visionpilot:gpu` is already built:

```bash
cd "$HOME"
git clone https://github.com/130070/Alpamayo-VisionPilot-Fusion.git
cd Alpamayo-VisionPilot-Fusion

chmod +x scripts/*.sh
cd "$HOME/alpamayo1.5"
python "$HOME/Alpamayo-VisionPilot-Fusion/scripts/alpamayo_backend.py"
cd "$HOME/Alpamayo-VisionPilot-Fusion"
python3 scripts/check_environment.py
HF_ENDPOINT=https://hf-mirror.com scripts/run_fusion.sh
```

The final files are written to:

```text
outputs/final/
|-- alpamayo_visionpilot_fusion.mp4
|-- alpamayo_visionpilot_fusion_poster.jpg
|-- fusion_metadata.json
|-- cte_calibration_report.json
`-- fusion_telemetry.csv
```

For a clean server, follow [docs/REPRODUCTION.md](docs/REPRODUCTION.md). It covers the official
clone, Python environment, Hugging Face authorization, Alpamayo inference, CUDA 12 VisionPilot
build, the shared-input fusion run, verification, and Windows download commands.

## Repository Layout

```text
.
|-- assets
|   |-- images
|   |   |-- alpamayo_visionpilot_fusion_poster.jpg
|   |   `-- calibration_preview.jpg
|   |-- metadata
|   |   |-- cte_calibration_report.json
|   |   |-- fusion_metadata.json
|   |   `-- shared_input_metadata.json
|   |-- telemetry
|   |   `-- fusion_telemetry.csv
|   `-- videos
|       `-- alpamayo_visionpilot_fusion.mp4
|-- docker
|   `-- visionpilot-cuda12.Dockerfile
|-- docs
|   |-- ARCHITECTURE.md
|   `-- REPRODUCTION.md
`-- scripts
    |-- alpamayo_backend.py
    |-- calibrate_visionpilot_cte.py
    |-- check_environment.py
    |-- export_shared_input.py
    |-- render_fusion.py
    |-- run_fusion.sh
    |-- run_visionpilot_backend.sh
    `-- setup_visionpilot_a100.sh
```

## Important Runtime Detail

VisionPilot writes the intermediate annotated MP4 with a `30 FPS` container rate even when the
shared source contains 50 frames sampled at `5 FPS`. It also needs one frame to warm its two-frame
buffer, so CSV inference rows begin at model `frame_id=2`. The fusion renderer maps output index 0
to the explicit warm-up frame, maps the 49 CSV rows to source indices 1 through 49, restores the
PhysicalAI-AV 5 FPS timeline, and writes the final 50-frame video as 10 seconds at 5 FPS.

VisionPilot first runs without a CTE offset. The pipeline takes the median raw CTE from the first
10 valid path estimates, writes a temporary calibrated configuration under `outputs/work`, and
runs VisionPilot again. This removes a camera/model zero-point bias without modifying the upstream
VisionPilot checkout. Recalibration is mandatory for a different camera or mounting geometry.

## Limitations

- The demonstration uses one dataset clip and one camera stream; it is not a benchmark.
- The blue corridor is derived from Alpamayo's predicted center trajectory, not a lane-segmentation output.
- Ground truth is drawn only for qualitative evaluation and is not passed into either model or used
  to select the displayed trajectory.
- The medoid is a ground-truth-free stability heuristic. It can have a higher ADE than the best of
  four candidates, which is reported separately instead of being selected retrospectively.
- VisionPilot's homography assumes a locally planar road surface.
- Model weights and gated dataset files are not included in this repository.
- The fused controls are advisory research outputs and must not control a real vehicle.

## Upstream Projects And Data

- [NVIDIA Alpamayo 1.5](https://github.com/NVlabs/alpamayo1.5)
- [Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B)
- [NVIDIA PhysicalAI Autonomous Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
- [Autoware Foundation VisionPilot](https://github.com/autowarefoundation/vision_pilot)
- [Verified VisionPilot reproduction used here](https://github.com/130070/vision_pilot)

All upstream licenses, model terms, dataset access conditions, and attribution requirements remain
applicable. This repository contains orchestration, calibration, synchronization, visualization,
and generated demonstration artifacts; it does not redistribute model weights or source datasets.
