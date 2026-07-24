# Alpamayo + VisionPilot Code-Level Fusion v2.0

This project runs NVIDIA Alpamayo 1.5 and Autoware Foundation VisionPilot on the same
PhysicalAI-AV front-camera frames, aligns both backends to one vehicle coordinate system and one
timeline, and renders their outputs into a single video.

Starting with `v2.0.0`, the fusion is orchestrated by a unified Python package,
`fusion_core`, rather than by a shell-only sequence. Alpamayo and VisionPilot still keep their
native runtimes, because Alpamayo is Python/PyTorch and VisionPilot is C++/ONNX Runtime CUDA, but
their execution is now bound through one code-level fusion controller with explicit shared-input,
calibration, backend, and rendering stages.

<video src="assets/videos/alpamayo_visionpilot_fusion_v12_2x2.mp4" controls poster="assets/images/alpamayo_visionpilot_fusion_v12_2x2_poster.jpg"></video>

[Download the 2x2 multi-scene cover video](assets/videos/alpamayo_visionpilot_fusion_v12_2x2.mp4) | [Download the verified single-scene video](assets/videos/alpamayo_visionpilot_fusion.mp4) | [Merged frame telemetry](assets/telemetry/fusion_telemetry.csv) | [Exact reproduction guide](docs/REPRODUCTION.md)

If the embedded video is not rendered by your browser, open the MP4 link directly. The poster below
is extracted from the same 2x2 video.

[![Alpamayo and VisionPilot multi-scene fusion](assets/images/alpamayo_visionpilot_fusion_v12_2x2_poster.jpg)](assets/videos/alpamayo_visionpilot_fusion_v12_2x2.mp4)

## What Is Fused

Every frame in the video comes from one `camera_front_wide_120fov` stream in the NVIDIA
PhysicalAI Autonomous Vehicles dataset. It is not a side-by-side edit of unrelated demos.

| System | Output used in the common frame |
|---|---|
| Alpamayo 1.5 | Four predicted future ego trajectories, online medoid selection, derived driving corridor, ground-truth trajectory for evaluation, Chain-of-Causation text, selected ADE, and best-of-4 minADE |
| VisionPilot | AutoDrive path, AutoSteer lane geometry, calibrated CTE, CTE-derived lane-departure state, AutoSpeed detections, CIPO vehicle/distance, steering, acceleration, and inference latency |
| Fusion layer | Shared video extraction, real ego-speed sampling, camera-derived homography, frame-ID synchronization, coordinate projection, overlay composition, and merged CSV telemetry |

This is **code-level functional inference fusion**, not neural-weight fusion. The two pretrained
backends stay in their supported runtimes, but they consume the same camera frames and their
outputs are coordinated by one Python fusion controller in the same geometric and temporal
reference frame.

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
| VisionPilot CTE calibration | Two-pass CTE calibration report; bias is applied only if it strictly improves the warning fraction |
| Derived lane-departure threshold | `1.8 m`, half of a standard `3.6 m` lane, instead of the earlier overly aggressive `0.5 m` demo threshold |
| Derived lane-departure state | `0.0%` warning after the lane-aware threshold; only the VisionPilot warm-up row is blank |
| Mean measured ego speed | `7.371 m/s` |

### v2.0 Multi-Scene Cover

The current cover video combines the verified default clip with three additional turning clips:

| Panel | Clip | Navigation prompt | Derived lane-departure result |
|---|---|---|---|
| Top left | `030c760c-ae38-49aa-9ad8-f5650a545d26` | baseline shared segment | `49/49` valid rows are `none` |
| Top right | `c9c045a3-ebe9-4569-9ce3-a44068cf2e3b` | `Turn left in 18m` | `49/49` valid rows are `none` |
| Bottom left | `82f9f689-6efb-4eb3-af10-070b52eeca22` | `Turn right in 14m` | `48/48` valid rows are `none` |
| Bottom right | `b7dd3c46-ca94-4ffa-a8cf-3a13350c8aba` | `Turn left in 5m` | `47/47` valid rows are `none` |

The detailed verification summary is stored in
[`assets/metadata/fusion_v12_multiscene_summary.json`](assets/metadata/fusion_v12_multiscene_summary.json).

## Versions

- `v1.0.0` preserves the original one-sample fusion result and video.
- `v1.1.0` adds four-sample Alpamayo inference with ground-truth-free medoid selection and an
  automatic two-pass VisionPilot CTE calibration. The calibration fixes the persistent false
  `Left Lane Departure` overlay on the verified clip.
- `v1.2.0` adds the multi-scene runner, configurable shared-input clip/segment geometry,
  cache-to-clip safety checks, merged CTE telemetry fields, a lane-aware `1.8 m`
  lane-departure threshold, and the 2x2 cover video.
- `v2.0.0` moves the main execution flow into `fusion_core` and `scripts/run_code_fusion.py`.
  `scripts/run_fusion.sh` remains as a compatibility wrapper, but the actual integration logic now
  lives in Python code with typed configuration and backend stages.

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
    E --> I["Alpamayo backend adapter"]
    F --> M["VisionPilot backend adapter"]
    I --> K["fusion_core controller"]
    M --> K
    K --> N["Raw CTE calibration pass"]
    N --> O["Calibrated VisionPilot pass"]
    O --> J["Path + objects + controls"]
    J --> L["One fusion MP4 + merged CSV"]
    K --> L
```

At code level, the main control path is:

```text
scripts/run_code_fusion.py
`-- fusion_core.FusionRunner
    |-- export_shared_input.py
    |-- run_visionpilot_backend.sh       # VisionPilot C++/ONNX CUDA adapter
    |-- calibrate_visionpilot_cte.py
    |-- run_visionpilot_backend.sh       # calibrated pass
    `-- render_fusion.py                 # Alpamayo projection + merged telemetry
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

`scripts/run_fusion.sh` is now a compatibility wrapper. The code-level entry point is:

```bash
HF_ENDPOINT=https://hf-mirror.com \
"$HOME/alpamayo1.5/a1_5_venv/bin/python" scripts/run_code_fusion.py
```

By default, `scripts/run_fusion.sh` reproduces the verified baseline segment:

```text
FUSION_CLIP_ID=030c760c-ae38-49aa-9ad8-f5650a545d26
FUSION_START_SECONDS=5.1
FUSION_LANE_DEPARTURE_THRESHOLD=1.8
```

To run another PhysicalAI-AV segment, first generate a matching Alpamayo cache for that same clip,
then pass both the cache path and the shared-input settings:

```bash
FUSION_CLIP_ID=<PHYSICALAI_AV_CLIP_ID> \
FUSION_START_SECONDS=<START_SECONDS> \
FUSION_NEAR_DISTANCE=<NEAR_ROAD_POINT_METERS> \
FUSION_FAR_DISTANCE=<FAR_ROAD_POINT_METERS> \
FUSION_LANE_DEPARTURE_THRESHOLD=1.8 \
ALPAMAYO_CACHE="$HOME/alpamayo1.5/outputs/<matching-cache>.pt" \
HF_ENDPOINT=https://hf-mirror.com \
scripts/run_fusion.sh
```

For tight turning clips, increase `FUSION_NEAR_DISTANCE` if the near road calibration points fall
outside the camera image.

To generate the three additional Alpamayo turning caches in one model load, run:

```bash
cd "$HOME/alpamayo1.5"
HF_ENDPOINT=https://hf-mirror.com \
python "$HOME/Alpamayo-VisionPilot-Fusion/scripts/alpamayo_multiscene.py" \
  --output-dir "$HOME/alpamayo1.5/outputs/alpamayo_fusion_multiscene_v12"
```

Then run `scripts/run_fusion.sh` once per scene with the matching `FUSION_CLIP_ID`,
`FUSION_START_SECONDS`, and `ALPAMAYO_CACHE`. The exact commands are listed in
[docs/REPRODUCTION.md](docs/REPRODUCTION.md).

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
|   |   |-- alpamayo_visionpilot_fusion_v12_2x2_poster.jpg
|   |   `-- calibration_preview.jpg
|   |-- metadata
|   |   |-- cte_calibration_report.json
|   |   |-- fusion_v12_multiscene_summary.json
|   |   |-- fusion_metadata.json
|   |   `-- shared_input_metadata.json
|   |-- telemetry
|   |   `-- fusion_telemetry.csv
|   `-- videos
|       |-- alpamayo_visionpilot_fusion.mp4
|       `-- alpamayo_visionpilot_fusion_v12_2x2.mp4
|-- docker
|   `-- visionpilot-cuda12.Dockerfile
|-- docs
|   |-- ARCHITECTURE.md
|   `-- REPRODUCTION.md
`-- scripts
    |-- alpamayo_backend.py
    |-- calibrate_visionpilot_cte.py
    |-- alpamayo_multiscene.py
    |-- check_environment.py
    |-- export_shared_input.py
    |-- run_code_fusion.py
    |-- render_fusion.py
    |-- run_fusion.sh
    |-- run_visionpilot_backend.sh
    `-- setup_visionpilot_a100.sh
|-- fusion_core
|   |-- __init__.py
|   `-- runner.py
```

## Important Runtime Detail

VisionPilot writes the intermediate annotated MP4 with a `30 FPS` container rate even when the
shared source contains 50 frames sampled at `5 FPS`. It also needs one frame to warm its two-frame
buffer, so CSV inference rows begin at model `frame_id=2`. The fusion renderer maps output index 0
to the explicit warm-up frame, maps the 49 CSV rows to source indices 1 through 49, restores the
PhysicalAI-AV 5 FPS timeline, and writes the final 50-frame video as 10 seconds at 5 FPS.

VisionPilot first runs without a CTE offset. The pipeline estimates the median raw CTE from the
first 10 valid path estimates, applies it only when the estimated lane-warning fraction strictly
improves, writes a temporary configuration under `outputs/work`, and runs VisionPilot again. The
displayed and exported lane-departure state uses a lane-aware `1.8 m` threshold by default. This
keeps true CTE telemetry visible while avoiding the earlier false yellow lane-departure overlay
caused by treating a small `0.5 m` CTE as a full lane departure. Recalibration is mandatory for a
different camera or mounting geometry.

The renderer can also receive the clean shared-input MP4 through `--clean-video`. When the derived
CTE lane-departure state is `none`, it restores VisionPilot's fixed warning-HUD area from the clean
frame before drawing the fused overlay. This removes stale internal yellow warning graphics without
hiding real future lane-departure events.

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
