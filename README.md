# Alpamayo + VisionPilot Learned Neural Fusion v4.1

This project runs NVIDIA Alpamayo 1.5 and Autoware Foundation VisionPilot on the same
PhysicalAI-AV front-camera frames, aligns both backends to one vehicle coordinate system and one
timeline, and renders their outputs into a single video.

`v4.0.0` adds a trainable mixture-of-experts gate to the native `v3.0.0` planning integration.
Alpamayo and VisionPilot keep their original pretrained networks and supported runtimes. Their
frame-aligned intermediate estimates feed a small third network (`12 -> 16 -> 3`, tanh/sigmoid),
which independently selects the Alpamayo contribution for CTE, yaw and curvature. The three fused
values enter one VisionPilot `Planner`, which produces steering and acceleration once. This is a
code-level and learned feature-level integration, not an edit of two completed videos.

`v4.1.0` keeps that exact runtime and makes its effect inspectable in every frame. The camera view
now compares the v4.1 neural-fused Planner path, a reconstructed v3 fixed-gate path, the
pre-fusion VisionPilot estimate, and Alpamayo's selected trajectory, while a live panel displays
the three learned expert weights.

<video src="assets/videos/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4" controls poster="assets/images/alpamayo_visionpilot_neural_fusion_v4_1_2x2_poster.jpg"></video>

[Download the v4.1 four-scene cover](assets/videos/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4) | [Holdout video](assets/videos/alpamayo_visionpilot_neural_fusion_v4_1.mp4) | [Native-fusion proof](assets/metadata/native_fusion_verification_v4_1.json) | [Frame telemetry](assets/telemetry/fusion_telemetry_v4_1.csv) | [Training report](assets/metadata/neural_fusion_v4_training_report.json) | [Exact reproduction guide](docs/REPRODUCTION.md)

If the embedded video is not rendered by your browser, open the MP4 link directly. The poster below
is extracted from the same v4.1 four-scene cover video. The top-left panel is the scene held out of
gate training; the remaining panels are the three training scenes.

[![Alpamayo and VisionPilot learned neural fusion](assets/images/alpamayo_visionpilot_neural_fusion_v4_1_2x2_poster.jpg)](assets/videos/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4)

## What Is Fused

Every frame in the video comes from one `camera_front_wide_120fov` stream in the NVIDIA
PhysicalAI Autonomous Vehicles dataset. It is not a side-by-side edit of unrelated demos.

| System | Output used in the common frame |
|---|---|
| Alpamayo 1.5 | Four predicted future ego trajectories, online medoid selection, derived driving corridor, ground-truth trajectory for evaluation, Chain-of-Causation text, selected ADE, and best-of-4 minADE |
| VisionPilot | AutoDrive path, AutoSteer lane geometry, calibrated CTE, CTE-derived lane-departure state, AutoSpeed detections, CIPO vehicle/distance, steering, acceleration, and inference latency |
| Learned neural gate | Twelve aligned runtime features, a 16-unit hidden layer, three independent Alpamayo weights, C++ forward inference, and one shared Planner output |
| Presentation layer | Coordinate projection, v4.1 Planner-path comparison, live gate bars, merged CSV telemetry, and the final MP4 |

This does **not** concatenate incompatible Alpamayo and VisionPilot parameter tensors, and it is not
joint end-to-end retraining. It is a learned mixture-of-experts gate over both networks' aligned
intermediate outputs. Ground truth is used only to train and evaluate the small gate offline; the
online path reads neither ground truth nor future dataset egomotion.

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
| Gate architecture | `12 -> 16 tanh -> 3 sigmoid`; JSON weights evaluated directly in VisionPilot C++ |
| Gate training split | `147` frames from three complete turning scenes; baseline scene held out (`49` frames) |
| Holdout normalized RMSE | VisionPilot `0.509259`; Alpamayo `0.033171`; v3 fixed fusion `0.333522`; v4 learned gate `0.152760` |
| Honest holdout conclusion | v4 improves over VisionPilot-only and v3 fixed fusion, but does not beat Alpamayo-only on this holdout |
| Native fusion proof | `49/49` inference frames use positive weights and change the Planner input |
| Runtime Alpamayo weights | CTE `0.745818-0.849260`; yaw `0.849954-0.850000`; curvature `0.001316-0.840354` |
| Maximum C++/Python gate mismatch | `6.40e-6` |
| Maximum verified blend residual | CTE `6.05e-7 m`; yaw `1.05e-7 rad`; curvature `7.47e-8 1/m` |

### v4.1 Four-Scene Demo

The v4.1 cover combines the strict holdout clip with all three training clips. This is a qualitative
visualization, not an independent four-scene benchmark:

| Panel | Clip | Navigation prompt | Derived lane-departure result |
|---|---|---|---|
| Top left | `030c760c-ae38-49aa-9ad8-f5650a545d26` | baseline shared segment | `49/49` valid rows are `none` |
| Top right | `c9c045a3-ebe9-4569-9ce3-a44068cf2e3b` | `Turn left in 18m` | `49/49` valid rows are `none` |
| Bottom left | `82f9f689-6efb-4eb3-af10-070b52eeca22` | `Turn right in 14m` | `48/48` valid rows are `none` |
| Bottom right | `b7dd3c46-ca94-4ffa-a8cf-3a13350c8aba` | `Turn left in 5m` | `47/47` valid rows are `none` |

Every scene has a machine-readable proof under `assets/metadata/neural_v4_1_scenes/`. The original
v1.2, v3 and v4.0 artifacts remain in the repository and in their immutable release tags.

The displayed green, yellow and orange Planner curves are constant-curvature reconstructions for
visual comparison. Their starting CTE, yaw and curvature values come from the exact per-frame CSV,
but the curves are not additional neural-network trajectory outputs. The blue Alpamayo trajectory
and red evaluation trajectory are projected from their original point sequences.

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
- `v3.0.0` adds a reproducible patch to the pinned VisionPilot C++ source. Alpamayo's selected
  trajectory is converted into frame-level guidance and fused with VisionPilot CTE, yaw, and
  curvature before `Planner::compute_plan`. The CSV preserves both inputs, confidence, effective
  weight, and final fused control telemetry.
- `v4.0.0` trains a conservative `12-16-3` mixture-of-experts gate, runs its forward pass in the
  patched VisionPilot C++ application, exports three independently auditable blend weights, keeps
  the baseline scene completely out of training, and preserves v3 fixed confidence fusion as the
  no-model fallback.
- `v4.1.0` preserves the v4.0 model and native Planner computation, then adds visibly separated
  v4.1/v3/VisionPilot Planner-path reconstructions, live component gate bars, unclipped metrics,
  four regenerated scene videos, and focused visualization tests.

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
    I --> Q["Frame guidance + confidence + spread + age"]
    F --> M["VisionPilot C++ lane estimate"]
    Q --> N["12-16-3 learned neural gate"]
    M --> N
    N --> P["Three component-wise fused estimates"]
    P --> J["One VisionPilot Planner"]
    J --> L["One fusion MP4 + merged CSV"]
```

At code level, the main control path is:

```text
scripts/run_code_fusion.py
`-- fusion_core.FusionRunner
    |-- export_shared_input.py
    |-- export_alpamayo_guidance.py     # no ground-truth future pose
    |-- run_visionpilot_backend.sh       # VisionPilot C++/ONNX CUDA adapter
    |-- calibrate_visionpilot_cte.py
    |-- run_visionpilot_backend.sh       # native C++ planning-fusion pass
    |-- verify_native_fusion.py          # fail unless frame equations prove fusion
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
scripts/setup_visionpilot_a100.sh
python3 scripts/check_environment.py
HF_ENDPOINT=https://hf-mirror.com scripts/run_fusion.sh
```

`scripts/run_fusion.sh` is now a compatibility wrapper. The code-level entry point is:

```bash
HF_ENDPOINT=https://hf-mirror.com \
"$HOME/alpamayo1.5/a1_5_venv/bin/python" scripts/run_code_fusion.py
```

`setup_visionpilot_a100.sh` safely removes either the historical v3 patch or the current v4 patch,
applies the v4 patch and builds the CUDA 12 image. The default model caps each learned Alpamayo
contribution at `0.85`. When no neural model is supplied, the preserved v3 confidence gate uses the
`0.35` cap; use `scripts/run_code_fusion.py --no-neural-fusion` to select it explicitly.

To reproduce the v4.1 four-scene cover after the verified baseline and v4 native scene outputs
exist:

```bash
HF_ENDPOINT=https://hf-mirror.com scripts/render_neural_multiscene_v4_1.sh
```

This script reruns native-fusion verification for all four panels before rendering. It reuses the
already verified v4 C++ outputs, because v4.1 changes presentation rather than model inference.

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
|   |   |-- alpamayo_visionpilot_neural_fusion_v4_1_2x2_poster.jpg
|   |   |-- alpamayo_visionpilot_neural_fusion_v4_1_poster.jpg
|   |   |-- neural_v4_1_scenes/
|   |   |-- alpamayo_visionpilot_neural_fusion_v4_2x2_poster.jpg
|   |   |-- alpamayo_visionpilot_neural_fusion_v4_poster.jpg
|   |   |-- alpamayo_visionpilot_fusion_poster.jpg
|   |   |-- alpamayo_visionpilot_native_fusion_v3_poster.jpg
|   |   |-- alpamayo_visionpilot_fusion_v12_2x2_poster.jpg
|   |   `-- calibration_preview.jpg
|   |-- metadata
|   |   |-- fusion_metadata_v4_1.json
|   |   |-- native_fusion_verification_v4_1.json
|   |   |-- neural_v4_1_scenes/
|   |   |-- neural_fusion_v4_training_report.json
|   |   |-- native_fusion_verification_v4.json
|   |   |-- cte_calibration_report.json
|   |   |-- fusion_v12_multiscene_summary.json
|   |   |-- native_fusion_verification_v3.json
|   |   |-- fusion_metadata.json
|   |   `-- shared_input_metadata.json
|   |-- telemetry
|   |   |-- fusion_telemetry_v4_1.csv
|   |   |-- fusion_telemetry_v4.csv
|   |   |-- fusion_telemetry.csv
|   |   `-- fusion_telemetry_v3.csv
|   `-- videos
|       |-- alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4
|       |-- alpamayo_visionpilot_neural_fusion_v4_1.mp4
|       |-- neural_v4_1_scenes/
|       |-- alpamayo_visionpilot_neural_fusion_v4_2x2.mp4
|       |-- alpamayo_visionpilot_neural_fusion_v4.mp4
|       |-- alpamayo_visionpilot_fusion.mp4
|       |-- alpamayo_visionpilot_native_fusion_v3.mp4
|       `-- alpamayo_visionpilot_fusion_v12_2x2.mp4
|-- docker
|   `-- visionpilot-cuda12.Dockerfile
|-- docs
|   |-- ARCHITECTURE.md
|   `-- REPRODUCTION.md
|-- fusion_core
|   |-- __init__.py
|   `-- runner.py
|-- native
|   `-- visionpilot
|       |-- visionpilot-native-fusion.patch
|       `-- visionpilot-native-fusion-v3.patch
|-- models
|   `-- neural_fusion_v4.json
|-- scripts
    |-- alpamayo_backend.py
    |-- alpamayo_multiscene.py
    |-- calibrate_visionpilot_cte.py
    |-- check_environment.py
    |-- export_alpamayo_guidance.py
    |-- export_shared_input.py
    |-- render_fusion.py
    |-- run_code_fusion.py
    |-- run_fusion.sh
    |-- run_neural_multiscene_v4.sh
    |-- render_neural_multiscene_v4_1.sh
    |-- run_visionpilot_backend.sh
    |-- setup_visionpilot_a100.sh
    `-- verify_native_fusion.py
`-- tests
    |-- test_guidance_export.py
    |-- test_native_fusion_verification.py
    `-- test_render_fusion_paths.py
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

Only the second VisionPilot pass enables native Alpamayo guidance. The first pass deliberately
measures VisionPilot alone. On the fused pass, the CSV columns `vp_cte_m`, `alpamayo_cte_m`,
`alpamayo_confidence`, `alpamayo_cte_weight`, `alpamayo_yaw_weight`, and
`alpamayo_curvature_weight` preserve the two inputs and three neural gate decisions, while
`cte_m`, `yaw_rad`, and `curvature` are the fused values used by the shared planner; steering and
acceleration are computed once from that state.

The renderer can also receive the clean shared-input MP4 through `--clean-video`. When the derived
CTE lane-departure state is `none`, it restores VisionPilot's fixed warning-HUD area from the clean
frame before drawing the fused overlay. This removes stale internal yellow warning graphics without
hiding real future lane-departure events.

## Limitations

- The demonstration uses four clips from one dataset and one camera stream. Only one complete scene
  is held out, so the reported experiment is evidence for this prototype, not a general benchmark.
- The v4 gate beats v3 fixed fusion and VisionPilot-only on the held-out scene, but Alpamayo-only
  has lower normalized RMSE there. No claim is made that v4 beats both experts.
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
