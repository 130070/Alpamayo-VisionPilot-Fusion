# Fusion Architecture

## Goal

The project combines the observable functions of two autonomous-driving inference systems on one
camera stream. It deliberately avoids claiming that two neural networks were retrained, that their
weights were merged, or that the result is a new end-to-end driving policy.

Since `v2.0.0`, the project uses a code-level fusion controller in `fusion_core`. The controller
owns the shared-input contract, invokes the Alpamayo and VisionPilot backend adapters, calibrates
VisionPilot CTE, and renders the aligned result. The integration is therefore no longer just a
shell-script sequence or a video post-processing trick.

The boundary is still intentional: Alpamayo remains in its Python/PyTorch runtime and VisionPilot
remains in its C++/ONNX Runtime CUDA runtime. Rewriting VisionPilot's C++ model stack as Python, or
retraining either network, would be a different research project. Here, the code-level fusion is
the orchestration, data contract, calibration, temporal alignment, and common rendering layer.

```text
scripts/run_code_fusion.py
`-- fusion_core.FusionRunner
    |-- Shared input export from PhysicalAI-AV
    |-- Alpamayo cache validation and trajectory projection
    |-- VisionPilot uncalibrated CUDA backend pass
    |-- VisionPilot CTE calibration
    |-- VisionPilot calibrated CUDA backend pass
    `-- Fusion renderer and merged telemetry writer
```

## Shared Input Contract

The source is a 10-second segment from PhysicalAI-AV clip
`030c760c-ae38-49aa-9ad8-f5650a545d26`:

- Camera: `camera_front_wide_120fov`
- Start: `5.1 seconds`
- Sampling rate: `5 FPS`
- Frames: `50`
- Export resolution: `1280x720`

`scripts/export_shared_input.py` creates four artifacts:

1. `input.mp4`: the clean front-camera stream.
2. `frame_speed.txt`: ego speed computed from centered differences of dataset ego-motion poses.
3. `H.yaml`: VisionPilot's image-to-road homography.
4. `shared_input_metadata.json`: timestamps, speeds, projected calibration points, and the matrix.

## Geometric Alignment

Alpamayo predicts future points in the ego vehicle frame. The official dataset supplies the front
camera model, sensor extrinsics, and time-indexed ego poses. The renderer transforms each active
prediction from its inference time into the current frame and projects it into the front image.

VisionPilot expects a homography from image pixels to planar road coordinates. The exporter defines
four road points:

```text
(6 m forward,  +1.8 m left)
(6 m forward,  -1.8 m left)
(30 m forward, +1.8 m left)
(30 m forward, -1.8 m left)
```

Those points are projected through the same PhysicalAI-AV camera model. A four-point linear solve
then produces the inverse mapping required by VisionPilot. This keeps both outputs tied to the same
vehicle coordinate convention.

## Temporal Alignment

Alpamayo generates four candidate trajectories every two seconds at dataset timestamps `5.1`,
`7.1`, `9.1`, `11.1`, and `13.1` seconds. The candidate with the lowest mean pairwise trajectory
distance is selected as the medoid. This online selection does not read ground truth. For every
rendered source frame, the newest prediction whose timestamp is not in the future becomes active.

VisionPilot needs one frame to warm its two-frame buffer. Its 50-frame intermediate video therefore
contains one unannotated warm-up frame followed by 49 inference frames; its CSV contains model
frame IDs 2 through 50. The renderer maps the warm-up frame to source index 0 and the CSV rows to
source indices 1 through 49 instead of trusting the intermediate MP4's nominal 30 FPS clock:

```text
dataset_timestamp = segment_start + source_frame_index / 5 FPS
```

The final output is therefore 50 frames at 5 FPS, or exactly 10 seconds.

## VisionPilot CTE Calibration

The exported camera geometry and VisionPilot path estimator can have a lateral zero-point offset.
The pipeline therefore runs VisionPilot twice. The first pass measures raw CTE; the median of the
first 10 valid path estimates becomes `fusion.cte_bias_m` in a generated temporary configuration.
The bias is applied only when it strictly reduces the estimated lane-warning fraction, then the
second pass uses the generated configuration for both control and the CTE used to derive the
published lane-departure state. A maximum absolute bias guard rejects implausible calibration
results. The upstream configuration is never edited, and a different camera must be calibrated
independently.

The published lane-departure field is not a raw VisionPilot classifier. It is derived from
calibrated CTE with a lane-aware threshold, `1.8 m` by default, which is half of a standard
`3.6 m` lane. Earlier development used a very sensitive `0.5 m` threshold, which was useful for
debugging but could make normal turning scenes look like false yellow lane-departure events.

For presentation consistency, the renderer optionally accepts the clean shared-input video. If the
derived CTE lane-departure state is `none`, it restores VisionPilot's fixed lane-warning HUD area
from the clean frame before drawing the fused overlay. Real `left` or `right` derived departure
states are not suppressed.

## Runtime Isolation

Alpamayo runs in the official Python 3.12 environment with PyTorch and SDPA. VisionPilot runs as a
C++ executable inside the CUDA 12 Docker image with ONNX Runtime 1.22.0 and cuDNN 9. Runtime
isolation avoids incompatible Python, CUDA, compiler, and library requirements.

The fusion renderer runs in the Alpamayo environment because it already contains NumPy, SciPy,
MediaPy, Pillow, PyTorch, and the PhysicalAI-AV camera interfaces. OpenCV is not required by the
fusion scripts.

## Rendered Layers

The final camera canvas contains:

- VisionPilot's original path, calibrated CTE, CTE-derived lane-departure state, detections, CIPO
  box/distance, and speed HUD.
- Alpamayo's projected blue medoid trajectory and translucent corridor, with the remaining
  candidates drawn as thin light-blue lines.
- The red ground-truth future trajectory, explicitly marked as evaluation-only.
- Alpamayo Chain-of-Causation text, selected ADE, and best-of-N minADE.
- VisionPilot speed, CIPO distance, steering, acceleration, and wall latency.

The merged CSV keeps the frame ID, active Alpamayo output, VisionPilot controls, calibrated CTE,
raw CTE, path validity, and the CTE-derived lane-departure field so that the video can be audited
without reading text pixels from the MP4.
