# Fusion Architecture

## Goal

The project combines two autonomous-driving inference systems on one camera stream and joins their
outputs before control planning. It deliberately avoids claiming that the neural weights were
merged or jointly retrained.

Since `v3.0.0`, the project patches the pinned VisionPilot C++ application with an
`AlpamayoGuidanceFusion` module. In `v4.0.0`, that module also evaluates a learned mixture-of-experts
gate. `fusion_core` owns the shared-input contract and backend execution; Alpamayo and VisionPilot
intermediate estimates enter the gate before `Planner::compute_plan`. Steering and acceleration
are calculated once from the fused lateral state. Rendering happens afterward.

`v4.1.0` does not change that inference boundary. It adds a visual audit layer that reconstructs
and compares the lateral states used by v4.1, v3 and pre-fusion VisionPilot on the camera image.

The runtime boundary remains intentional: Alpamayo stays in Python/PyTorch and VisionPilot stays in
C++/ONNX Runtime CUDA. The cross-runtime contract is a strict frame-indexed CSV generated from the
selected Alpamayo trajectory. It does not use ground-truth future trajectory or dataset egomotion.
This is learned feature-level and planning-level inference fusion, not parameter concatenation or
a jointly trained end-to-end foundation model.

```text
scripts/run_code_fusion.py
`-- fusion_core.FusionRunner
    |-- Shared input export from PhysicalAI-AV
    |-- Ground-truth-free Alpamayo per-frame guidance export
    |-- VisionPilot uncalibrated CUDA backend pass
    |-- VisionPilot CTE calibration
    |-- VisionPilot native C++ neural-gate planning pass
    |-- Per-frame gate-forward and fusion-equation verification
    `-- Fusion renderer and merged telemetry writer
```

## Native Planning Boundary

For each source frame, the guidance exporter advances along Alpamayo's own 10 Hz predicted path,
translates and rotates the remaining points into the predicted current ego frame, fits
`y = a*x^2 + b*x + c`, and derives CTE, yaw, and curvature. Confidence is based on valid path
support, remaining horizon, candidate-trajectory agreement, and prediction age.

VisionPilot derives the same three physical quantities from AutoSteer and AutoDrive. In v4, the C++
module standardizes twelve features with the training-set statistics stored in the model JSON,
evaluates 16 tanh hidden units and produces three sigmoid gates. The gates independently blend CTE,
yaw and curvature. If the VisionPilot path is invalid, valid Alpamayo guidance carries the planning
input with weights of one. Without a model file, the v3 confidence ratio and `0.35` cap remain
available for exact backward reproduction.

Before rendering, the runner independently recomputes the neural forward pass and all three
weighted equations from the CSV.
It refuses to produce a final result unless every valid guidance row has positive weight, at least
one planner input changed, all controls are finite, and CTE, yaw, and curvature match the native
fusion equation within the documented tolerance.

## Learned Gate Contract

The runtime feature vector is ordered and versioned:

1. VisionPilot CTE, yaw and curvature.
2. Alpamayo CTE, yaw and curvature.
3. Alpamayo confidence and `log1p` trajectory spread.
4. VisionPilot path confidence and ego speed.
5. Alpamayo prediction age and absolute curvature disagreement.

The model is trained offline on 147 frames from three complete turning scenes. The 49-frame
baseline scene is never sampled during fitting or model selection. Ground-truth guidance provides
the supervised target only inside `train_neural_fusion.py`; the exported JSON contains no ground
truth and runtime code never opens it. The strict holdout normalized RMSE is `0.152760`, compared
with `0.333522` for v3 fixed fusion and `0.509259` for VisionPilot-only. Alpamayo-only is better at
`0.033171`; this limitation is reported rather than hidden.

The JSON tensor shapes and feature-name order are validated before C++ enables neural mode. Invalid
or incompatible models fail fast. Python verification then recomputes every C++ weight with a
maximum allowed residual of `5e-5`.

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
- A solid green, white-centered approximation of the v4.1 neural-fused Planner state.
- A dashed yellow reconstruction of the v3 fixed-gate state and a dashed orange reconstruction of
  the pre-fusion VisionPilot state.
- Three live bars for the Alpamayo CTE, yaw and curvature expert weights.

The three Planner comparison curves are generated from the exact frame-level CTE, yaw and
curvature telemetry using a documented constant-curvature approximation from 2 m to 30 m. They
make differences in the Planner input visible, but they must not be interpreted as raw polylines
emitted by either network or as a simulation of how the recorded camera would react to steering.
The v3 state is recomputed with the preserved confidence ratio and `0.35` cap. The v4.1 state and
its controls are the exact values exported by the native C++ pass. Alpamayo's blue path and the red
ground-truth evaluation path continue to use their original trajectory point sequences.

The merged CSV keeps the frame ID, active Alpamayo output, pre-fusion VisionPilot estimate,
Alpamayo native guidance, confidence, three learned weights, final fused CTE, controls, path validity,
and CTE-derived lane-departure field. The planning calculation can therefore be audited without
reading text pixels from the MP4.
