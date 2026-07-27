# Complete Reproduction Guide

This guide starts with a clean Ubuntu A100 server and ends with one MP4 whose steering and
acceleration were computed from Alpamayo and VisionPilot together through the learned v4 gate at
VisionPilot's native C++ planning boundary. The v4.1 release adds a visual comparison of the
resulting Planner state without changing the v4 model or native control computation.

## 1. Required Hardware And Accounts

Use a Linux server with:

- One NVIDIA GPU with at least 30,000 MiB currently free for Alpamayo model loading.
- At least 80 GB free disk space.
- NVIDIA driver 525 or newer for the CUDA 12 VisionPilot image.
- Docker Engine and NVIDIA Container Toolkit.
- Non-interactive `docker` access, either through the Docker group or passwordless `sudo docker`.
- GitHub and Hugging Face network access, or a trusted Hugging Face mirror.

The verified machine used an A100-SXM4-80GB and driver `535.183.01`.

Log in to one Hugging Face account and accept access for:

1. [PhysicalAI Autonomous Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
2. [Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B)
3. [Cosmos-Reason2-8B](https://huggingface.co/nvidia/Cosmos-Reason2-8B)

Create a read-only Hugging Face token. Never put it in a shell script, Git URL, README, issue, or
chat transcript.

## 2. Inspect The Server

```bash
nvidia-smi
df -h "$HOME"
docker info
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

Fix Docker or NVIDIA Container Toolkit before continuing if the last two commands fail.

## 3. Clone The Three Repositories

```bash
cd "$HOME"
git clone https://github.com/NVlabs/alpamayo1.5.git
git clone https://github.com/130070/vision_pilot.git
git clone https://github.com/130070/Alpamayo-VisionPilot-Fusion.git

git -C "$HOME/alpamayo1.5" checkout f42e594aaf8b50dcd2cbb359d62e3ffc7b12fcf8
git -C "$HOME/vision_pilot" checkout --detach e8cc95f4ff148aa020ece297141d6ab0a85fa243
```

The directories must remain separate:

```text
~/alpamayo1.5/                    official Python model runtime
~/vision_pilot/                   pinned C++/ONNX runtime, patched during the v4 build
~/Alpamayo-VisionPilot-Fusion/    native patch, guidance bridge, runner, rendering, and docs
```

## 4. Build The Official Alpamayo Environment

```bash
cd "$HOME/alpamayo1.5"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv venv a1_5_venv --python 3.12
source a1_5_venv/bin/activate
uv sync --active --no-install-package flash-attn
```

The verified core versions are:

| Package | Version |
|---|---:|
| Python | `3.12.3` |
| PyTorch | `2.8.0+cu128` |
| transformers | `4.57.1` |
| physical-ai-av | `0.2.0` |
| mediapy | `1.2.4` |
| NumPy | `2.3.5` |
| Pillow | `12.0.0` |

FlashAttention is intentionally omitted. The included backend uses PyTorch SDPA.

## 5. Authenticate With Hugging Face

```bash
source "$HOME/alpamayo1.5/a1_5_venv/bin/activate"
hf auth login
hf auth whoami
```

Paste the read-only token only into the private prompt. If direct downloads are unreliable, export
the mirror for subsequent commands:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

The Hugging Face account still needs to have accepted all three gated resources.

## 6. Run The Alpamayo Sliding-Window Backend

The fusion repository includes the complete inference and camera-projection script. Run it from
the official checkout so its relative output paths are stored under `~/alpamayo1.5/outputs`:

```bash
cd "$HOME/alpamayo1.5"
source a1_5_venv/bin/activate
export PYTHONUNBUFFERED=1

python "$HOME/Alpamayo-VisionPilot-Fusion/scripts/alpamayo_backend.py" 2>&1 \
  | tee outputs/alpamayo_fusion_backend.log
```

The first run downloads approximately 22 GB of model data and runs five supported inference
windows. Each window requests four trajectories. If CUDA runs out of memory, the script retries
with two and then one trajectory; it never stops another user's GPU process. It writes an
incremental cache after every completed window:

```text
~/alpamayo1.5/outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt
```

Interrupted runs resume from that cache. The script refuses to load the model below its configured
free-GPU-memory guard.

To run several turning scenes with one Alpamayo model load, use the optional multi-scene runner:

```bash
cd "$HOME/alpamayo1.5"
source a1_5_venv/bin/activate
export PYTHONUNBUFFERED=1

python "$HOME/Alpamayo-VisionPilot-Fusion/scripts/alpamayo_multiscene.py" \
  --output-dir outputs/alpamayo_fusion_multiscene_v12 \
  2>&1 | tee outputs/alpamayo_fusion_multiscene_v12.log
```

This is useful for searching stronger Alpamayo turning examples. When you later run fusion, always
set `ALPAMAYO_CACHE`, `FUSION_CLIP_ID`, and `FUSION_START_SECONDS` so the Alpamayo cache and the
VisionPilot shared-input video refer to the same PhysicalAI-AV clip and segment.

## 7. Build The CUDA 12 VisionPilot Image

The verified VisionPilot release archive uses CUDA 13, which is not compatible with driver 535.
This project builds the same pinned VisionPilot source with official ONNX Runtime GPU 1.22.0 for
CUDA 12 and cuDNN 9:

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
chmod +x scripts/*.sh
scripts/setup_visionpilot_a100.sh
```

The setup script validates the source commit, applies
`native/visionpilot/visionpilot-native-fusion.patch`, validates all six ONNX models and the runtime
archive SHA-256, then builds and tests GPU access. It does not commit changes to the standalone
VisionPilot repository; rerunning the setup script reverses either the historical v3 patch or the
current v4 patch, verifies the pinned tree, and reapplies v4. Expected image and OCI version label:

```text
visionpilot:gpu
v4-neural-fusion-onnxruntime-1.22.0-cuda12
```

The expected ONNX Runtime archive SHA-256 is:

```text
2a19dbfa403672ec27378c3d40a68f793ac7a6327712cd0e8240a86be2b10c55
```

## 8. Check Both Backends

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
python3 scripts/check_environment.py
```

Continue only when the summary reports zero failures. One warning that the final video has not been
generated is normal before the first run.

## 9. Run The Shared-Input Fusion

The recommended entry point is the code-level Python runner:

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
"$HOME/alpamayo1.5/a1_5_venv/bin/python" scripts/run_code_fusion.py \
  2>&1 | tee outputs/fusion_run.log
```

The legacy command below is kept for convenience and calls the same Python runner internally:

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" scripts/run_fusion.sh \
  2>&1 | tee outputs/fusion_run.log
```

The default settings reproduce the verified baseline clip:

```text
FUSION_CLIP_ID=030c760c-ae38-49aa-9ad8-f5650a545d26
FUSION_START_SECONDS=5.1
FUSION_LANE_DEPARTURE_THRESHOLD=1.8
FUSION_ALPAMAYO_MAX_WEIGHT=0.35
ALPAMAYO_CACHE=$HOME/alpamayo1.5/outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt
NEURAL_FUSION_MODEL=$HOME/Alpamayo-VisionPilot-Fusion/models/neural_fusion_v4.json
```

To fuse a different clip or turning segment, generate a matching Alpamayo cache first, then run:

```bash
FUSION_CLIP_ID=<PHYSICALAI_AV_CLIP_ID> \
FUSION_START_SECONDS=<START_SECONDS> \
FUSION_NEAR_DISTANCE=<NEAR_ROAD_POINT_METERS> \
FUSION_FAR_DISTANCE=<FAR_ROAD_POINT_METERS> \
FUSION_LANE_DEPARTURE_THRESHOLD=1.8 \
FUSION_ALPAMAYO_MAX_WEIGHT=0.35 \
ALPAMAYO_CACHE="$HOME/alpamayo1.5/outputs/<matching-cache>.pt" \
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
scripts/run_fusion.sh 2>&1 | tee outputs/fusion_run.log
```

If `export_shared_input.py` reports that calibration points are outside the resized image, increase
`FUSION_NEAR_DISTANCE` or reduce `FUSION_LANE_WIDTH` for that clip. This can happen on tight
turning segments where the default `6 m` near road points are below or outside the front camera.

The script performs seven actual stages:

1. Exports 50 clean front-camera frames, measured ego speed, dataset-derived homography, and timestamps.
2. Advances along Alpamayo's selected 10 Hz predicted path and exports 50 guidance rows containing
   CTE, yaw, curvature, confidence, prediction age, and trajectory spread. This step uses neither
   ground-truth future trajectory nor dataset egomotion.
3. Runs an uncalibrated VisionPilot CUDA pass on the exact frames, without Alpamayo guidance, so
   calibration measures VisionPilot itself.
4. Estimates the CTE zero point from the median raw CTE of the first 10 valid path estimates and
   applies it only when it strictly reduces the lane-warning fraction.
5. Runs the patched VisionPilot executable with calibrated CTE, Alpamayo guidance and the v4 model.
   Native C++ evaluates the `12-16-3` gate, independently fuses both CTE/yaw/curvature estimates
   before `Planner::compute_plan`, and produces one steering and acceleration result.
6. Independently recomputes the neural forward pass and every native C++ blend equation. It refuses
   to render if guidance has zero weight, does not change a planner input, or differs from the
   exported fused state.
7. Projects the selected trajectory for presentation, merges auditable telemetry, and restores
   VisionPilot's fixed warning-HUD area from the clean shared-input frame whenever the
   derived CTE lane-departure state is `none`, so stale internal yellow warning graphics do not
   contradict the exported telemetry.

No side-by-side source videos are used inside an individual panel.

### Optional: retrain the v4 gate

The checked-in `models/neural_fusion_v4.json` is sufficient for reproduction. To retrain it, first
finish all four scene runs listed below. Then run the leave-one-scene-out command:

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
"$HOME/alpamayo1.5/a1_5_venv/bin/python" scripts/train_neural_fusion.py \
  --scene baseline="$HOME/alpamayo1.5/outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt,outputs/work/shared_input/shared_input_metadata.json,outputs/work/visionpilot/calibrated.csv" \
  --scene left_turn_18m="$HOME/alpamayo1.5/outputs/alpamayo_fusion_multiscene_v12/left_turn_18m/left_turn_18m_results.pt,outputs/multiscene/left_turn_18m/work/shared_input/shared_input_metadata.json,outputs/multiscene/left_turn_18m/work/visionpilot/calibrated.csv" \
  --scene left_turn_5m="$HOME/alpamayo1.5/outputs/alpamayo_fusion_multiscene_v12/left_turn_5m/left_turn_5m_results.pt,outputs/multiscene/left_turn_5m/work/shared_input/shared_input_metadata.json,outputs/multiscene/left_turn_5m/work/visionpilot/calibrated.csv" \
  --scene right_turn_14m="$HOME/alpamayo1.5/outputs/alpamayo_fusion_multiscene_v12/right_turn_14m/right_turn_14m_results.pt,outputs/multiscene/right_turn_14m/work/shared_input/shared_input_metadata.json,outputs/multiscene/right_turn_14m/work/visionpilot/calibrated.csv" \
  --holdout baseline \
  --output-model models/neural_fusion_v4.json \
  --output-report assets/metadata/neural_fusion_v4_training_report.json \
  --output-dataset assets/metadata/neural_fusion_v4_training_dataset.csv
```

Expected split: 147 training rows and 49 baseline holdout rows. The seed is fixed to `17`. Small
floating-point differences are possible when VisionPilot inference is regenerated. The
training script fails unless v4 beats both v3 fixed fusion and VisionPilot-only on the holdout. It
does not require or claim that v4 beats Alpamayo-only.

For the multi-scene cover, run the three extra clips after the multi-scene Alpamayo cache has
been generated:

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"

FUSION_CLIP_ID=c9c045a3-ebe9-4569-9ce3-a44068cf2e3b \
FUSION_START_SECONDS=2.0 \
FUSION_OUTPUT_DIR=outputs/multiscene/left_turn_18m/final \
FUSION_WORK_DIR=outputs/multiscene/left_turn_18m/work \
ALPAMAYO_CACHE="$HOME/alpamayo1.5/outputs/alpamayo_fusion_multiscene_v12/left_turn_18m/left_turn_18m_results.pt" \
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
scripts/run_fusion.sh

FUSION_CLIP_ID=82f9f689-6efb-4eb3-af10-070b52eeca22 \
FUSION_START_SECONDS=4.0 \
FUSION_NEAR_DISTANCE=10.0 \
FUSION_OUTPUT_DIR=outputs/multiscene/right_turn_14m/final \
FUSION_WORK_DIR=outputs/multiscene/right_turn_14m/work \
ALPAMAYO_CACHE="$HOME/alpamayo1.5/outputs/alpamayo_fusion_multiscene_v12/right_turn_14m/right_turn_14m_results.pt" \
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
scripts/run_fusion.sh

FUSION_CLIP_ID=b7dd3c46-ca94-4ffa-a8cf-3a13350c8aba \
FUSION_START_SECONDS=5.0 \
FUSION_OUTPUT_DIR=outputs/multiscene/left_turn_5m/final \
FUSION_WORK_DIR=outputs/multiscene/left_turn_5m/work \
ALPAMAYO_CACHE="$HOME/alpamayo1.5/outputs/alpamayo_fusion_multiscene_v12/left_turn_5m/left_turn_5m_results.pt" \
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
scripts/run_fusion.sh
```

After the three reusable scene inputs exist, run v4 neural inference and build the 2x2 cover:

```bash
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
scripts/run_neural_multiscene_v4.sh
```

The script audits each scene and writes the cover to
`outputs/neural_fusion_v4/multiscene/cover/alpamayo_visionpilot_neural_fusion_v4_2x2.mp4`.

To reproduce the v4.1 visualization from those verified native v4 outputs, run:

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
BASELINE_WORK=outputs/code_fusion_v40_full/work \
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
scripts/render_neural_multiscene_v4_1.sh
```

Use `BASELINE_WORK=outputs/work` when the baseline was produced by the default runner location.
The script verifies the neural gate and blend equations again for every scene, renders the three
Planner comparison curves and gate bars, and writes:

```text
outputs/neural_fusion_v4_1/
|-- baseline/alpamayo_visionpilot_fusion.mp4
`-- multiscene
    |-- left_turn_18m/final/alpamayo_visionpilot_fusion.mp4
    |-- left_turn_5m/final/alpamayo_visionpilot_fusion.mp4
    |-- right_turn_14m/final/alpamayo_visionpilot_fusion.mp4
    `-- cover/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4
```

The green, yellow and orange curves are constant-curvature visual reconstructions. CTE, yaw,
curvature, learned weights, steering and acceleration are exact CSV values; the reconstructed
curves are not additional model outputs and do not change control.

## 10. Verify The Final Media

```bash
ffprobe -v error \
  -select_streams v:0 \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
  -of json \
  outputs/final/alpamayo_visionpilot_fusion.mp4
```

Expected result:

```json
{
  "codec_name": "h264",
  "width": 1280,
  "height": 720,
  "r_frame_rate": "5/1",
  "duration": "10.000000",
  "nb_frames": "50"
}
```

Confirm that VisionPilot used CUDA:

```bash
grep '\[OnnxEngine\] provider=cuda' \
  outputs/work/visionpilot/calibrated.log

cat outputs/final/cte_calibration_report.json
```

For v4.0 and v4.1, the default demo report should show `warning_threshold_m` as `1.8` and
`selected_warning_fraction` as `0.0`.

Confirm that native planning fusion was loaded and exported:

```bash
grep '\[NeuralFusion\] Loaded 12-16-3 gate' outputs/work/visionpilot/calibrated.log
grep 'mode=neural' outputs/work/visionpilot/calibrated.log
head -1 outputs/work/visionpilot/calibrated.csv | grep 'alpamayo_cte_weight'
head -3 outputs/final/fusion_telemetry.csv
cat outputs/final/native_fusion_verification.json
```

`fused_planner_cte_m` is the final fused planner CTE. The legacy-compatible
`visionpilot_cte_m` column contains the same value.
`visionpilot_pre_fusion_cte_m`, `native_fusion_alpamayo_cte_m`,
`native_fusion_alpamayo_confidence`, `native_fusion_alpamayo_cte_weight`,
`native_fusion_alpamayo_yaw_weight`, and `native_fusion_alpamayo_curvature_weight` expose how it
was formed.

Run the environment checker again. It now validates the final MP4 too:

```bash
python3 scripts/check_environment.py
```

Verify the v4.1 cover independently:

```bash
ffprobe -v error \
  -select_streams v:0 \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
  -of json \
  outputs/neural_fusion_v4_1/multiscene/cover/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4
```

Expected properties are H.264, `1280x720`, `5 FPS`, `50` frames and `10.0` seconds.

## 11. Download To Windows

Run this in Windows PowerShell, replacing the placeholders:

```powershell
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/alpamayo_visionpilot_fusion.mp4 .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/fusion_telemetry.csv .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/fusion_metadata.json .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/cte_calibration_report.json .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/neural_fusion_v4/multiscene/cover/alpamayo_visionpilot_neural_fusion_v4_2x2.mp4 .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/neural_fusion_v4_1/multiscene/cover/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4 .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/neural_fusion_v4_1/baseline/fusion_telemetry.csv .
```

## Troubleshooting

### `VisionPilot did not load the learned neural fusion model`

Run `scripts/setup_visionpilot_a100.sh --skip-download` again and confirm that
`python3 scripts/check_environment.py` reports the v4 image label. Do not reuse a v3 Docker image
with the v4 model JSON.

### `C++ neural weight mismatch`

Keep `models/neural_fusion_v4.json`, the native patch and `verify_native_fusion.py` from the same
Git tag. The verifier deliberately fails if the model feature order or C++ forward pass changes.
When `path_valid=0`, all three weights should be `1.0` because the safety fallback uses Alpamayo.

### Rendering cannot reach Hugging Face

Set `HF_ENDPOINT=https://hf-mirror.com` and rerun. The native CSV/MP4 can be reused with
`REUSE_NATIVE_OUTPUTS=1 scripts/run_neural_multiscene_v4.sh`; the script still reruns verification
before accepting reused files.

### `401`, `403`, or gated-repository errors

The token account has not accepted one of the three required resource pages, the token belongs to a
different account, or `hf auth login` was run as a different Linux user.

### Alpamayo runs out of memory

Do not lower the guard to force inference on an undersized GPU. Stop only your own GPU process, use
a larger GPU, or schedule the job when enough memory is free.

### `input device is not a TTY`

Do not invoke VisionPilot's interactive upstream `run.sh` in an automated SSH job. This project uses
`scripts/run_visionpilot_backend.sh`, which runs the same container mounts without Docker `-it`.

### VisionPilot intermediate video is only 1.67 seconds

The intermediate file contains all 50 frames but is tagged at 30 FPS. VisionPilot's two-frame
buffer makes the first video frame a warm-up frame and produces 49 CSV rows with model IDs 2
through 50. The renderer maps those rows to source indices 1 through 49 and restores the shared
5 FPS timeline. Judge the final fusion MP4, which must be 10 seconds and 50 frames.

### The paths or lane overlays are geometrically wrong on another video

Do not copy this clip's `H.yaml` to a different camera. The exporter regenerates calibration from
the PhysicalAI-AV camera model. Arbitrary phone or dashboard videos need their own measured camera
homography and do not have Alpamayo's required multi-camera/ego-history inputs.

### `Left Lane Departure` remains on most frames

Inspect `outputs/final/cte_calibration_report.json` and confirm that both VisionPilot passes ran.
For a normal `3.6 m` lane, keep `FUSION_LANE_DEPARTURE_THRESHOLD=1.8`; a very low value such as
`0.5` is useful for sensitivity testing but can make normal turning scenes look like false lane
departures. Do not copy this repository's measured bias to another camera. Delete only
`outputs/work/visionpilot` and rerun `scripts/run_fusion.sh` so the pipeline estimates that
camera/model pair again.
