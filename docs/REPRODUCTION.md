# Complete Reproduction Guide

This guide starts with a clean Ubuntu A100 server and ends with one MP4 in which Alpamayo and
VisionPilot have both processed the same PhysicalAI-AV front-camera frames.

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
~/vision_pilot/                   pinned C++/ONNX runtime
~/Alpamayo-VisionPilot-Fusion/    orchestration, alignment, rendering, and docs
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

## 7. Build The CUDA 12 VisionPilot Image

The verified VisionPilot release archive uses CUDA 13, which is not compatible with driver 535.
This project builds the same pinned VisionPilot source with official ONNX Runtime GPU 1.22.0 for
CUDA 12 and cuDNN 9:

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
chmod +x scripts/*.sh
scripts/setup_visionpilot_a100.sh
```

The setup script validates the source commit, all six ONNX models, the runtime archive SHA-256,
the host driver, the Docker image, and GPU access from inside the container. Expected image tag:

```text
visionpilot:gpu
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

```bash
cd "$HOME/Alpamayo-VisionPilot-Fusion"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" scripts/run_fusion.sh \
  2>&1 | tee outputs/fusion_run.log
```

The script performs five actual stages:

1. Exports 50 clean front-camera frames, measured ego speed, dataset-derived homography, and timestamps.
2. Runs an uncalibrated VisionPilot CUDA pass on those exact frames.
3. Estimates the CTE zero point from the median raw CTE of the first 10 valid path estimates.
4. Runs VisionPilot again with the generated temporary calibration configuration.
5. Projects the ground-truth-free Alpamayo medoid trajectory into the calibrated VisionPilot frames
   and merges both telemetry streams.

No side-by-side source videos are used.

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

Run the environment checker again. It now validates the final MP4 too:

```bash
python3 scripts/check_environment.py
```

## 11. Download To Windows

Run this in Windows PowerShell, replacing the placeholders:

```powershell
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/alpamayo_visionpilot_fusion.mp4 .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/fusion_telemetry.csv .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/fusion_metadata.json .
scp <SERVER_USER>@<SERVER_IP>:~/Alpamayo-VisionPilot-Fusion/outputs/final/cte_calibration_report.json .
```

## Troubleshooting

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
Do not copy this repository's measured bias to another camera. Delete only `outputs/work/visionpilot`
and rerun `scripts/run_fusion.sh` so the pipeline estimates that camera/model pair again.
