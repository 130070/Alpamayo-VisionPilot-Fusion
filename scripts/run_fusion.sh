#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ALPAMAYO_ROOT="${ALPAMAYO_ROOT:-$HOME/alpamayo1.5}"
VISIONPILOT_ROOT="${VISIONPILOT_ROOT:-$HOME/vision_pilot}"
WORK_DIR="${FUSION_WORK_DIR:-$PROJECT_ROOT/outputs/work}"
FINAL_DIR="${FUSION_OUTPUT_DIR:-$PROJECT_ROOT/outputs/final}"
ALPAMAYO_CACHE="${ALPAMAYO_CACHE:-$ALPAMAYO_ROOT/outputs/alpamayo_10s/alpamayo_10s_sliding_results.pt}"

for command in ffmpeg ffprobe docker; do
    command -v "$command" >/dev/null 2>&1 || {
        echo "error: required command is missing: $command" >&2
        exit 1
    }
done

python_bin="$ALPAMAYO_ROOT/a1_5_venv/bin/python"
[ -x "$python_bin" ] || { echo "error: Alpamayo Python is missing: $python_bin" >&2; exit 1; }
[ -s "$ALPAMAYO_CACHE" ] || {
    echo "error: Alpamayo sliding-window cache is missing: $ALPAMAYO_CACHE" >&2
    echo "Run scripts/alpamayo_backend.py from the official Alpamayo checkout first." >&2
    exit 1
}

shared_dir="$WORK_DIR/shared_input"
vision_prefix="$WORK_DIR/visionpilot/shared_input"
mkdir -p "$shared_dir" "$(dirname "$vision_prefix")" "$FINAL_DIR"

echo "[1/3] Exporting the same PhysicalAI-AV camera stream, speed, and calibration"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" PYTHONUNBUFFERED=1 \
    "$python_bin" "$SCRIPT_DIR/export_shared_input.py" \
    --alpamayo-root "$ALPAMAYO_ROOT" \
    --output-dir "$shared_dir"

echo "[2/3] Running VisionPilot CUDA inference on the shared stream"
VISIONPILOT_ROOT="$VISIONPILOT_ROOT" \
    "$SCRIPT_DIR/run_visionpilot_backend.sh" \
    --dataset "$shared_dir" \
    --output-prefix "$vision_prefix"

echo "[3/3] Projecting Alpamayo trajectories into VisionPilot frames and merging telemetry"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" PYTHONUNBUFFERED=1 \
    "$python_bin" "$SCRIPT_DIR/render_fusion.py" \
    --alpamayo-root "$ALPAMAYO_ROOT" \
    --cache "$ALPAMAYO_CACHE" \
    --shared-metadata "$shared_dir/shared_input_metadata.json" \
    --visionpilot-video "${vision_prefix}.mp4" \
    --visionpilot-csv "${vision_prefix}.csv" \
    --output-dir "$FINAL_DIR"

ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
    -of json "$FINAL_DIR/alpamayo_visionpilot_fusion.mp4"

echo "Fusion complete: $FINAL_DIR/alpamayo_visionpilot_fusion.mp4"
