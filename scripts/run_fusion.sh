#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ALPAMAYO_ROOT="${ALPAMAYO_ROOT:-$HOME/alpamayo1.5}"
VISIONPILOT_ROOT="${VISIONPILOT_ROOT:-$HOME/vision_pilot}"
WORK_DIR="${FUSION_WORK_DIR:-$PROJECT_ROOT/outputs/work}"
FINAL_DIR="${FUSION_OUTPUT_DIR:-$PROJECT_ROOT/outputs/final}"
ALPAMAYO_CACHE="${ALPAMAYO_CACHE:-$ALPAMAYO_ROOT/outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt}"
FUSION_CLIP_ID="${FUSION_CLIP_ID:-030c760c-ae38-49aa-9ad8-f5650a545d26}"
FUSION_START_SECONDS="${FUSION_START_SECONDS:-5.1}"
FUSION_NEAR_DISTANCE="${FUSION_NEAR_DISTANCE:-6.0}"
FUSION_FAR_DISTANCE="${FUSION_FAR_DISTANCE:-30.0}"
FUSION_LANE_WIDTH="${FUSION_LANE_WIDTH:-3.6}"
FUSION_LANE_DEPARTURE_THRESHOLD="${FUSION_LANE_DEPARTURE_THRESHOLD:-1.8}"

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
vision_dir="$WORK_DIR/visionpilot"
calibration_prefix="$vision_dir/uncalibrated"
vision_prefix="$vision_dir/calibrated"
calibrated_config="$vision_dir/vision_pilot_calibrated.conf"
calibration_report="$vision_dir/cte_calibration_report.json"
mkdir -p "$shared_dir" "$vision_dir" "$FINAL_DIR"

echo "[1/5] Exporting the same PhysicalAI-AV camera stream, speed, and calibration"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" PYTHONUNBUFFERED=1 \
    "$python_bin" "$SCRIPT_DIR/export_shared_input.py" \
    --alpamayo-root "$ALPAMAYO_ROOT" \
    --clip-id "$FUSION_CLIP_ID" \
    --start-seconds "$FUSION_START_SECONDS" \
    --near-distance "$FUSION_NEAR_DISTANCE" \
    --far-distance "$FUSION_FAR_DISTANCE" \
    --lane-width "$FUSION_LANE_WIDTH" \
    --output-dir "$shared_dir"

echo "[2/5] Running an uncalibrated VisionPilot pass to measure the CTE zero point"
VISIONPILOT_ROOT="$VISIONPILOT_ROOT" \
    "$SCRIPT_DIR/run_visionpilot_backend.sh" \
    --dataset "$shared_dir" \
    --output-prefix "$calibration_prefix"

echo "[3/5] Generating a camera/model-specific CTE calibration"
"$python_bin" "$SCRIPT_DIR/calibrate_visionpilot_cte.py" \
    --csv "${calibration_prefix}.csv" \
    --base-config "$VISIONPILOT_ROOT/VisionPilot/config/vision_pilot.conf" \
    --output-config "$calibrated_config" \
    --report "$calibration_report" \
    --warning-threshold "$FUSION_LANE_DEPARTURE_THRESHOLD"

echo "[4/5] Running the calibrated VisionPilot CUDA pass"
VISIONPILOT_ROOT="$VISIONPILOT_ROOT" \
    "$SCRIPT_DIR/run_visionpilot_backend.sh" \
    --dataset "$shared_dir" \
    --output-prefix "$vision_prefix" \
    --config "$calibrated_config"

echo "[5/5] Projecting Alpamayo trajectories into VisionPilot frames and merging telemetry"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" PYTHONUNBUFFERED=1 \
    "$python_bin" "$SCRIPT_DIR/render_fusion.py" \
    --alpamayo-root "$ALPAMAYO_ROOT" \
    --cache "$ALPAMAYO_CACHE" \
    --shared-metadata "$shared_dir/shared_input_metadata.json" \
    --visionpilot-video "${vision_prefix}.mp4" \
    --visionpilot-csv "${vision_prefix}.csv" \
    --clean-video "$shared_dir/input.mp4" \
    --calibration-report "$calibration_report" \
    --lane-departure-threshold "$FUSION_LANE_DEPARTURE_THRESHOLD" \
    --output-dir "$FINAL_DIR"

cp "$calibration_report" "$FINAL_DIR/cte_calibration_report.json"

ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
    -of json "$FINAL_DIR/alpamayo_visionpilot_fusion.mp4"

echo "Fusion complete: $FINAL_DIR/alpamayo_visionpilot_fusion.mp4"
