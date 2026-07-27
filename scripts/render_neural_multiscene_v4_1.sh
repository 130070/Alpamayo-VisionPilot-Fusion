#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/Alpamayo-VisionPilot-Fusion}"
ALPAMAYO_ROOT="${ALPAMAYO_ROOT:-$HOME/alpamayo1.5}"
MODEL="${NEURAL_FUSION_MODEL:-$PROJECT_ROOT/models/neural_fusion_v4.json}"
SCENE_INPUT_ROOT="${SCENE_INPUT_ROOT:-$PROJECT_ROOT/outputs/multiscene}"
NATIVE_ROOT="${NATIVE_ROOT:-$PROJECT_ROOT/outputs/neural_fusion_v4/multiscene}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/neural_fusion_v4_1/multiscene}"
BASELINE_WORK="${BASELINE_WORK:-$PROJECT_ROOT/outputs/work}"
BASELINE_OUTPUT="${BASELINE_OUTPUT:-$PROJECT_ROOT/outputs/neural_fusion_v4_1/baseline}"
BASELINE_CACHE="${BASELINE_CACHE:-$ALPAMAYO_ROOT/outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

command -v ffmpeg >/dev/null 2>&1 || { echo "error: ffmpeg is missing" >&2; exit 1; }
[ -s "$MODEL" ] || { echo "error: neural model is missing: $MODEL" >&2; exit 1; }

for required in \
    "$BASELINE_CACHE" \
    "$BASELINE_WORK/shared_input/shared_input_metadata.json" \
    "$BASELINE_WORK/shared_input/input.mp4" \
    "$BASELINE_WORK/visionpilot/cte_calibration_report.json" \
    "$BASELINE_WORK/visionpilot/calibrated.csv" \
    "$BASELINE_WORK/visionpilot/calibrated.mp4"; do
    [ -s "$required" ] || { echo "error: required baseline artifact is missing: $required" >&2; exit 1; }
done
mkdir -p "$BASELINE_OUTPUT"
"$ALPAMAYO_ROOT/a1_5_venv/bin/python" "$PROJECT_ROOT/scripts/verify_native_fusion.py" \
    --csv "$BASELINE_WORK/visionpilot/calibrated.csv" \
    --report "$BASELINE_OUTPUT/native_fusion_verification.json" \
    --neural-model "$MODEL"
"$ALPAMAYO_ROOT/a1_5_venv/bin/python" "$PROJECT_ROOT/scripts/render_fusion.py" \
    --alpamayo-root "$ALPAMAYO_ROOT" \
    --cache "$BASELINE_CACHE" \
    --shared-metadata "$BASELINE_WORK/shared_input/shared_input_metadata.json" \
    --visionpilot-video "$BASELINE_WORK/visionpilot/calibrated.mp4" \
    --visionpilot-csv "$BASELINE_WORK/visionpilot/calibrated.csv" \
    --clean-video "$BASELINE_WORK/shared_input/input.mp4" \
    --calibration-report "$BASELINE_WORK/visionpilot/cte_calibration_report.json" \
    --lane-departure-threshold 1.8 \
    --output-dir "$BASELINE_OUTPUT"
BASELINE_VIDEO="$BASELINE_OUTPUT/alpamayo_visionpilot_fusion.mp4"

declare -A CACHE=(
    [left_turn_5m]="$ALPAMAYO_ROOT/outputs/alpamayo_fusion_multiscene_v12/left_turn_5m/left_turn_5m_results.pt"
    [left_turn_18m]="$ALPAMAYO_ROOT/outputs/alpamayo_fusion_multiscene_v12/left_turn_18m/left_turn_18m_results.pt"
    [right_turn_14m]="$ALPAMAYO_ROOT/outputs/alpamayo_fusion_multiscene_v12/right_turn_14m/right_turn_14m_results.pt"
)

for scene in left_turn_5m left_turn_18m right_turn_14m; do
    source="$SCENE_INPUT_ROOT/$scene/work"
    native="$NATIVE_ROOT/$scene/work/neural"
    final="$OUTPUT_ROOT/$scene/final"
    mkdir -p "$final"
    for required in \
        "${CACHE[$scene]}" \
        "$source/shared_input/shared_input_metadata.json" \
        "$source/shared_input/input.mp4" \
        "$source/visionpilot/cte_calibration_report.json" \
        "$native.csv" \
        "$native.mp4"; do
        [ -s "$required" ] || { echo "error: required v4 artifact is missing: $required" >&2; exit 1; }
    done

    "$ALPAMAYO_ROOT/a1_5_venv/bin/python" "$PROJECT_ROOT/scripts/verify_native_fusion.py" \
        --csv "$native.csv" \
        --report "$final/native_fusion_verification.json" \
        --neural-model "$MODEL"

    "$ALPAMAYO_ROOT/a1_5_venv/bin/python" "$PROJECT_ROOT/scripts/render_fusion.py" \
        --alpamayo-root "$ALPAMAYO_ROOT" \
        --cache "${CACHE[$scene]}" \
        --shared-metadata "$source/shared_input/shared_input_metadata.json" \
        --visionpilot-video "$native.mp4" \
        --visionpilot-csv "$native.csv" \
        --clean-video "$source/shared_input/input.mp4" \
        --calibration-report "$source/visionpilot/cte_calibration_report.json" \
        --lane-departure-threshold 1.8 \
        --output-dir "$final"
done

mkdir -p "$OUTPUT_ROOT/cover"
ffmpeg -y \
    -i "$BASELINE_VIDEO" \
    -i "$OUTPUT_ROOT/left_turn_18m/final/alpamayo_visionpilot_fusion.mp4" \
    -i "$OUTPUT_ROOT/right_turn_14m/final/alpamayo_visionpilot_fusion.mp4" \
    -i "$OUTPUT_ROOT/left_turn_5m/final/alpamayo_visionpilot_fusion.mp4" \
    -filter_complex \
    "[0:v]scale=640:360,setpts=PTS-STARTPTS[v0];[1:v]scale=640:360,setpts=PTS-STARTPTS[v1];[2:v]scale=640:360,setpts=PTS-STARTPTS[v2];[3:v]scale=640:360,setpts=PTS-STARTPTS[v3];[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|640_0|0_360|640_360:shortest=1[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -preset medium -pix_fmt yuv420p -movflags +faststart \
    "$OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4"

ffmpeg -y -ss 4 \
    -i "$OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4" \
    -frames:v 1 -q:v 2 \
    "$OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_1_2x2_poster.jpg"

echo "v4.1 visual cover: $OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_1_2x2.mp4"
