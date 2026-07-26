#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/Alpamayo-VisionPilot-Fusion}"
ALPAMAYO_ROOT="${ALPAMAYO_ROOT:-$HOME/alpamayo1.5}"
VISIONPILOT_ROOT="${VISIONPILOT_ROOT:-$HOME/vision_pilot}"
MODEL="${NEURAL_FUSION_MODEL:-$PROJECT_ROOT/models/neural_fusion_v4.json}"
SOURCE_ROOT="${SOURCE_ROOT:-$PROJECT_ROOT/outputs/multiscene}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/neural_fusion_v4/multiscene}"
BASELINE_VIDEO="${BASELINE_VIDEO:-$PROJECT_ROOT/outputs/final/alpamayo_visionpilot_fusion.mp4}"
REUSE_NATIVE_OUTPUTS="${REUSE_NATIVE_OUTPUTS:-0}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

for command in ffmpeg; do
    command -v "$command" >/dev/null 2>&1 || { echo "error: missing command: $command" >&2; exit 1; }
done
[ -s "$MODEL" ] || { echo "error: neural fusion model is missing: $MODEL" >&2; exit 1; }
[ -s "$BASELINE_VIDEO" ] || { echo "error: baseline v4 video is missing: $BASELINE_VIDEO" >&2; exit 1; }

declare -A CACHE=(
    [left_turn_5m]="$ALPAMAYO_ROOT/outputs/alpamayo_fusion_multiscene_v12/left_turn_5m/left_turn_5m_results.pt"
    [left_turn_18m]="$ALPAMAYO_ROOT/outputs/alpamayo_fusion_multiscene_v12/left_turn_18m/left_turn_18m_results.pt"
    [right_turn_14m]="$ALPAMAYO_ROOT/outputs/alpamayo_fusion_multiscene_v12/right_turn_14m/right_turn_14m_results.pt"
)

for scene in left_turn_5m left_turn_18m right_turn_14m; do
    source="$SOURCE_ROOT/$scene/work"
    work="$OUTPUT_ROOT/$scene/work"
    final="$OUTPUT_ROOT/$scene/final"
    mkdir -p "$work" "$final"
    [ -s "${CACHE[$scene]}" ] || { echo "error: missing Alpamayo cache: ${CACHE[$scene]}" >&2; exit 1; }

    "$ALPAMAYO_ROOT/a1_5_venv/bin/python" "$PROJECT_ROOT/scripts/export_alpamayo_guidance.py" \
        --cache "${CACHE[$scene]}" \
        --shared-metadata "$source/shared_input/shared_input_metadata.json" \
        --output "$work/alpamayo_guidance.csv"

    if [ "$REUSE_NATIVE_OUTPUTS" != "1" ] || [ ! -s "$work/neural.csv" ] || [ ! -s "$work/neural.mp4" ]; then
        "$PROJECT_ROOT/scripts/run_visionpilot_backend.sh" \
            --dataset "$source/shared_input" \
            --output-prefix "$work/neural" \
            --visionpilot-root "$VISIONPILOT_ROOT" \
            --config "$source/visionpilot/vision_pilot_calibrated.conf" \
            --alpamayo-guidance "$work/alpamayo_guidance.csv" \
            --neural-fusion-model "$MODEL"
    else
        echo "Reusing previously generated native output for $scene"
    fi

    "$ALPAMAYO_ROOT/a1_5_venv/bin/python" "$PROJECT_ROOT/scripts/verify_native_fusion.py" \
        --csv "$work/neural.csv" \
        --report "$final/native_fusion_verification.json" \
        --neural-model "$MODEL"

    "$ALPAMAYO_ROOT/a1_5_venv/bin/python" "$PROJECT_ROOT/scripts/render_fusion.py" \
        --alpamayo-root "$ALPAMAYO_ROOT" \
        --cache "${CACHE[$scene]}" \
        --shared-metadata "$source/shared_input/shared_input_metadata.json" \
        --visionpilot-video "$work/neural.mp4" \
        --visionpilot-csv "$work/neural.csv" \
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
    "$OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_2x2.mp4"

ffmpeg -y -ss 4 \
    -i "$OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_2x2.mp4" \
    -frames:v 1 -q:v 2 \
    "$OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_2x2_poster.jpg"

echo "v4 multiscene cover: $OUTPUT_ROOT/cover/alpamayo_visionpilot_neural_fusion_v4_2x2.mp4"
