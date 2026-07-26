#!/usr/bin/env bash
set -euo pipefail

VISIONPILOT_ROOT="${VISIONPILOT_ROOT:-$HOME/vision_pilot}"
DATASET=""
OUTPUT_PREFIX=""
VISIONPILOT_CONFIG=""
ALPAMAYO_GUIDANCE=""
ALPAMAYO_MAX_WEIGHT="0.35"
NEURAL_FUSION_MODEL=""

usage() {
    cat <<'EOF'
Run VisionPilot on the exact PhysicalAI-AV front-camera stream exported for fusion.

Usage:
  run_visionpilot_backend.sh --dataset DIR --output-prefix PATH [--visionpilot-root DIR]
                             [--config FILE] [--alpamayo-guidance FILE]
                             [--alpamayo-max-weight FLOAT] [--neural-fusion-model FILE]
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --visionpilot-root)
            VISIONPILOT_ROOT="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --output-prefix)
            OUTPUT_PREFIX="$2"
            shift 2
            ;;
        --config)
            VISIONPILOT_CONFIG="$2"
            shift 2
            ;;
        --alpamayo-guidance)
            ALPAMAYO_GUIDANCE="$2"
            shift 2
            ;;
        --alpamayo-max-weight)
            ALPAMAYO_MAX_WEIGHT="$2"
            shift 2
            ;;
        --neural-fusion-model)
            NEURAL_FUSION_MODEL="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[ -n "$DATASET" ] || { echo "error: --dataset is required" >&2; exit 2; }
[ -n "$OUTPUT_PREFIX" ] || { echo "error: --output-prefix is required" >&2; exit 2; }

VISIONPILOT_ROOT="$(realpath -m "$VISIONPILOT_ROOT")"
DATASET="$(realpath -m "$DATASET")"
OUTPUT_PREFIX="$(realpath -m "$OUTPUT_PREFIX")"

for input in "$DATASET/input.mp4" "$DATASET/frame_speed.txt" "$DATASET/H.yaml"; do
    [ -s "$input" ] || { echo "error: missing shared-input artifact: $input" >&2; exit 1; }
done

config_dir="$VISIONPILOT_ROOT/VisionPilot/config"
for config in vision_pilot.conf vision_pilot_test.conf; do
    [ -s "$config_dir/$config" ] || { echo "error: VisionPilot config is missing: $config_dir/$config" >&2; exit 1; }
done
if [ -n "$VISIONPILOT_CONFIG" ]; then
    VISIONPILOT_CONFIG="$(realpath -m "$VISIONPILOT_CONFIG")"
else
    VISIONPILOT_CONFIG="$config_dir/vision_pilot.conf"
fi
if [ -n "$NEURAL_FUSION_MODEL" ]; then
    NEURAL_FUSION_MODEL="$(realpath -m "$NEURAL_FUSION_MODEL")"
    [ -s "$NEURAL_FUSION_MODEL" ] || {
        echo "error: neural fusion model is missing: $NEURAL_FUSION_MODEL" >&2
        exit 1
    }
    [ -n "$ALPAMAYO_GUIDANCE" ] || {
        echo "error: --neural-fusion-model requires --alpamayo-guidance" >&2
        exit 1
    }
fi
[ -s "$VISIONPILOT_CONFIG" ] || { echo "error: VisionPilot config is missing: $VISIONPILOT_CONFIG" >&2; exit 1; }
if [ -n "$ALPAMAYO_GUIDANCE" ]; then
    ALPAMAYO_GUIDANCE="$(realpath -m "$ALPAMAYO_GUIDANCE")"
    [ -s "$ALPAMAYO_GUIDANCE" ] || {
        echo "error: Alpamayo guidance is missing: $ALPAMAYO_GUIDANCE" >&2
        exit 1
    }
fi

if docker info >/dev/null 2>&1; then
    DOCKER=(docker)
elif sudo -n docker info >/dev/null 2>&1; then
    DOCKER=(sudo -n docker)
else
    echo "error: non-interactive Docker access is required" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUTPUT_PREFIX")"
output_video="${OUTPUT_PREFIX}.mp4"
output_csv="${OUTPUT_PREFIX}.csv"
output_log="${OUTPUT_PREFIX}.log"
output_dir="$(dirname "$OUTPUT_PREFIX")"

docker_env=(
    -e QT_QPA_PLATFORM=offscreen
    -e VISIONPILOT_OUTPUT_VIDEO="/output/$(basename "$output_video")"
    -e VISIONPILOT_OUTPUT_CSV="/output/$(basename "$output_csv")"
)
docker_mounts=()
if [ -n "$ALPAMAYO_GUIDANCE" ]; then
    docker_env+=(
        -e VISIONPILOT_ALPAMAYO_GUIDANCE=/fusion/alpamayo_guidance.csv
        -e VISIONPILOT_ALPAMAYO_MAX_WEIGHT="$ALPAMAYO_MAX_WEIGHT"
    )
    docker_mounts+=(
        -v "$ALPAMAYO_GUIDANCE:/fusion/alpamayo_guidance.csv:ro"
    )
fi
if [ -n "$NEURAL_FUSION_MODEL" ]; then
    docker_env+=(
        -e VISIONPILOT_NEURAL_FUSION_MODEL=/fusion/neural_fusion_model.json
    )
    docker_mounts+=(
        -v "$NEURAL_FUSION_MODEL:/fusion/neural_fusion_model.json:ro"
    )
fi

"${DOCKER[@]}" run --rm --gpus all \
    "${docker_env[@]}" \
    "${docker_mounts[@]}" \
    -v "$DATASET:/data:ro" \
    -v "$output_dir:/output:rw" \
    -v "$VISIONPILOT_CONFIG:/usr/share/visionpilot/config/vision_pilot.conf:ro" \
    -v "$config_dir/vision_pilot_test.conf:/usr/share/visionpilot/config/vision_pilot_test.conf:ro" \
    -v "$DATASET/H.yaml:/usr/share/visionpilot/config/H.yaml:ro" \
    visionpilot:gpu 2>&1 | tee "$output_log"

if [ "${DOCKER[0]}" = "sudo" ]; then
    sudo -n chown "$(id -u):$(id -g)" \
        "$output_video" "$output_csv" "$output_log" || true
fi
if [ -n "$NEURAL_FUSION_MODEL" ]; then
    grep -q '\[NeuralFusion\] Loaded' "$output_log" || {
        echo "error: VisionPilot did not load the learned neural fusion model" >&2
        exit 1
    }
    grep -q 'alpamayo_cte_weight' "$output_csv" || {
        echo "error: VisionPilot CSV lacks component-wise neural fusion weights" >&2
        exit 1
    }
fi

for output in "$output_video" "$output_csv" "$output_log"; do
    [ -s "$output" ] || { echo "error: VisionPilot output is missing: $output" >&2; exit 1; }
done

grep -q '\[OnnxEngine\] provider=cuda' "$output_log" || {
    echo "error: log does not prove that the CUDA execution provider was selected" >&2
    exit 1
}
if [ -n "$ALPAMAYO_GUIDANCE" ]; then
    grep -q '\[NativeFusion\] Loaded' "$output_log" || {
        echo "error: VisionPilot image does not contain the native Alpamayo fusion module" >&2
        exit 1
    }
    grep -q 'alpamayo_weight' "$output_csv" || {
        echo "error: VisionPilot CSV does not contain native-fusion telemetry" >&2
        exit 1
    }
fi

ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
    -of json "$output_video"

echo "VisionPilot shared-input inference completed: $output_video"
