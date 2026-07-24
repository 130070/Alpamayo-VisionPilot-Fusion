#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ALPAMAYO_ROOT="${ALPAMAYO_ROOT:-$HOME/alpamayo1.5}"
python_bin="$ALPAMAYO_ROOT/a1_5_venv/bin/python"

[ -x "$python_bin" ] || { echo "error: Alpamayo Python is missing: $python_bin" >&2; exit 1; }

exec "$python_bin" "$SCRIPT_DIR/run_code_fusion.py" \
    --project-root "$PROJECT_ROOT" \
    --alpamayo-root "$ALPAMAYO_ROOT" \
    --visionpilot-root "${VISIONPILOT_ROOT:-$HOME/vision_pilot}" \
    --work-dir "${FUSION_WORK_DIR:-$PROJECT_ROOT/outputs/work}" \
    --output-dir "${FUSION_OUTPUT_DIR:-$PROJECT_ROOT/outputs/final}" \
    --alpamayo-cache "${ALPAMAYO_CACHE:-$ALPAMAYO_ROOT/outputs/alpamayo_fusion_v11/alpamayo_fusion_v11_results.pt}" \
    --clip-id "${FUSION_CLIP_ID:-030c760c-ae38-49aa-9ad8-f5650a545d26}" \
    --start-seconds "${FUSION_START_SECONDS:-5.1}" \
    --near-distance "${FUSION_NEAR_DISTANCE:-6.0}" \
    --far-distance "${FUSION_FAR_DISTANCE:-30.0}" \
    --lane-width "${FUSION_LANE_WIDTH:-3.6}" \
    --lane-departure-threshold "${FUSION_LANE_DEPARTURE_THRESHOLD:-1.8}" \
    --hf-endpoint "${HF_ENDPOINT:-https://hf-mirror.com}"
