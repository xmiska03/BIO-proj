#!/usr/bin/env bash
# Predict on one image with Effort, UCF, GenD-PE, and GenD-CLIP
# Usage: bash scripts/predict.sh --image IMAGE [--operation OP --intensity N] [--use-preprocessed]
# Activate either deepfakebench or gend before running

set -euo pipefail

usage() {
    echo "Usage: bash scripts/predict.sh --image IMAGE [--operation OP --intensity N] [--use-preprocessed]" >&2
    exit 2
}

image=""
operation=""
intensity=""
use_preprocessed=false

while (( $# )); do
    case "$1" in
        --image)
            (( $# >= 2 )) || usage
            image="$2"
            shift 2
            ;;
        --operation)
            (( $# >= 2 )) || usage
            operation="$2"
            shift 2
            ;;
        --intensity)
            (( $# >= 2 )) || usage
            intensity="$2"
            shift 2
            ;;
        --use-preprocessed)
            use_preprocessed=true
            shift
            ;;
        *) usage ;;
    esac
done

[[ -n "$image" && -f "$image" ]] || usage

if [[ -n "$operation" && -z "$intensity" ]] ||
   [[ -z "$operation" && -n "$intensity" ]]; then
    usage
fi

image="$(realpath "$image")"

: "${CONDA_PREFIX:?First activate the deepfakebench or gend environment}"
env_parent="$(dirname "$CONDA_PREFIX")"

# Enable conda activation in this non-interactive Bash script
if ! command -v conda >/dev/null 2>&1; then
    module add mambaforge
fi
eval "$(conda shell.bash hook)"

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"

tmp_dir=""
cleanup() {
    if [[ -n "$tmp_dir" ]]; then
        rm -rf -- "$tmp_dir"
    fi
}
trap cleanup EXIT

# Degradation and optional face preprocessing
conda activate "$env_parent/deepfakebench"

if [[ -n "$operation" ]]; then
    tmp_dir="$(mktemp -d)"
    python scripts/degrade_image.py \
        --image "$image" \
        --output "$tmp_dir/degraded.png" \
        --operation "$operation" \
        --intensity "$intensity"
    image="$tmp_dir/degraded.png"
fi

if $use_preprocessed; then
    [[ -n "$tmp_dir" ]] || tmp_dir="$(mktemp -d)"
    python scripts/preprocess_data.py \
        --image "$image" \
        --output "$tmp_dir/aligned.png"
    image="$tmp_dir/aligned.png"
fi

run_model() {
    local name="$1"
    shift

    local output score decision

    if ! output="$("$@" 2>&1)"; then
        printf '%s\n' "$output" >&2
        return 1
    fi

    score="$(printf '%s\n' "$output" | sed -n 's/^PREDICTION_SCORE=//p' | tail -n 1)"

    if [[ -z "$score" ]]; then
        printf 'No prediction score returned by %s:\n%s\n' "$name" "$output" >&2
        return 1
    fi

    decision="$(awk -v p="$score" 'BEGIN { print (p >= 0.5) ? "manipulated" : "real" }')"

    printf '%-12s %.4f  %s\n' "$name" "$score" "$decision"
}

printf '%-12s %s\n' 'Detector' 'Score(fake)  Decision'

# DeepfakeBench detectors
run_model effort python scripts/test_dfb.py \
    --detector_path training/config/detector/effort.yaml \
    --weights_path training/weights/effort_clip_L14_trainOn_FaceForensic.pth \
    --image "$image"

run_model ucf python scripts/test_dfb.py \
    --detector_path training/config/detector/ucf.yaml \
    --weights_path training/weights/ucf_best.pth \
    --image "$image"

# GenD detectors
conda activate "$env_parent/gend"

run_model gend_pe python scripts/test_gend.py \
    --model PE \
    --image "$image"

run_model gend_clip python scripts/test_gend.py \
    --model CLIP \
    --image "$image"