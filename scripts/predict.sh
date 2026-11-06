#!/usr/bin/env bash
# Predict on one image with Effort, UCF, GenD-PE, and GenD-CLIP
# Usage: bash scripts/predict.sh --image path/to/image.jpg [--use-preprocessed]
# Activate either deepfakebench or gend before running

set -euo pipefail

usage() {
    echo "Usage: bash scripts/predict.sh --image IMAGE [--use-preprocessed]" >&2
    exit 2
}

image=""
use_preprocessed=false
while (( $# )); do
    case "$1" in
        --image)
            (( $# >= 2 )) || usage
            image="$2"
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
image="$(realpath "$image")"
: "${CONDA_PREFIX:?First activate the deepfakebench or gend environment}"
env_parent="$(dirname "$CONDA_PREFIX")"

# Enable `conda activate` in this non-interactive Bash script.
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

conda activate "$env_parent/deepfakebench"
if $use_preprocessed; then
    tmp_dir="$(mktemp -d)"
    python scripts/preprocess_data.py --image "$image" --output "$tmp_dir/aligned.png"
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
run_model effort python scripts/test_dfb.py \
    --detector_path training/config/detector/effort.yaml \
    --weights_path training/weights/effort_clip_L14_trainOn_FaceForensic.pth \
    --image "$image"
run_model ucf python scripts/test_dfb.py \
    --detector_path training/config/detector/ucf.yaml \
    --weights_path training/weights/ucf_best.pth \
    --image "$image"

conda activate "$env_parent/gend"
run_model gend_pe python scripts/test_gend.py --model PE --image "$image"
run_model gend_clip python scripts/test_gend.py --model CLIP --image "$image"
