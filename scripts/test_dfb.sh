#!/bin/bash
#PBS -l select=1:ncpus=4:mem=16gb:ngpus=1:gpu_mem=16gb:scratch_local=20gb
#PBS -l walltime=08:00:00
: "${CONDA_PREFIX:?Activate an environment before running qsub -V}"
export PATH="$CONDA_PREFIX/bin:$PATH"

set -e

cd "${PBS_O_WORKDIR:-$(dirname "$0")/..}"

for detector in effort ucf; do
    if [[ "$detector" == "effort" ]]; then
        weights="training/weights/effort_clip_L14_trainOn_FaceForensic.pth"
    else
        weights="training/weights/ucf_best.pth"
    fi

    for json in data_json/*.json; do
        [[ -f "$json" ]] || continue
        dataset=$(basename "$json" .json)

        case "$dataset" in
            DeepFakeFace|HiDF)
                base="$dataset"
                variant="clean"
                ;;
            DeepFakeFace_*|HiDF_*)
                base="${dataset%%_*}"
                variant="${dataset#*_}"
                ;;
            *) continue ;;
        esac

        output="results/models/$detector/$base/$variant"
        if [[ -s "$output/predictions.csv" && -s "$output/metrics.json" ]]; then
            echo "Skipping $detector / $dataset"
            continue
        fi

        echo "=== $detector / $dataset ==="

        python scripts/test_dfb.py \
            --detector_path "training/config/detector/$detector.yaml" \
            --weights_path "$weights" \
            --test_dataset "$dataset"
    done
done
