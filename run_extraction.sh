#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$(nproc)}
export CUDA_MEM_FRACTION=${CUDA_MEM_FRACTION:-0.95}

DATASET_PATH=${1:-tests/test_data/imgs}
MODEL=${2:-yolo}
OUTPUT_DIR=${3:-results}
EXTRACT_METHOD=${4:-greedy}   # choose: noise, noise_targeted, greedy, mixture_of_gaussian
NUM_IMAGES=${5:-1000}
REX_OUTPUT=${6:-""}
REX_SCRIPT=${7:-""}
MAX_WORKERS=${8:-$(nproc)}

# make sure REX_OUTPUT and REX_SCRIPT are provided
if [[ -z "$REX_OUTPUT" || -z "$REX_SCRIPT" ]]; then
  echo "Error: REX_OUTPUT and REX_SCRIPT must be provided."
  echo "Usage: $0 [DATASET_PATH] [MODEL] [OUTPUT_DIR] [EXTRACT_METHOD] [NUM_IMAGES] [MAX_WORKERS] [REX_OUTPUT] [REX_SCRIPT]"
  exit 1
fi

DATASET_INFO="${DATASET_PATH}/predictions_info_${MODEL}.csv"

if [[ "$MODEL" == "yolo" ]]; then
  DATASET_INFO="${DATASET_PATH}/predictions_info.csv"
fi

echo "Running extraction/attacks:"
echo " dataset: $DATASET_PATH"
echo " model: $MODEL"
echo " extract_method: $EXTRACT_METHOD"
echo " num_images: $NUM_IMAGES"
echo " max_workers: $MAX_WORKERS"
echo " using GPU(s): $CUDA_VISIBLE_DEVICES"

python -m scripts.run_pipeline \
  --dataset-path "$DATASET_PATH" \
  --dataset-info "$DATASET_INFO" \
  --rex-output "$REX_OUTPUT" \
  --rex-script "$REX_SCRIPT" \
  --model "$MODEL" \
  --run-attacks \
  --extract-method "$EXTRACT_METHOD" \
  --output-dir "$OUTPUT_DIR" \
  --num-images "$NUM_IMAGES" \
  --max-workers "$MAX_WORKERS"
