#!/usr/bin/env bash
set -euo pipefail

# Use all CPUs and GPU 0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$(nproc)}
export CUDA_MEM_FRACTION=${CUDA_MEM_FRACTION:-0.85}

DATASET_PATH=${1:-tests/test_data/imgs}   # default dataset path
MODEL=${2:-yolo}
REX_OUTPUT=${3:-results}
REX_SCRIPT=${4:-yolo.py}
NUM_IMAGES=${5:-1000}
OUTPUT_DIR=${6:-attack}
MAX_WORKERS=${7:-$(nproc)}
RUN_DATASET_INFO="--dataset-info "${DATASET_PATH}/predictions_info_${MODEL}.csv""

# check if dataset path exists and dataset info file exists
if [[ ! -d "$DATASET_PATH" ]]; then
  echo "Error: Dataset path '$DATASET_PATH' does not exist."
  exit 1
fi
if [[ ! -f "${DATASET_PATH}/predictions_info.csv" ]]; then
  RUN_DATASET_INFO="--run-dataset-info"
  echo "Warning: Dataset info file '${DATASET_PATH}/predictions_info.csv' does not exist. It will be generated."
fi

echo "Running ReX analysis:"
echo " dataset: $DATASET_PATH"
echo " model: $MODEL"
echo " num_images: $NUM_IMAGES"
echo " max_workers: $MAX_WORKERS"
echo " using GPU(s): $CUDA_VISIBLE_DEVICES"

python -m scripts.run_pipeline \
  --dataset-path "$DATASET_PATH" \
  $RUN_DATASET_INFO \
  --model "$MODEL" \
  --rex-output "$REX_OUTPUT" \
  --rex-script "$REX_SCRIPT" \
  --analyse \
  --num-images "$NUM_IMAGES" \
  --output-dir "$OUTPUT_DIR" \
  --max-workers "$MAX_WORKERS"

#python -m scripts.run_pipeline --dataset-path /mnt/data/Documents/coco/test2017/ --dataset-info  /mnt/data/Documents/coco/test2017/predictions_info_fasterrcnn.csv --model fasterrcnn --output-dir attack_rcnn --extract-method noise_targeted --rex-output fixed-results-fasterrcnn/ --rex-script /mnt/data/Documents/ReX/scripts/fasterrcnn.py --max-workers 1 --run-attacks