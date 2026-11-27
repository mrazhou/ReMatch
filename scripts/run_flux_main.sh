#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="${HF_HOME:-./cache}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python scripts/benchmark_flux.py \
  --model "${MODEL_NAME:-black-forest-labs/FLUX.1-dev}" \
  --caption-json "${CAPTION_JSON:-./coco/annotations/captions_val2017.json}" \
  --output-dir "${OUTPUT_DIR:-outputs/flux_main_rematch}" \
  --num-samples "${NUM_SAMPLES:-5000}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --steps "${STEPS:-20}" \
  --guidance-scale "${GUIDANCE_SCALE:-3.5}" \
  --ratio "${RATIO:-0.4}" \
  --merge-time "${MERGE_TIME:-2}" \
  --cache-time "${CACHE_TIME:-4}" \
  --seed "${SEED:-42}" \
  --save-images \
  "$@"
