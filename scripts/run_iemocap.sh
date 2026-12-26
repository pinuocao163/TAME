#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-data}"
OUTPUT_DIR="${OUTPUT_DIR:-results/iemocap}"
FEATURE_SET="${FEATURE_SET:-wavlm_clip}"

for SEED in 42 43 44 45 46; do
  TEXT_ARGS=()
  if [[ -n "${TEXT_FEATURES_TEMPLATE:-}" ]]; then
    TEXT_ARGS=(--text-features "${TEXT_FEATURES_TEMPLATE//\{seed\}/$SEED}")
  fi
  python scripts/train.py \
    --dataset IEMOCAP \
    --feature-set "${FEATURE_SET}" \
    --data-dir "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --placement gate \
    --bias-mode both \
    --seed "${SEED}" \
    "${TEXT_ARGS[@]}" \
    --save-ckpt \
    --save-dialogues
done
