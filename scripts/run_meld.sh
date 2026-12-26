#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-data}"
OUTPUT_DIR="${OUTPUT_DIR:-results/meld}"
FEATURE_SET="${FEATURE_SET:-wavlm_clip}"
MELD_SPLIT="${MELD_SPLIT:-MELD-F}"

for SEED in 42 43 44 45 46; do
  python scripts/train.py \
    --dataset MELD \
    --meld-split "${MELD_SPLIT}" \
    --feature-set "${FEATURE_SET}" \
    --data-dir "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --placement gate \
    --bias-mode both \
    --seed "${SEED}" \
    --save-ckpt \
    --save-dialogues
done
