#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python scripts/train_trajectory_mask_expert.py \
    --mask-root "${DOMINO_DATA:-datasets/domino}/mask" --domino-release \
    --output-dir "${PREDICTOR_RUN:-runs/domino_mask_predictor}" \
    --history-len 4 --future-len 8 --frame-stride 4 --sample-stride 1 \
    --image-size 120 160 --mask-threshold 0.5 --base-channels 48 \
    --val-ratio 0.1 --seed 42 --epochs 20 --batch-size 256 \
    --learning-rate 1e-3 --weight-decay 1e-4 --grad-clip 1.0 \
    --bce-weight 1 --dice-weight 1 --save-every 1000 \
    --num-workers 2 --cache-videos --video-cache-size 512 --preload-videos \
    --amp --device cuda --no-wandb "$@"
