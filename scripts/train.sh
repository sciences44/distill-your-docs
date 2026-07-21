#!/usr/bin/env bash
# QLoRA fine-tune Qwen3-0.6B on the teacher-enriched corpus (MLX, Mac-first).
# Mirrors the paper: LoRA rank 32 (via lora_parameters), response-only loss (--mask-prompt).
set -euo pipefail
MODEL="${MODEL:-mlx-community/Qwen3-0.6B-4bit}"
DATA_DIR="${DATA_DIR:-$(cd "$(dirname "$0")/.." && pwd)/data/mlx_r1}"
ADAPTER_DIR="${ADAPTER_DIR:-adapters_r1_seed${SEED:-42}}"
ITERS="${ITERS:-600}"
BATCH_SIZE="${BATCH_SIZE:-2}"
NUM_LAYERS="${NUM_LAYERS:-16}"
LR="${LR:-1e-5}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
SEED="${SEED:-42}"
mkdir -p "$ADAPTER_DIR"
uv run python -m mlx_lm lora \
  --model "$MODEL" --data "$DATA_DIR" --train \
  --iters "$ITERS" --batch-size "$BATCH_SIZE" --num-layers "$NUM_LAYERS" \
  --learning-rate "$LR" --max-seq-length "$MAX_SEQ_LEN" \
  --mask-prompt --grad-checkpoint --seed "$SEED" -c "$(dirname "$0")/lora_config.yaml" \
  --adapter-path "$ADAPTER_DIR"
echo "adapter -> $ADAPTER_DIR"
