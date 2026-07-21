#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[1/3] train student r1 ($(date +%H:%M))"
DATA_DIR="$PWD/data/mlx_r1" ADAPTER_DIR=adapters_r1_seed42 bash scripts/train.sh
echo "[2/3] train student llama ($(date +%H:%M))"
DATA_DIR="$PWD/data/mlx_llama" ADAPTER_DIR=adapters_llama_seed42 bash scripts/train.sh
echo "[3/3] evaluate ($(date +%H:%M))"
uv run python scripts/evaluate.py --adapter adapters_r1_seed42 --data mlx_r1 --arms student,base,fewshot
mv results/eval_student.json results/eval_student_r1.json 2>/dev/null || true
mv results/summaries_for_judge.jsonl results/summaries_r1_arms.jsonl 2>/dev/null || true
uv run python scripts/evaluate.py --adapter adapters_llama_seed42 --data mlx_llama --arms student
mv results/eval_student.json results/eval_student_llama.json 2>/dev/null || true
mv results/summaries_for_judge.jsonl results/summaries_llama_student.jsonl 2>/dev/null || true
echo "RETRAIN DONE ($(date +%H:%M))"
