#!/usr/bin/env bash
# Full pipeline runner: teacher gen x2 -> datasets x2 -> QLoRA x2 -> eval.
# Everything is resume-safe; re-running skips completed teacher outputs.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[1/6] teacher r1 ($(date +%H:%M))"
python3 scripts/gen_teacher.py deepseek-r1:8b teacher_r1

echo "[2/6] teacher llama ($(date +%H:%M))"
python3 scripts/gen_teacher.py llama3.1:8b teacher_llama

echo "[3/6] datasets ($(date +%H:%M))"
python3 scripts/prepare_data.py teacher_r1 mlx_r1
python3 scripts/prepare_data.py teacher_llama mlx_llama

echo "[4/6] train student r1 ($(date +%H:%M))"
DATA_DIR="$PWD/data/mlx_r1" ADAPTER_DIR=adapters_r1_seed42 bash scripts/train.sh

echo "[5/6] train student llama ($(date +%H:%M))"
DATA_DIR="$PWD/data/mlx_llama" ADAPTER_DIR=adapters_llama_seed42 bash scripts/train.sh

echo "[6/6] evaluate ($(date +%H:%M))"
uv run python scripts/evaluate.py --adapter adapters_r1_seed42 --data mlx_r1 --arms student,base,fewshot
mv results/eval_student.json results/eval_student_r1.json 2>/dev/null || true
mv results/summaries_for_judge.jsonl results/summaries_r1_arms.jsonl 2>/dev/null || true
uv run python scripts/evaluate.py --adapter adapters_llama_seed42 --data mlx_llama --arms student
mv results/eval_student.json results/eval_student_llama.json 2>/dev/null || true
mv results/summaries_for_judge.jsonl results/summaries_llama_student.jsonl 2>/dev/null || true

echo "PIPELINE DONE ($(date +%H:%M))"
