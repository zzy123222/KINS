#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v3_queue9.log
for a in $(seq 1 60); do
  while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge 7000 ] && break; sleep $((60 + RANDOM % 40)); done
  echo "[$(date '+%F %T')] START base_gen (attempt $a)" >> $LOG
  $PY scripts/02_generate_natural_traces.py --config configs/base_qwen25math_1p5b.yaml --problems data/processed/confirm_b_problems.jsonl \
     --out results/behavioral/base_qwen25math_confirmB_trajs.jsonl --resume >> logs/v3q9_base_gen.log 2>&1 && { echo "[$(date '+%F %T')] DONE" >> $LOG; exit 0; }
  echo "[$(date '+%F %T')] FAIL; retry" >> $LOG; sleep 120
done
