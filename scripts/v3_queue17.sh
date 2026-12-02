#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v3_queue17.log
for a in $(seq 1 100); do
  while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge 7000 ] && break; sleep $((60 + RANDOM % 40)); done
  echo "[$(date '+%F %T')] START base_on_distill_native (attempt $a)" >> $LOG
  $PY scripts/04_extract_activations.py --config configs/base_qwen25math_1p5b.yaml --trajectories results/behavioral/confirm_b_trajs.jsonl \
     --prefix-atlas results/prefix_sufficiency/confirm_b_native.jsonl --outdir artifacts/activations/base_on_distill_native --layers all >> logs/v3q17.log 2>&1 \
     && { echo "[$(date '+%F %T')] DONE" >> $LOG; exit 0; }
  echo "[$(date '+%F %T')] FAIL; retry" >> $LOG; sleep 90
done
