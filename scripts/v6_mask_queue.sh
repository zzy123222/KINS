#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v6_mask_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 60)); done; }
if [ "$M" = 15 ]; then C="--config configs/confirm_c_1p5b.yaml --trajectories results/behavioral/confirm_c_1p5b_trajs.jsonl"; NEED=8000
else C="--config configs/confirm_c_7b.yaml --trajectories results/behavioral/confirm_c_7b_trajs.jsonl"; NEED=26000; fi
for a in $(seq 1 150); do
  wait_free $NEED; log "START mask (attempt $a)"
  $PY scripts/84_answer_mask_necessity.py $C --max-n 150 --resume --out results/interventions/confirm_v6_mask_${M}.jsonl >> logs/v6_mask_${M}.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep 120
done
log "queue complete"
