#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=$1; N=$2
LOG=logs/v3_queue3_$S.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep 45; done; }
for a in $(seq 1 60); do
  wait_free 5500; log "START shard $S/$N (attempt $a)"
  $PY scripts/62_extend_budget.py --shard $S --nshards $N --extra 4096 --k 2 --n-high 60 --n-low 60 --resume \
      --out results/behavioral/extend_budget_1p5b_s$S.jsonl >> logs/v3q3_$S.log 2>&1 && { log "DONE shard $S"; exit 0; }
  log "FAIL shard $S; retry"; sleep 90
done
