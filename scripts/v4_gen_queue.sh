#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v4_gen_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 90)); done; }
if [ "$M" = 15 ]; then CFG=configs/confirm_c_1p5b.yaml; NEED=9000; OUT=results/behavioral/confirm_c_1p5b_trajs.jsonl
else CFG=configs/confirm_c_7b.yaml; NEED=20000; OUT=results/behavioral/confirm_c_7b_trajs.jsonl; fi
for a in $(seq 1 200); do
  wait_free $NEED; log "START gen (attempt $a)"
  $PY scripts/02b_generate_batched.py --config $CFG --problems data/processed/confirm_c_problems.jsonl --out $OUT --resume >> logs/v4_gen_${M}.out 2>&1 && { log "DONE gen"; exit 0; }
  log "FAIL gen; retry"; sleep $((120 + RANDOM % 120))
done
log "GIVE UP"
