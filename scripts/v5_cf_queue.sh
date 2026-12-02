#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v5_cf_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 60)); done; }
if [ "$M" = 15 ]; then CFG=configs/confirm_c_1p5b.yaml; TR=results/behavioral/confirm_c_1p5b_trajs.jsonl; NEED=9000
else CFG=configs/confirm_c_7b.yaml; TR=results/behavioral/confirm_c_7b_trajs.jsonl; NEED=19500; fi
AT=results/prefix_sufficiency/confirm_c_${M}_native.jsonl
for a in $(seq 1 150); do
  wait_free $NEED; log "START cf (attempt $a)"
  $PY scripts/80_counterfactual_answer_donor.py --config $CFG --trajectories $TR --prefix-atlas $AT --k 8 --answer-steps 256 \
     --max-pairs 80 --resume --out results/interventions/confirm_v5_cf_${M}.jsonl >> logs/v5_cf_${M}.out 2>&1 && { log "DONE cf"; break; }
  log "FAIL cf; retry"; sleep $((120 + RANDOM % 60))
done
log "queue complete"
