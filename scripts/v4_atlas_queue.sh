#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; S=$2; LOG=logs/v4_atlas_${M}_${S}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 90)); done; }
if [ "$M" = 15 ]; then CFG=configs/confirm_c_1p5b.yaml; NEED=6000; else CFG=configs/confirm_c_7b.yaml; NEED=17000; fi
TR=results/behavioral/confirm_c_${M}_cand_shard${S}.jsonl
OUT=results/prefix_sufficiency/confirm_c_${M}_native_shard${S}.jsonl
for a in $(seq 1 200); do
  wait_free $NEED; log "START atlas (attempt $a)"
  $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $TR --cue native --rollout-mode cached --densify-gray --resume --out $OUT >> logs/v4_atlas_${M}_${S}.out 2>&1 && { log "DONE atlas"; exit 0; }
  log "FAIL atlas; retry"; sleep $((120 + RANDOM % 120))
done
log "GIVE UP"
