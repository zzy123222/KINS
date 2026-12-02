#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v3_queue10_$Q.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 40)); done; }
if [ "$Q" = BASE ]; then
  CFG=configs/base_qwen25math_1p5b.yaml; TR=results/behavioral/base_qwen25math_confirmB_trajs.jsonl; OUT=results/prefix_sufficiency/base_qwen25math_confirmB_nl.jsonl
else
  CFG=configs/discovery_a_r1_qwen_1_5b.yaml; TR=results/behavioral/confirm_b_trajs.jsonl; OUT=results/prefix_sufficiency/confirm_b_nl.jsonl
fi
for a in $(seq 1 60); do
  wait_free 7000; log "START atlas_$Q (attempt $a)"
  $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $TR --cue nl --rollout-mode cached --resume --out $OUT >> logs/v3q10_$Q.log 2>&1 \
    && { log "DONE atlas_$Q"; exit 0; }
  log "FAIL atlas_$Q; retry"; sleep $((90 + RANDOM % 60))
done
log "GIVE UP"
