#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=$1; LOG=logs/v3_queue15_$S.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 60)); done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 200); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q15_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((120 + RANDOM % 120)); done; log "GIVE UP $name"; }
CFG=configs/sentinel_7b_B2.yaml
PR=data/processed/confirm_b_shard$S.jsonl
TR=results/behavioral/sentinel7bB2_shard${S}_trajs.jsonl
AT=results/prefix_sufficiency/sentinel7bB2_shard${S}_native.jsonl
step gen$S 17500 $PY scripts/02_generate_natural_traces.py --config $CFG --problems $PR --out $TR --resume
step atlas$S 17500 $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $TR --cue native --rollout-mode cached --densify-gray --resume --out $AT
log "queue $S complete"
