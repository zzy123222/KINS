#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v5_mech3.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 60)); done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 150); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v5_mech3_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((120 + RANDOM % 60)); done; log "GIVE UP $name"; return 1; }
C15="--config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl"
C7="--config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b2_trajs.jsonl --prefix-atlas results/prefix_sufficiency/pool7b2_native.jsonl"
step m3_15 7000 $PY scripts/75_persistence_mechanism.py $C15 --k 4 --resume --conditions M0,M1,KVwinL14,KVwinL15,KVwinL16,KVwinL17,KVwinL18,KVwinL19,KVwinH0,KVwinH1 --out results/interventions/mech_1p5b_L13-14_gap32.jsonl
step m3_7 19500 $PY scripts/75_persistence_mechanism.py $C7 --max-pairs 150 --k 4 --resume --conditions M0,M1,KVwinL14,KVwinL15,KVwinL16,KVwinL17,KVwinL18,KVwinL19,KVwinH0,KVwinH1,KVwinH2,KVwinH3 --out results/interventions/mech_7bbig_L13-14_gap32.jsonl
log "queue complete"
