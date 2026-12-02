#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v7_route_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 15 ]; then CFG=configs/confirm_c_1p5b.yaml; TR=results/behavioral/confirm_c_1p5b_trajs.jsonl; GPU=9000; RAM=8
else CFG=configs/confirm_c_7b.yaml; TR=results/behavioral/confirm_c_7b_trajs.jsonl; GPU=20000; RAM=20; fi
for a in $(seq 1 150); do
  wait_resources $GPU $RAM; log "START route (attempt $a; RAM avail $(mem_avail_gb) GB, GPU free $(gpu_free_mb) MB)"
  $PY scripts/75_persistence_mechanism.py --config $CFG --trajectories $TR --prefix-atlas results/prefix_sufficiency/confirm_c_${M}_native.jsonl \
    --max-pairs 80 --k 8 --resume --conditions M0,M1,KVwin,KVgap,KVwinLo,KVwinHi,KVwinK,KVwinV \
    --out results/interventions/confirm_v7_route_${M}.jsonl >> logs/v7_route_${M}.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep $((120 + RANDOM % 60))
done
log "queue complete"
