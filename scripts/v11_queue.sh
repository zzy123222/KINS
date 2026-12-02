#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v11_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 15 ]; then CFG=configs/confirm_c_1p5b.yaml; GPU=10000; RAM=8; else CFG=configs/confirm_c_7b.yaml; GPU=24000; RAM=20; fi
for a in $(seq 1 150); do
  wait_resources $GPU $RAM; log "START (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/92_answer_insertion.py --config $CFG --trajectories results/behavioral/confirm_de_${M}_trajs.jsonl --prefix-atlas results/prefix_sufficiency/confirm_de_${M}_native.jsonl \
     --max-n 150 --resume --out results/interventions/confirm_v11_insert_${M}.jsonl >> logs/v11_${M}.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep $((150 + RANDOM % 60))
done
$PY scripts/94_confirm_v9.py results/interventions/confirm_v11_insert_${M}.jsonl > results/interventions/confirm_v11_analysis_${M}.txt 2>&1
log "queue complete"
