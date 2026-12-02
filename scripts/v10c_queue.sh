#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v10c_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 15 ]; then CFG=configs/confirm_c_1p5b.yaml; TR=results/behavioral/confirm_c_1p5b_trajs.jsonl; GPU=10000; RAM=8
else CFG=configs/confirm_c_7b.yaml; TR=results/behavioral/confirm_c_7b_trajs.jsonl; GPU=24000; RAM=20; fi
for a in $(seq 1 150); do
  wait_resources $GPU $RAM; log "START tmpl (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/92_answer_insertion.py --config $CFG --trajectories $TR --prefix-atlas results/prefix_sufficiency/confirm_c_${M}_native.jsonl \
     --templates --max-n 100 --resume --out results/interventions/confirm_v10_tmpl_${M}.jsonl >> logs/v10c_${M}.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep $((150 + RANDOM % 60))
done
$PY scripts/95_confirm_v10.py results/interventions/confirm_v10_tmpl_${M}.jsonl > results/interventions/confirm_v10_analysis_${M}.txt 2>&1
log "queue complete"
