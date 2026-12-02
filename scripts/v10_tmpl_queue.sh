#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v10_tmpl_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 15 ]; then C="--config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl"; GPU=10000; RAM=8
else C="--config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b2_trajs.jsonl --prefix-atlas results/prefix_sufficiency/pool7b2_native.jsonl"; GPU=24000; RAM=20; fi
for a in $(seq 1 150); do
  wait_resources $GPU $RAM; log "START tmpl (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/92_answer_insertion.py $C --templates --max-n 100 --resume --out results/interventions/insert_templates_${M}.jsonl >> logs/v10_tmpl_${M}.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep $((150 + RANDOM % 60))
done
log "queue complete"
