#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v19_q$M.log; O=results/interventions
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 8 ]; then G=26000; R=24; else G=15000; R=14; fi
for a in $(seq 1 6); do
  wait_resources $G $R; log "START (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/111_budget_forcing.py --config configs/confirm_c_qwen3_${M}b.yaml --trajectories results/behavioral/confirm_f_q${M}_trajs.jsonl \
    --v18 $O/confirm_v18_self_q$M.jsonl --resume --out $O/confirm_v19_budget_q$M.jsonl >> logs/v19_q$M.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep $((150 + RANDOM % 90))
done
$PY scripts/112_confirm_v19.py $O/confirm_v19_budget_q$M.jsonl > $O/confirm_v19_analysis_q$M.txt 2>&1
log "queue complete"
