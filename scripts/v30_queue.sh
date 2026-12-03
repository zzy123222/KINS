#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=$1; LOG=logs/v30_$M.log; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = r7 ]; then CFG=configs/confirm_c_7b.yaml; TR=results/behavioral/confirm_c_7b_trajs.jsonl; AT=results/prefix_sufficiency/confirm_c_7_native.jsonl; MID=20; G=22000
else CFG=configs/confirm_c_qwen3_4b.yaml; TR=results/behavioral/confirm_c_q4_trajs.jsonl; AT=results/prefix_sufficiency/confirm_c_q4_native.jsonl; MID=22; G=16000; fi
for a in 1 2 3; do
  wait_resources $G 24; log "START v30_$M (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/137_insertion_kv.py --config $CFG --trajectories $TR --prefix-atlas $AT --mid $MID --max-n 100 --resume \
    --out results/interventions/confirm_v30_inskv_$M.jsonl >> logs/v30_$M.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep 200
done
$PY scripts/138_confirm_v30.py > results/meta/revision/v30_analysis.txt 2>&1
log "queue complete"
