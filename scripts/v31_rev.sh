#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/v31_q4rev.log; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
until grep -q "queue complete" logs/v31_r7.log 2>/dev/null; do sleep 120; done
for a in 1 2 3; do
  wait_resources 16000 24; log "START q4 reverse (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/143_strict_mask.py --config configs/confirm_c_qwen3_4b.yaml --trajectories results/behavioral/confirm_f_q4_trajs.jsonl --max-n 120 --resume \
    --reverse --other results/interventions/confirm_v31_strict_q4.jsonl --out results/interventions/confirm_v31_strict_q4_rev.jsonl >> logs/v31_q4rev.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep 200
done
log "queue complete"
