#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/v24_fix.log; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
for a in 1 2 3; do
  wait_resources 28000 24; log "START gpqa_maskall_q8 chunked (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/84_answer_mask_necessity.py --config configs/gpqa_qwen3_8b.yaml --trajectories results/behavioral/gpqa_q8_trajs.jsonl \
    --anchor last --mask-all --max-n 150 --k-chunk 2 --resume --out results/interventions/confirm_v24_maskall_gpqa_q8.jsonl >> logs/v24_fix_maskall_q8.out 2>&1 \
    && { log "DONE gpqa_maskall_q8"; break; }
  log "FAIL; retry"; sleep 200
done
$PY scripts/134_confirm_v24_v27.py > results/meta/revision/v24_v27_analysis_fix.txt 2>&1
log "queue complete"
