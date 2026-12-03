#!/bin/bash
cd "$(dirname "$0")/.."
source scripts/_guard.sh
PY=${PY:-python}
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/v31_r7loeq.log; mkdir -p logs; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
for a in 1 2 3; do
  wait_resources 22000 24; log "START r7 loeq (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
  $PY scripts/137_insertion_kv.py --config configs/confirm_c_7b.yaml --trajectories results/behavioral/confirm_c_7b_trajs.jsonl \
    --prefix-atlas results/prefix_sufficiency/confirm_c_7_native.jsonl --mid 20 --max-n 100 --resume --conds A_KVloeq \
    --out results/interventions/confirm_v31_loeq_r7.jsonl >> logs/v31_r7loeq.out 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep 200
done
$PY scripts/145_confirm_v31.py > results/meta/revision/v31_analysis.txt 2>&1
$PY scripts/149_fig_v30.py
log "queue complete"
