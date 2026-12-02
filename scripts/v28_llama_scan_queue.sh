#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/v28_scan.log; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
log "waiting for the GPQA-8B masking queue"
until grep -q "queue complete" <(tail -1 logs/v24_fix.log) && ! pgrep -f v24_fix_queue > /dev/null; do sleep 300; done
O=results/interventions/l8scan
B="--config configs/confirm_c_llama8b.yaml --trajectories results/behavioral/confirm_c_l8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/confirm_c_l8_native.jsonl --k 4 --gap 32 --max-pairs 150 --resume"
step() { name=$1; shift
  for a in 1 2 3; do
    wait_resources 26000 24; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v28_scan_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 200
  done; log "GIVE UP $name"; return 1; }
step M0 $PY scripts/75_persistence_mechanism.py $B --layers 14-15 --conditions M0 --out ${O}_M0.jsonl || exit 1
for L in 6-7 10-11 13-14 16-17 19-20 23-24 27-31; do
  step L$L $PY scripts/75_persistence_mechanism.py $B --layers $L --conditions M1 --out ${O}_L$L.jsonl
done
$PY scripts/136_scan_analysis.py $O > results/meta/revision/v28_llama_scan.txt 2>&1
log "queue complete"
