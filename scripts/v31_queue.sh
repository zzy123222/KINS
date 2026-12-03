#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=$1; LOG=logs/v31_$M.log; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = r7 ]; then CFG=configs/confirm_c_7b.yaml; TR=results/behavioral/confirm_c_7b_trajs.jsonl; AT=results/prefix_sufficiency/confirm_c_7_native.jsonl; MID=20; G=22000
else CFG=configs/confirm_c_qwen3_4b.yaml; TR=results/behavioral/confirm_f_q4_trajs.jsonl; TRB=results/behavioral/confirm_c_q4_trajs.jsonl; AT=results/prefix_sufficiency/confirm_c_q4_native.jsonl; MID=22; G=16000; fi
step() { name=$1; shift
  for a in 1 2 3; do
    wait_resources $G 24; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v31_${M}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 200
  done; log "GIVE UP $name"; return 1; }
[ "$M" = r7 ] && step audit $PY scripts/144_kv_audit.py --config $CFG --trajectories $TR --n 5 --out results/meta/revision/kv_audit_r7.json
step strict $PY scripts/143_strict_mask.py --config $CFG --trajectories $TR --max-n 120 --resume --out results/interventions/confirm_v31_strict_$M.jsonl \
  --other results/interventions/confirm_v31_strict_${M}_rev.jsonl
step loeq $PY scripts/137_insertion_kv.py --config $CFG --trajectories ${TRB:-$TR} --prefix-atlas $AT --mid $MID --max-n 100 --resume --conds A_KVloeq \
  --out results/interventions/confirm_v31_loeq_$M.jsonl
log "queue complete"
