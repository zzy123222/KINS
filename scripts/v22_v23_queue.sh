#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v22_$Q.log; O=results/interventions
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
step() { name=$1; gpu=$2; ram=$3; shift 3
  for a in $(seq 1 6); do
    wait_resources $gpu $ram; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v22_${Q}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
if [ "$Q" = A ]; then
  step v22_r7 22000 20 $PY scripts/92_answer_insertion.py --config configs/confirm_c_7b.yaml --trajectories results/behavioral/confirm_c_7b_trajs.jsonl \
    --prefix-atlas results/prefix_sufficiency/confirm_c_7_native.jsonl --max-n 100 --commit-set --resume --out $O/confirm_v22_commit_r7.jsonl
  step v23_q8 28000 24 $PY scripts/129_extend_budget.py --config configs/confirm_c_qwen3_8b.yaml --trajectories results/behavioral/confirm_f_q8_trajs.jsonl \
    --v18 $O/confirm_v18_self_q8.jsonl --resume --out $O/confirm_v23_long_q8.jsonl
else
  step v22_q4 16000 14 $PY scripts/92_answer_insertion.py --config configs/confirm_c_qwen3_4b.yaml --trajectories results/behavioral/confirm_c_q4_trajs.jsonl \
    --prefix-atlas results/prefix_sufficiency/confirm_c_q4_native.jsonl --max-n 100 --commit-set --resume --out $O/confirm_v22_commit_q4.jsonl
  step v23_q4 20000 16 $PY scripts/129_extend_budget.py --config configs/confirm_c_qwen3_4b.yaml --trajectories results/behavioral/confirm_f_q4_trajs.jsonl \
    --v18 $O/confirm_v18_self_q4.jsonl --resume --out $O/confirm_v23_long_q4.jsonl
fi
log "queue complete"
