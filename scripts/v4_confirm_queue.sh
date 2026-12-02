#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v4_confirm_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 60)); done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 150); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v4_confirm_${M}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((120 + RANDOM % 60)); done; log "GIVE UP $name"; return 1; }
if [ "$M" = 15 ]; then
  CFG=configs/confirm_c_1p5b.yaml; TR=results/behavioral/confirm_c_1p5b_trajs.jsonl; BASIS=artifacts/answer_basis.npz; NEED=9000
else
  CFG=configs/confirm_c_7b.yaml; TR=results/behavioral/confirm_c_7b_trajs.jsonl; BASIS=artifacts/answer_basis_7b.npz; NEED=19500
fi
AT=results/prefix_sufficiency/confirm_c_${M}_native.jsonl
cat results/prefix_sufficiency/confirm_c_${M}_native_shard*.jsonl > $AT
log "atlas merged: $(wc -l < $AT) rows"
C="--config $CFG --trajectories $TR --prefix-atlas $AT --answer-basis $BASIS --k 8 --gap 32 --max-pairs 80 --resume"
step L13-14 $NEED $PY scripts/57_rescue_matrix_v3.py $C --layers 13-14 --conditions M0,M1,C1,C4,C2,C5,M4,M2,C1d,C1p \
  --pairs-out results/interventions/pairs_v4_${M}.jsonl --out results/interventions/confirm_v4_${M}_L13-14.jsonl
step L20-27 $NEED $PY scripts/57_rescue_matrix_v3.py $C --layers 20-27 --conditions M0,M1 \
  --pairs-out results/interventions/pairs_v4_${M}_L20-27.jsonl --out results/interventions/confirm_v4_${M}_L20-27.jsonl
log "queue complete"
