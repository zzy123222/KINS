#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; S=${2:-0}; LOG=logs/v3_queue6_$Q$S.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep 60; done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 60); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q6_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 100; done; log "GIVE UP $name"; }
C15="--config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl --answer-basis artifacts/answer_basis.npz"
if [ "$Q" = F1 ]; then
  step ext7b_s$S 19500 $PY scripts/62_extend_budget.py --config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b_trajs.jsonl \
    --classes results/behavioral/pool7b_classes_legacy.csv --extra 4096 --k 2 --n-high 34 --n-low 40 --shard $S --nshards 2 --resume \
    --out results/behavioral/extend_budget_7b_s$S.jsonl
else
  for L in 13-15 16-19 15-19 13-17; do
    step l${L} 9000 $PY scripts/57_rescue_matrix_v3.py $C15 --layers $L --k 4 --gap 32 --resume --conditions M0,M1,C1 \
      --pairs-out results/interventions/pairs_v3_1p5b_L${L}_gap32.jsonl --out results/interventions/rescue_matrix_v3_1p5b_L${L}_gap32.jsonl
    $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_L${L}_gap32.jsonl >> logs/v3q6_l${L}_analysis.log 2>&1
  done
fi
log "queue $Q$S complete"
