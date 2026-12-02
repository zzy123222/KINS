#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v3_queue4_$Q.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep 60; done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 40); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q4_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 120; done; log "GIVE UP $name"; }
C15="--config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl --answer-basis artifacts/answer_basis.npz"
if [ "$Q" = D1 ]; then
  for L in 13-19 20-27 24-27; do
    step l${L}_gap32 10000 $PY scripts/57_rescue_matrix_v3.py $C15 --layers $L --k 4 --gap 32 --resume --conditions M0,M1,C1,C2 \
      --pairs-out results/interventions/pairs_v3_1p5b_L${L}_gap32.jsonl --out results/interventions/rescue_matrix_v3_1p5b_L${L}_gap32.jsonl
    $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_L${L}_gap32.jsonl >> logs/v3q4_l${L}_analysis.log 2>&1
  done
else
  for G in 32 128; do
    step 7b_blk_gap$G 28000 $PY scripts/57_rescue_matrix_v3.py --layers 13-27 --k 4 --gap $G --resume --conditions M0,M1,M4,C1,C2,C5 \
      --pairs-out results/interventions/pairs_v3_7b_blk_gap$G.jsonl --out results/interventions/rescue_matrix_v3_7b_blk_gap$G.jsonl
    $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7b_blk_gap$G.jsonl >> logs/v3q4_7b_blk_gap${G}_analysis.log 2>&1
  done
fi
log "queue $Q complete"
