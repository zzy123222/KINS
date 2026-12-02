#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1
LOG=logs/v3_queue2_$Q.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep 60; done; }
step() {
  name=$1; need=$2; shift 2
  for a in $(seq 1 40); do
    wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q2_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 120
  done
  log "GIVE UP $name"
}
COND=M0,M1,M1i,M4,C1,C2,C4,C5,NC
if [ "$Q" = A ]; then
  for G in 32 128; do
    step 7b_gap$G 23000 $PY scripts/57_rescue_matrix_v3.py --layers 19 --k 4 --gap $G --resume --conditions $COND \
      --pairs-out results/interventions/pairs_v3_7b_gap$G.jsonl --out results/interventions/rescue_matrix_v3_7b_L19_gap$G.jsonl
    $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7b_L19_gap$G.jsonl >> logs/v3q2_7b_gap${G}_analysis.log 2>&1
  done
else
  for G in 32 128; do
    step blk15_gap$G 7000 $PY scripts/57_rescue_matrix_v3.py --config configs/discovery_a_r1_qwen_1_5b.yaml \
      --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl \
      --answer-basis artifacts/answer_basis.npz --layers 13-27 --k 4 --gap $G --resume --conditions M0,M1,M4,C1,C2,C5 \
      --pairs-out results/interventions/pairs_v3_1p5b_blk_gap$G.jsonl --out results/interventions/rescue_matrix_v3_1p5b_blk_gap$G.jsonl
    $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_blk_gap$G.jsonl >> logs/v3q2_blk15_gap${G}_analysis.log 2>&1
  done
fi
log "queue $Q complete"
