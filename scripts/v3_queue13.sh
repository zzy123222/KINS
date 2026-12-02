#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v3_queue13_$Q.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 40)); done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 80); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q13_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((90 + RANDOM % 60)); done; log "GIVE UP $name"; }
C15="--config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl --answer-basis artifacts/answer_basis.npz"
C7="--config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b_trajs.jsonl --prefix-atlas results/prefix_sufficiency/pool7b_native.jsonl --answer-basis artifacts/answer_basis_7b.npz"
if [ "$Q" = J1 ]; then
  step j1_15 9000 $PY scripts/57_rescue_matrix_v3.py $C15 --layers 13-14 --k 4 --gap 32 --resume --conditions M0,M1,C1,C2,C4,C5 \
    --pairs-out results/interventions/pairs_v3_1p5b_ctl.jsonl --out results/interventions/rescue_matrix_v3_1p5b_L13-14_gap32_ctl.jsonl
  $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_L13-14_gap32_ctl.jsonl >> logs/v3q13_j1_analysis.log 2>&1
else
  step j2_7b 19500 $PY scripts/57_rescue_matrix_v3.py $C7 --layers 13-14 --k 4 --gap 32 --max-pairs 80 --resume --conditions M0,M1,C1,C2,C4,C5 \
    --pairs-out results/interventions/pairs_v3_7bpool_ctl.jsonl --out results/interventions/rescue_matrix_v3_7bpool_L13-14_gap32_ctl.jsonl
  $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7bpool_L13-14_gap32_ctl.jsonl >> logs/v3q13_j2_analysis.log 2>&1
fi
log "queue $Q complete"
