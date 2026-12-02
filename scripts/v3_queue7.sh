#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v3_queue7_$Q.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 40)); done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 80); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q7_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((90 + RANDOM % 60)); done; log "GIVE UP $name"; }
C15="--config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl --answer-basis artifacts/answer_basis.npz"
C7="--config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b_trajs.jsonl --prefix-atlas results/prefix_sufficiency/pool7b_native.jsonl --answer-basis artifacts/answer_basis_7b.npz"
if [ "$Q" = G1 ]; then
  step g1_7b 19500 $PY scripts/57_rescue_matrix_v3.py $C7 --layers 13-19 --k 4 --gap 32 --max-pairs 80 --resume --conditions M0,M1,M4,M2,C1 \
    --pairs-out results/interventions/pairs_v3_7bpool_ans.jsonl --out results/interventions/rescue_matrix_v3_7bpool_L13-19_gap32_ans.jsonl
  $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7bpool_L13-19_gap32_ans.jsonl >> logs/v3q7_g1_analysis.log 2>&1
else
  step g2_15 9000 $PY scripts/57_rescue_matrix_v3.py $C15 --layers 13-19 --k 4 --gap 32 --resume --conditions M0,M1,M4,M2,C1 \
    --pairs-out results/interventions/pairs_v3_1p5b_ans.jsonl --out results/interventions/rescue_matrix_v3_1p5b_L13-19_gap32_ans.jsonl
  $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_L13-19_gap32_ans.jsonl >> logs/v3q7_g2_analysis.log 2>&1
fi
log "queue $Q complete"
