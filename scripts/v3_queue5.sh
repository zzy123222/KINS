#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v3_queue5_$Q.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep 60; done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 40); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q5_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 120; done; log "GIVE UP $name"; }
C15="--config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl --answer-basis artifacts/answer_basis.npz"
C7="--config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b_trajs.jsonl --prefix-atlas results/prefix_sufficiency/pool7b_native.jsonl --answer-basis artifacts/answer_basis_7b.npz"
if [ "$Q" = E1 ]; then
  for OFF in 64 256 512; do
    step off${OFF} 9000 $PY scripts/57_rescue_matrix_v3.py $C15 --layers 13-19 --k 4 --gap 32 --donor-offset $OFF --resume --conditions M0,M1,C1 \
      --pairs-out results/interventions/pairs_v3_1p5b_off${OFF}.jsonl --out results/interventions/rescue_matrix_v3_1p5b_L13-19_gap32_off${OFF}.jsonl
    $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_L13-19_gap32_off${OFF}.jsonl >> logs/v3q5_off${OFF}_analysis.log 2>&1
  done
else
  for L in 13-19 20-27; do
    step 7bpool_L${L} 24000 $PY scripts/57_rescue_matrix_v3.py $C7 --layers $L --k 4 --gap 32 --max-pairs 80 --resume --conditions M0,M1,C1,C2 \
      --pairs-out results/interventions/pairs_v3_7bpool_L${L}.jsonl --out results/interventions/rescue_matrix_v3_7bpool_L${L}_gap32.jsonl
    $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7bpool_L${L}_gap32.jsonl >> logs/v3q5_7bpool_L${L}_analysis.log 2>&1
  done
fi
log "queue $Q complete"
