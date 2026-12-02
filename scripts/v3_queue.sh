#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p logs
LOG=logs/v3_queue.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }

wait_free() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge "$1" ] && return 0
    sleep 120
  done
}

run_step() {
  name=$1; need=$2; shift 2
  for attempt in $(seq 1 30); do
    wait_free $need
    log "START $name (attempt $attempt)"
    "$@" >> logs/v3_$name.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then log "DONE $name"; return 0; fi
    log "FAIL $name rc=$rc; retry after wait"
    sleep 300
  done
  log "GIVE UP $name"; return 1
}

log "queue start"
run_step smoke15 7000 $PY scripts/56_positive_controls_v3.py --config configs/discovery_a_r1_qwen_1_5b.yaml \
  --trajectories results/behavioral/confirm_b_trajs.jsonl --prefix-atlas results/prefix_sufficiency/confirm_b_native.jsonl \
  --direction-trajectories results/behavioral/discovery_a_trajs.jsonl --n-recipients 3 --k 2 --free-steps 64 \
  --steer-steps 32 --directions-out artifacts/v3_directions_1p5b_smoke.npz \
  --out results/interventions/positive_controls_v3_1p5b_smoke.jsonl --resume
$PY scripts/58_analyze_v3.py --runs results/interventions/positive_controls_v3_1p5b_smoke.jsonl --reps 999 >> logs/v3_smoke15.log 2>&1
run_step pc15 7000 $PY scripts/56_positive_controls_v3.py --config configs/discovery_a_r1_qwen_1_5b.yaml \
  --trajectories results/behavioral/confirm_b_trajs.jsonl --prefix-atlas results/prefix_sufficiency/confirm_b_native.jsonl \
  --direction-trajectories results/behavioral/discovery_a_trajs.jsonl --n-recipients 24 --k 4 \
  --directions-out artifacts/v3_directions_1p5b.npz --out results/interventions/positive_controls_v3_1p5b.jsonl --resume
$PY scripts/58_analyze_v3.py --runs results/interventions/positive_controls_v3_1p5b.jsonl >> logs/v3_pc15.log 2>&1
run_step matrix15_L19 7000 $PY scripts/57_rescue_matrix_v3.py --config configs/discovery_a_r1_qwen_1_5b.yaml \
  --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl \
  --answer-basis artifacts/answer_basis.npz --layers 19 --k 8 --resume \
  --pairs-out results/interventions/pairs_v3_1p5b.jsonl --out results/interventions/rescue_matrix_v3_1p5b_L19.jsonl
$PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_L19.jsonl >> logs/v3_matrix15_L19.log 2>&1
run_step pc7b 21000 $PY scripts/56_positive_controls_v3.py --n-recipients 24 --k 4 --resume
$PY scripts/58_analyze_v3.py --runs results/interventions/positive_controls_v3_7b.jsonl >> logs/v3_pc7b.log 2>&1
log "positive controls analysed"
run_step matrix7b_L19 21000 $PY scripts/57_rescue_matrix_v3.py --layers 19 --k 8 --resume \
  --out results/interventions/rescue_matrix_v3_7b_L19.jsonl
$PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7b_L19.jsonl >> logs/v3_matrix7b_L19.log 2>&1
run_step matrix7b_blk 21000 $PY scripts/57_rescue_matrix_v3.py --layers 13-27 --k 8 --resume \
  --out results/interventions/rescue_matrix_v3_7b_blk.jsonl
$PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7b_blk.jsonl >> logs/v3_matrix7b_blk.log 2>&1
log "queue complete"
