#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v3_gap_queue.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep 90; done; }
for G in 32 128; do
  for attempt in $(seq 1 20); do
    wait_free 6000
    log "START gap$G (attempt $attempt)"
    $PY scripts/57_rescue_matrix_v3.py --config configs/discovery_a_r1_qwen_1_5b.yaml \
      --trajectories results/behavioral/paper2_all8_trajs.jsonl --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl \
      --answer-basis artifacts/answer_basis.npz --layers 19 --k 8 --gap $G --resume \
      --conditions M0,M1,M1i,M4,C1,C2,C4,C5,NC \
      --pairs-out results/interventions/pairs_v3_1p5b_gap$G.jsonl \
      --out results/interventions/rescue_matrix_v3_1p5b_L19_gap$G.jsonl >> logs/v3_gap$G.log 2>&1 && break
    log "FAIL gap$G; retry"; sleep 240
  done
  $PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_1p5b_L19_gap$G.jsonl >> logs/v3_gap${G}_analysis.log 2>&1
  log "DONE gap$G"
done
log "gap queue complete"
