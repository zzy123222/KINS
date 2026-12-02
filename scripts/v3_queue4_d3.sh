#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v3_queue4_D3.log
for a in $(seq 1 40); do
  while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge 8000 ] && break; sleep 60; done
  echo "[$(date '+%F %T')] START l24-27_gap32 (attempt $a)" >> $LOG
  $PY scripts/57_rescue_matrix_v3.py --config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl \
    --prefix-atlas results/prefix_sufficiency/paper2_all8_native.jsonl --answer-basis artifacts/answer_basis.npz --layers 24-27 --k 4 --gap 32 \
    --resume --conditions M0,M1,C1,C2 --pairs-out results/interventions/pairs_v3_1p5b_L24-27_gap32.jsonl \
    --out results/interventions/rescue_matrix_v3_1p5b_L24-27_gap32.jsonl >> logs/v3q4_l24-27_gap32.log 2>&1 && { echo "[$(date '+%F %T')] DONE" >> $LOG; break; }
  echo "[$(date '+%F %T')] FAIL; retry" >> $LOG; sleep 120
done
